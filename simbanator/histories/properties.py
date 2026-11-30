import os
import gc
import numpy as np
import h5py
from astropy.io import fits
from scipy.interpolate import interp1d, splrep, splev
from astropy.cosmology import Planck15 as _default_cosmo

from ..plotting.plots import HistoryPlots
from .links import progenitor_links
from ..io.paths import output_dir as _output_root


def _resolve_h5_path(family, propr):
    """Map a ``(family, property)`` pair to the HDF5 dataset path.

    Caesar stores properties as e.g.::

        galaxy_data/sfr
        galaxy_data/dicts/masses.stellar
        galaxy_data/dicts/masses.gas
        halo_data/dicts/masses.total
        halo_data/virial_quantities/r200

    *propr* can be given as:
    - a full HDF5 path: ``'galaxy_data/dicts/masses.stellar'``
    - a dotted shorthand: ``'masses.stellar'`` (searches ``dicts/`` first,
      then the family group root)
    - a plain name: ``'sfr'``

    Parameters
    ----------
    family : str
        ``'galaxy_data'`` or ``'halo_data'``.
    propr : str
        Property name or HDF5 path.

    Returns
    -------
    str
        Full HDF5 dataset path.
    """
    if '/' in propr:
        return propr
    if '.' in propr:
        return f'{family}/dicts/{propr}'
    return f'{family}/{propr}'


def _read_h5_property(h5file, h5path, indices):
    """Read an HDF5 dataset for specific row indices only.

    Handles unsorted indices, duplicates, and big-endian dtypes safely.
    If the dataset is 2-D (e.g. positions, velocities), returns the full
    sub-matrix ``(len(indices), ncols)``.
    """
    ds = h5file[h5path]
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) == 0:
        # keep trailing dims so 2-D datasets (pos, vel) stack to (n_snap, 0, ncols)
        return np.empty((0,) + ds.shape[1:], dtype=ds.dtype)
    # h5py requires indices to be sorted and unique, but we want to preserve duplicates and order
    unique_idx, inverse = np.unique(indices, return_inverse=True)
    unique_data = ds[unique_idx]
    # Reconstruct the output array to match the original indices (including duplicates)
    data = unique_data[inverse]
    return data


def _unwrap_positions(positions, boxsize):
    import numpy as np

    # positions shape: (n_snap, n_gal, ndim)  -> ndim = 3 for (x,y,z)
    unwrapped = positions.copy()

    # A galaxy is valid at a snapshot if NONE of its coords are NaN
    valid_mask = ~np.isnan(unwrapped).any(axis=-1)

    n_snap, n_gal, ndim = unwrapped.shape

    for gal in range(n_gal):
        for i in range(1, n_snap):

            if valid_mask[i, gal] and valid_mask[i - 1, gal]:

                delta = unwrapped[i, gal] - unwrapped[i - 1, gal]

                # Apply periodic correction per dimension
                delta[delta > 0.5 * boxsize] -= boxsize
                delta[delta < -0.5 * boxsize] += boxsize

                # Reconstruct continuous trajectory
                unwrapped[i, gal] = unwrapped[i - 1, gal] + delta

            # else: leave as NaN (or unchanged)

    return unwrapped


class HDF5BuildHistory:
    """Track galaxy properties directly from Caesar HDF5 files via h5py.

    This class **never** imports ``caesar`` and **never** requires a
    FITS conversion step.  Each snapshot file is opened, only the
    requested datasets are read at the requested row indices, and
    the file handle is immediately closed — peak RAM is minimal.

    Parameters
    ----------
    sb : :class:`~simbanator.io.simba.Simulation`
        Simulation handle (used for file paths and snap→z mapping).
    progfilename : str
        Progenitor index FITS file name (same table used by
        :class:`BuildHistory`).
    progen_dir : str, optional
        Directory containing the progenitor file.

    Examples
    --------
    >>> hist = HDF5BuildHistory(sim)
    >>> hist.get_history_indx([42, 99], 130, 149)
    >>> z, props = hist.get_property_history({
    ...     'galaxy_data': ['masses.stellar', 'sfr'],
    ...     'halo_data':   ['masses.total'],
    ... })
    """

    def __init__(self, sb, cs, progfilename='progenitors_most_mass.fits',
                 progen_dir=None, links=None):
        if progen_dir is None:
            progen_dir = os.path.join(str(_output_root()), sb.name, 'progenitors')
        self.progen_file = os.path.join(progen_dir, progfilename)
        self.links = links                   # None -> registry.tree_links_for(run) (see .links.progenitor_links)
        self.history_indx = None
        self.sb = sb
        self.cs = cs
        self.z = {}
        self.propr = {}
        self.galaxy_ids = None

    # ── Progenitor index read ────────────────────────────────────────

    def get_history_indx(self, ids, start_snap, end_snap):
        """Trace each galaxy's most-massive-progenitor catalog index backward.

        ``ids`` are catalog galaxy indices at ``start_snap`` (the GroupID == the
        position in galaxy_data at that snapshot). At each snapshot the chain
        steps through the main-progenitor links (:func:`.links.progenitor_links`:
        star-ID links by default, caesar's ``progen_galaxy_star`` with
        ``links="progen"``): for every galaxy at snapshot ``s``, the catalog index
        of its main progenitor at snapshot ``s - 1``.

        Returns ``{snap_str: array}`` where each array holds the tracked
        galaxies' catalog index at that snapshot (NaN once the progenitor chain
        ends, or beyond an unreadable snapshot). Snapshots are assumed
        consecutive. This reads the catalogs directly and does NOT use the
        progenitor FITS — earlier versions keyed that table at the wrong
        snapshot and conflated GroupID / FITS-row / catalog-index, which made a
        fraction of chains follow unrelated galaxies (spatial teleports).
        """
        ids = np.atleast_1d(ids)
        self.galaxy_ids = np.asarray(ids, dtype=np.int64)
        n_gal = len(self.galaxy_ids)
        if n_gal == 0:
            raise ValueError(
                "get_history_indx() received an empty id list — no galaxies to track. "
                "If the ids came from a progenitor FITS, the table is likely empty "
                "because the Caesar catalogs have no tree_data (run caesar progen first)."
            )

        snaps = list(range(int(start_snap), int(end_snap) - 1, -1))
        indices = np.full((len(snaps), n_gal), np.nan, dtype=float)
        indices[0, :] = self.galaxy_ids.astype(float)   # catalog indices at start_snap

        for i in range(1, len(snaps)):
            s_from = snaps[i - 1]                        # progen @ s_from -> index @ (s_from - 1) == snaps[i]
            try:
                links = progenitor_links(self.sb, int(s_from), links=self.links)
            except FileNotFoundError:
                raise                                    # links never built: say so, do not end the chain
            except (OSError, KeyError):
                links = None                             # unreadable link -> remaining snapshots stay NaN
            if links is None:
                break                                    # no tree link -> remaining snapshots stay NaN
            progen = links[:, 0]

            prev = indices[i - 1, :]
            ok = np.isfinite(prev)
            pj = prev[ok].astype(np.int64)
            good = (pj >= 0) & (pj < len(progen))
            nxt = np.full(pj.shape, -1, dtype=np.int64)
            nxt[good] = progen[pj[good]]
            col = np.full(n_gal, np.nan)
            col[np.where(ok)[0]] = np.where(nxt >= 0, nxt, np.nan)
            indices[i, :] = col

        self.history_indx = {str(snaps[i]): indices[i, :] for i in range(len(snaps))}
        return self.history_indx
    # ── Property read ────────────────────────────────────────────────

    def get_property_history(self, propr_dicts, verbose=0):
        """Read galaxy/halo properties at each snapshot from HDF5 files.

        Parameters
        ----------
        propr_dicts : dict
            ``{'galaxy_data': ['masses.stellar', 'sfr', ...],
               'halo_data':   ['masses.total', ...]}``

            Keys are the HDF5 top-level group names (``galaxy_data`` or
            ``halo_data``).  Values are lists of property names; each is
            resolved to an HDF5 path by :func:`_resolve_h5_path`.
        verbose : int
            Print progress messages.

        Returns
        -------
        tuple
            ``(redshift_dict, property_dict)``
        """
        if self.history_indx is None:
            raise RuntimeError("Call get_history_indx() first.")

        indx_dict = self.history_indx
        redshiftl = []
        snapshotl = []
        propr_out = {
            propr: []
            for family in propr_dicts
            for propr in propr_dicts[family]
        }

        for snap_str in indx_dict:
            snap = int(snap_str)
            h5path = self.sb.get_caesar_file(snap)
            if verbose:
                print(f'  snap {snap}: {h5path}')

            # Convert to array and mask missing progenitors
            galaxy_idx = np.atleast_1d(np.asarray(indx_dict[snap_str]))
            scalar_index = np.ndim(indx_dict[snap_str]) == 0

            # Mask valid progenitors (not NaN)
            valid_mask = ~np.isnan(galaxy_idx)
            galaxy_idx_valid = galaxy_idx[valid_mask].astype(int)
            assert np.issubdtype(galaxy_idx_valid.dtype, np.integer), f"Non-integer indices found: {galaxy_idx_valid}"

            # print(f'    {len(galaxy_idx_valid)} valid progenitors at snap {snap} (masked {len(galaxy_idx) - len(galaxy_idx_valid)})')
            # print(f'    Valid indices: {galaxy_idx_valid} (dtype: {galaxy_idx_valid.dtype})')
            with h5py.File(h5path, 'r') as f:
                if ('simulation_attributes' in f
                        and 'redshift' in f['simulation_attributes'].attrs):
                    z_val = float(f['simulation_attributes'].attrs['redshift'])
                else:
                    z_val = self.sb.get_z_from_snap(snap)
                redshiftl.append(z_val)
                snapshotl.append(snap)

                for family, properties in propr_dicts.items():
                    if family == 'halo_data':
                        parent_path = 'galaxy_data/parent_halo_index'
                        if parent_path not in f:
                            # no galaxy->halo map at this (early) snapshot -> halo props are NaN here
                            for propr in properties:
                                _o = np.full(len(galaxy_idx), np.nan)
                                propr_out[propr].append(_o[0] if scalar_index else _o)
                            continue
                        parent_halo = np.asarray(f[parent_path][:], dtype=np.int64)
                        # Map only valid galaxy indices to their parent halos
                        idx = parent_halo[galaxy_idx_valid]
                    else:
                        idx = galaxy_idx_valid

                    for propr in properties:
                        ds_path = _resolve_h5_path(family, propr)
                        if ds_path not in f:
                            # dataset absent at this (early) snapshot -> NaN here, but keep the
                            # property (don't drop it everywhere just because one epoch lacks it)
                            _o = np.full(len(galaxy_idx), np.nan)
                            propr_out[propr].append(_o[0] if scalar_index else _o)
                            continue

                        valid_values = _read_h5_property(f, ds_path, idx)

                        # Build full output array, NaN where progenitor is missing
                        if valid_values.ndim == 1:
                            out = np.full(len(galaxy_idx), np.nan)
                        else:
                            out = np.full(
                                (len(galaxy_idx), valid_values.shape[1]), np.nan
                            )
                        out[valid_mask] = valid_values

                        if scalar_index:
                            out = out[0]
                        propr_out[propr].append(out)

        for propr in propr_out:
            entries = propr_out[propr]
            shapes = {np.shape(e) for e in entries}
            if len(shapes) > 1:                          # NaN placeholders (missing-epoch) vs real arrays
                target = max((np.shape(e) for e in entries),
                             key=lambda sh: (len(sh), int(np.prod(sh)) if sh else 0))
                entries = [e if np.shape(e) == target else np.full(target, np.nan) for e in entries]
            propr_out[propr] = np.asarray(entries)

        redshift = {
            'Redshift': np.asarray(redshiftl),
            'Snapshot': np.asarray(snapshotl, dtype=np.int32)}
        self.z = redshift
        self.propr = propr_out

        # Unwrap positions for periodic box crossing if present
        boxsize = self.cs.simulation.boxsize.value
        if 'pos' in self.propr:
            print(f'Unwrapping positions for idx {galaxy_idx} across snapshots...')
            self.propr['pos'] = _unwrap_positions(self.propr['pos'], boxsize)

        if verbose:
            n_snap = len(redshiftl)
            n_prop = sum(len(v) for v in propr_dicts.values())
            print(f'  Done: {n_snap} snapshots, {n_prop} properties')

        return redshift, propr_out

    # ── Interpolation ────────────────────────────────────────────────

    def propr_from_z(self, propr, z, indx=None, interpstyle='linear'):
        """Interpolate a stored property at an arbitrary redshift.

        Parameters
        ----------
        propr : str
            Property name (must exist in :attr:`propr`).
        z : float or array-like
            Target redshift(s).
        indx : int or array-like, optional
            Galaxy index/indices within the tracked sample.
        interpstyle : str
            ``scipy.interpolate.interp1d`` kind (default ``'linear'``).
        """
        if not self.z or propr not in self.propr:
            raise RuntimeError(
                "No history loaded. Call get_property_history() first."
            )
        zs = self.z['Redshift']
        vals = self.propr[propr]
        if indx is not None and vals.ndim > 1:
            vals = vals[:, indx]
        interp_func = interp1d(zs, vals, kind=interpstyle, axis=0)
        return interp_func(z)

    # ── Plotting ─────────────────────────────────────────────────────

    def plot_history(self, zlist, cosmo=None, propr=None, denom=None,
                     indx=0, outname='test.png', interpolate=None):
        """Quick diagnostic plot of a stored property history.

        Parameters
        ----------
        zlist : array-like
            Redshifts to mark on the top axis.
        cosmo : astropy cosmology, optional
            Cosmology used for age calculation.  Defaults to Planck15.
        propr : str, optional
            Property to plot.  Defaults to the first loaded.
        denom : str, optional
            If set, plot ``propr / denom`` (e.g. sSFR).
        indx : int
            Galaxy index within the tracked sample.
        outname : str
            Output file name.
        interpolate : bool, optional
            If set, draw a smooth interpolated line.
        """
        if cosmo is None:
            cosmo = _default_cosmo
        x = cosmo.age(self.z['Redshift']).value
        key = propr if propr is not None else next(iter(self.propr))
        y = self.propr[key]
        if y.ndim > 1:
            y = y[:, indx]
        if denom is not None:
            d = self.propr[denom]
            if d.ndim > 1:
                d = d[:, indx]
            y = y / d
        h = HistoryPlots(x, y, 1, 1, figsize=(15, 10))
        h.z_on_top(zlist, cosmo)
        if interpolate is not None:
            h.interpolate_plot(num_points=100, kind='linear')
        else:
            h.plot()
        h.save(outname=outname, sim_name=self.sb.name)

    # ── Save ─────────────────────────────────────────────────────────

    def save_history_to_hdf5(self, filename):
        """Save the loaded redshift and property histories to an HDF5 file in output/<sim_name>/caesar_sfh/.

        Parameters
        ----------
        filename : str
            Output HDF5 file name (just the file name, not a path).
        """
        import os
        if not self.z or not self.propr:
            raise RuntimeError(
                "No history loaded. Run get_property_history() first."
            )
        # Ensure output/<sim_name>/caesar_sfh directory exists
        out_dir = os.path.join(str(_output_root()), self.sb.name, 'caesar_sfh')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, filename)
        with h5py.File(out_path, 'w') as f:
            for key, arr in self.z.items():
                f.create_dataset(f"redshift/{key}", data=arr)
            for key, arr in self.propr.items():
                f.create_dataset(f"properties/{key}", data=arr)
            if self.galaxy_ids is not None:
                f.create_dataset("metadata/galaxy_ids", data=self.galaxy_ids)
            if 'Snapshot' in self.z:
                f.create_dataset("metadata/snapshots", data=np.asarray(self.z['Snapshot'], dtype=np.int32))
        return out_path


def find_property_threshold_crossings_from_hdf5(
    hdf5_path,
    property_name,
    threshold,
    fits_output=None,
    interp_factor=20,
    spline_order=3,
    cosmo=None,
):
    """Find threshold crossings for a stored property history and save to FITS.

    Reads an HDF5 history file produced by :meth:`HDF5BuildHistory.save_history_to_hdf5`,
    interpolates each galaxy property curve with a B-spline, finds all threshold
    crossings, and writes one FITS table containing the crossing points.

    Parameters
    ----------
    hdf5_path : str
        Path to history HDF5 file.
    property_name : str
        Property dataset name under ``properties/``.
    threshold : float
        Threshold value used for crossing detection.
    fits_output : str, optional
        Output FITS path. Defaults to
        ``output/<sim_name>/threshold_crossings/property_threshold_crossings.fits``
        inferred from *hdf5_path*.
    interp_factor : int
        Number of dense interpolation samples per original sample.
    spline_order : int
        B-spline order (1 to 5). Reduced automatically when data are sparse.
    cosmo : astropy cosmology, optional
        Cosmology used to convert redshift to cosmic time. Defaults to Planck15.

    Returns
    -------
    tuple
        ``(fits_output_path, n_crossings)``.
    """
    if cosmo is None:
        cosmo = _default_cosmo

    if fits_output is None:
        history_dir = os.path.dirname(os.path.abspath(hdf5_path))
        sim_root = os.path.dirname(history_dir)
        fits_output = os.path.join(
            sim_root,
            'threshold_crossings',
            'property_threshold_crossings.fits',
        )

    with h5py.File(hdf5_path, 'r') as f:
        prop_path = f'properties/{property_name}'
        if prop_path not in f:
            raise KeyError(f'Dataset not found: {prop_path}')
        if 'redshift/Redshift' not in f:
            raise KeyError('Dataset not found: redshift/Redshift')

        prop = np.asarray(f[prop_path])
        redshift = np.asarray(f['redshift/Redshift'])
        if 'metadata/galaxy_ids' in f:
            galaxy_ids = np.asarray(f['metadata/galaxy_ids'])
        else:
            n_gal = prop.shape[1] if prop.ndim > 1 else 1
            galaxy_ids = np.arange(n_gal, dtype=np.int64)

    if prop.ndim == 1:
        prop = prop[:, None]
    if prop.shape[0] != redshift.shape[0]:
        raise ValueError(
            f'Mismatched snapshot dimension: property has {prop.shape[0]} rows, '
            f'redshift has {redshift.shape[0]} entries.'
        )

    cosmic_time_yr = cosmo.age(redshift).value * 1e9

    out_galaxy_id = []
    out_crossing_id = []
    out_time = []
    out_value = []

    for gal_idx in range(prop.shape[1]):
        y = np.asarray(prop[:, gal_idx], dtype=float)
        valid = np.isfinite(cosmic_time_yr) & np.isfinite(y)
        if np.sum(valid) < 2:
            continue

        t = cosmic_time_yr[valid]
        y = y[valid]

        sort_idx = np.argsort(t)
        t = t[sort_idx]
        y = y[sort_idx]

        t_unique, unique_idx = np.unique(t, return_index=True)
        y_unique = y[unique_idx]
        if len(t_unique) < 2:
            continue

        k = int(np.clip(spline_order, 1, 5))
        k = min(k, len(t_unique) - 1)
        if k < 1:
            continue

        tck = splrep(t_unique, y_unique, s=0, k=k)
        n_dense = max(len(t_unique) * int(max(interp_factor, 2)), len(t_unique) + 1)
        t_dense = np.linspace(t_unique[0], t_unique[-1], n_dense)
        y_dense = np.asarray(splev(t_dense, tck), dtype=float)

        d = y_dense - threshold
        crossing_count = 0

        for i in range(len(t_dense) - 1):
            d1, d2 = d[i], d[i + 1]
            t1, t2 = t_dense[i], t_dense[i + 1]
            y1, y2 = y_dense[i], y_dense[i + 1]

            has_crossing = ((d1 < 0 and d2 > 0) or (d1 > 0 and d2 < 0))
            if has_crossing:
                frac = -d1 / (d2 - d1)
                t_cross = t1 + frac * (t2 - t1)
                y_cross = y1 + frac * (y2 - y1)
            elif d1 == 0:
                t_cross = t1
                y_cross = y1
            else:
                continue

            if out_time and abs(t_cross - out_time[-1]) < 1e-6 and out_galaxy_id[-1] == galaxy_ids[gal_idx]:
                continue

            crossing_count += 1
            out_galaxy_id.append(int(galaxy_ids[gal_idx]))
            out_crossing_id.append(crossing_count)
            out_time.append(float(t_cross))
            out_value.append(float(y_cross))

    out_dir = os.path.dirname(fits_output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if len(out_time) == 0:
        cols = fits.ColDefs([
            fits.Column(name='GALAXY_ID', array=np.array([], dtype=np.int64), format='K'),
            fits.Column(name='CROSS_ID', array=np.array([], dtype=np.int32), format='J'),
            fits.Column(name='TIME_YR', array=np.array([], dtype=np.float64), format='D'),
            fits.Column(name='PROPERTY_VALUE', array=np.array([], dtype=np.float64), format='D'),
        ])
    else:
        cols = fits.ColDefs([
            fits.Column(name='GALAXY_ID', array=np.asarray(out_galaxy_id, dtype=np.int64), format='K'),
            fits.Column(name='CROSS_ID', array=np.asarray(out_crossing_id, dtype=np.int32), format='J'),
            fits.Column(name='TIME_YR', array=np.asarray(out_time, dtype=np.float64), format='D'),
            fits.Column(name='PROPERTY_VALUE', array=np.asarray(out_value, dtype=np.float64), format='D'),
        ])

    events_hdu = fits.BinTableHDU.from_columns(cols, name='CROSSINGS')
    events_hdu.header['PROPKEY'] = property_name
    events_hdu.header['THRESH'] = float(threshold)
    hdul = fits.HDUList([fits.PrimaryHDU(), events_hdu])
    hdul.writeto(fits_output, overwrite=True)

    return fits_output, len(out_time)



# ═════════════════════════════════════════════════════════════════════════════
# Derived history columns
# ═════════════════════════════════════════════════════════════════════════════

def safe_ratio(a, b):
    """``a / b`` with NaN where ``b`` is not positive (either input None -> None)."""
    if a is None or b is None:
        return None
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(all="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, np.nan), np.nan)


def gas_oh12(z_gas, z_sun=0.0134, oh_sun=8.69):
    """Gas-phase 12 + log(O/H) from the mass-weighted metallicity (Asplund+09 solar values by default)."""
    if z_gas is None:
        return None
    z = np.asarray(z_gas, float)
    with np.errstate(all="ignore"):
        return np.where(z > 0, oh_sun + np.log10(np.where(z > 0, z, np.nan) / z_sun), np.nan)


def dust_to_metal_devis(m_dust, m_h2, oh12):
    """Dust-to-metal ratio as in De Vis+19: ``M_dust / (f_z M_H2 + M_dust)``, ``f_z = 27.36 x 10^(O/H - 12)``."""
    if m_dust is None or m_h2 is None or oh12 is None:
        return None
    md, mh2, oh = (np.asarray(v, float) for v in (m_dust, m_h2, oh12))
    with np.errstate(all="ignore"):
        mz = 27.36 * 10.0 ** (oh - 12.0) * mh2 + md
        return np.where(mz > 0, md / mz, np.nan)


def time_derivative(arr, t):
    """d(arr)/dt along axis 0 (snapshots), with the rows sorted by time for the gradient and returned in their original order."""
    a = np.asarray(arr, float); t = np.asarray(t, float)
    o = np.argsort(t); inv = np.argsort(o)
    with np.errstate(all="ignore"):
        d = np.gradient(a[o], t[o], axis=0)
    return d[inv]


def trace_main_branches(anchors, snap_max, snap_min, read_columns, main_progenitors, end_snap=None, verbose=True,
                        keep_index=False):
    """Follow the main branch of every anchor galaxy back through the snapshots, reading each catalogue once.

    Parameters
    ----------
    anchors : dict ``{anchor_snap: galaxy indices at that snapshot}``.
    snap_max, snap_min : the snapshot range to walk (``snap_max`` >= every anchor).
    read_columns : callable ``snap -> (dict name -> array over that catalogue's galaxies, redshift)``.
    main_progenitors : callable ``snap -> array`` of the main-progenitor index at ``snap - 1`` (or None),
        e.g. ``lambda s: main_progenitors(sb, s)``; it may also return ``(array, skips)`` with
        ``skips = {galaxy at snap: (k, index at snap - k)}`` (:func:`.links.main_progenitor_steps`): that
        galaxy's branch continues at ``snap - k`` (the rows in between are NaN; k = -1 ends it).
    end_snap : optional ``{anchor_snap: last snapshot to keep}`` (the chain stops there).
    keep_index : also return ``data["cat_idx"]``, the catalogue index the chain sits on at each row
        (NaN where it has ended or skips a snapshot), so any later column can be read on the same chain.

    Returns ``{anchor_snap: dict(ids, snaps, z, data={name: (n_snap, n_gal)})}`` with the rows
    ordered from the anchor backwards; a broken chain is NaN from there on.
    """
    import time as _time
    state, t0 = {}, _time.time()
    end_snap = end_snap or {}
    for s in range(int(snap_max), int(snap_min) - 1, -1):
        cols, z = read_columns(s)
        prog = main_progenitors(s)
        skips = {}
        if isinstance(prog, tuple):
            prog, skips = prog
        n_here = len(next(iter(cols.values()))) if cols else 0
        for a, ids in anchors.items():
            if s == a:
                ids = np.sort(np.asarray(ids, np.int64))
                state[a] = dict(ids=ids, idx=ids.astype(float), at=np.full(len(ids), s, np.int64),
                                snaps=[], z=[], data={k: [] for k in cols})
                if keep_index:
                    state[a]["data"]["cat_idx"] = []
            st = state.get(a)
            if st is None or s < end_snap.get(a, snap_min):
                continue
            idx, at = st["idx"], st["at"]
            ok = np.isfinite(idx) & (idx >= 0) & (idx < n_here) & (at == s)
            ii = idx[ok].astype(int)
            for k in st["data"]:
                arr = np.full(len(idx), np.nan)
                if k == "cat_idx":
                    arr[ok] = ii
                elif k in cols:
                    arr[ok] = np.asarray(cols[k], float)[ii]
                st["data"][k].append(arr)
            st["snaps"].append(s); st["z"].append(z)
            waiting = np.isfinite(idx) & (at < s)        # skipping over a blended snapshot: keep as is
            nxt = np.where(waiting, idx, np.nan)
            nat = np.where(waiting, at, s - 1)
            if prog is not None:
                p = prog[ii]; nxt[ok] = np.where(p >= 0, p, np.nan)
            for jj, g in zip(np.where(ok)[0], ii):
                if int(g) in skips:
                    kk, q = skips[int(g)]
                    if kk < 0 or q < 0:
                        nxt[jj] = np.nan                # born here: the branch ends
                    else:
                        nxt[jj], nat[jj] = q, s - kk
            st["idx"], st["at"] = nxt, nat
        if verbose and ((snap_max - s) % 10 == 9 or s == snap_min):
            print(f"    snap {s:3d} (z = {z:.2f}) done, {_time.time() - t0:5.0f} s", flush=True)
    return {a: dict(ids=st["ids"], snaps=np.array(st["snaps"], np.int32), z=np.array(st["z"], float),
                    data={k: np.vstack(v) if v else np.empty((0, len(st["ids"]))) for k, v in st["data"].items()})
            for a, st in state.items()}


# ── G4 (process map 2026-11-28): the anchor histories, as a job ──────────────────────────────────
# paper_ism_prediction_boxes Part 6a (build_histories), with the progenitor links a parameter: the
# star-ID links (G1) by default, caesar progen with links="progen" (what the existing files used).
ANCHOR_HISTORY_COLUMNS = {
    "mstar": "galaxy_data/dicts/masses.stellar", "sfr": "galaxy_data/sfr", "mgas": "galaxy_data/dicts/masses.gas",
    "mbh": "galaxy_data/dicts/masses.bh", "fedd": "galaxy_data/bh_fedd", "mdust": "galaxy_data/dicts/masses.dust",
    "mh2": "galaxy_data/dicts/masses.H2", "zgas": "galaxy_data/dicts/metallicities.mass_weighted",
    "age": "galaxy_data/dicts/ages.mass_weighted",
    # the kinematics and sizes ON THE SAME CHAIN (view V1, 2026-11-30): before, a separate sidecar
    # (agn_states_kin_histories) walked caesar progen on its own and was joined by (snap, anchor id)
    "kappa_gas": "galaxy_data/dicts/rotation.gas_kappa_rot", "kappa_star": "galaxy_data/dicts/rotation.stellar_kappa_rot",
    "bt_star": "galaxy_data/dicts/rotation.stellar_BoverT",            # V11 (2026-11-30): ks Part 5's stellar B/T
    "r_gas": "galaxy_data/dicts/radii.gas_half_mass", "r_star": "galaxy_data/dicts/radii.stellar_half_mass",
    "mhi": "galaxy_data/dicts/masses.HI", "ngas": "galaxy_data/ngas", "nstar": "galaxy_data/nstar"}
"""History column -> caesar dataset (Part 6a's HIST_COLS + the kinematic sidecar's columns)."""

COMOVING_UNITS = ("kpccm",)
"""Dataset ``unit`` attributes that are comoving: :func:`read_history_columns` returns them physical (x a)."""

ANCHOR_END_SNAP = {134: 36, 125: 31, 116: 27, 110: 24, 105: 22, 100: 20, 95: 17, 90: 15, 83: 12, 78: 10}
"""The shared anchor ladder -> the last snapshot tracked (m25 TRACK_AGE_FRAC = 0.09)."""


def read_history_columns(cat_path, columns=None):
    """One catalogue -> (``{column: array over its galaxies}``, redshift, missing columns).

    A dataset the catalogue lacks (no BH yet at early snapshots) is NaN; an empty catalogue gives
    zero-length columns and ``["(no galaxies)"]`` as missing. A comoving length (``unit`` in
    :data:`COMOVING_UNITS`, caesar's radii are ``kpccm``) is returned in physical units.
    """
    columns = columns or ANCHOR_HISTORY_COLUMNS
    with h5py.File(cat_path, "r") as f:
        ms = "galaxy_data/dicts/masses.stellar"
        n = f[ms].shape[0] if ms in f else 0
        cols = {k: (f[p][:].astype(float) if p in f else np.full(n, np.nan)) for k, p in columns.items()}
        z = float(f["simulation_attributes"].attrs["redshift"])
        for k, p in columns.items():
            u = f[p].attrs.get("unit", "") if p in f else ""
            if (u.decode() if isinstance(u, bytes) else str(u)) in COMOVING_UNITS:
                cols[k] = cols[k] / (1.0 + z)
        miss = [k for k, p in columns.items() if p not in f] if n else ["(no galaxies)"]
    return cols, z, miss


def ladder_missing(sb, anchor, end_snap):
    """Snapshots ``end_snap..anchor`` without a catalogue (an anchor is built only when this is empty)."""
    return [s for s in range(int(end_snap), int(anchor) + 1) if not os.path.exists(sb.get_caesar_file(s))]


def anchor_histories(sb, anchors, end_snap=None, columns=None, links=None, verbose=True):
    """The main-branch histories of every anchor galaxy, each catalogue read once.

    ``anchors``: ``{anchor_snap: catalogue indices}``; ``end_snap``: ``{anchor_snap: last snapshot}``
    (default :data:`ANCHOR_END_SNAP`); ``links``: ``"starid"`` or ``"progen"`` (default
    :func:`registry.tree_links_for`: progen for the runs without particle files). On star-ID links a walk
    stops at :func:`.links.starid_floor` (the earliest particle files), never switching to the other links.
    Returns ``(state, absent)``: :func:`trace_main_branches`' state (+ ``end_snap``, ``end_snap_requested``,
    ``tree_links`` per anchor) and ``{column: snapshots lacking it}``.
    """
    from ..io.registry import tree_links_for
    from .links import main_progenitor_steps, starid_floor
    links = links or tree_links_for(sb.name)
    requested = {int(a): int((end_snap or ANCHOR_END_SNAP)[int(a)]) for a in anchors}
    end_snap = dict(requested)
    hi = max(anchors)
    if links in ("starid", "starid_skip"):    # no links below the earliest particle files: the walk stops there
        floor = starid_floor(sb.name, hi)
        end_snap = {a: max(e, floor) for a, e in requested.items()}
        if verbose and any(end_snap[a] != requested[a] for a in end_snap):
            print(f"  star-ID links reach down to snapshot {floor}: "
                  + ", ".join(f"anchor {a} ends at {end_snap[a]} (not {requested[a]})"
                              for a in sorted(end_snap) if end_snap[a] != requested[a]), flush=True)
    lo = min(end_snap.values())
    absent = {}

    def _read(s):
        cols, z, miss = read_history_columns(sb.get_caesar_file(s), columns)
        for k in miss:
            absent.setdefault(k, []).append(s)
        return cols, z

    # the last snapshot walked needs no links further back (and a run's first pair has none)
    prog = lambda s: None if s <= lo else main_progenitor_steps(sb, s, links=links)
    state = trace_main_branches({int(a): np.asarray(v, np.int64) for a, v in anchors.items()}, hi, lo, _read, prog,
                                end_snap=end_snap, verbose=verbose, keep_index=True)
    for a, st in state.items():
        st.update(end_snap=end_snap[a], end_snap_requested=requested[a], tree_links=links)
    return state, absent


def write_anchor_histories(path, state, cosmology=None, overwrite=True):
    """Write :func:`anchor_histories` state, one group ``snapNNN`` per anchor (``snaps``, ``z``, ``t_yr`` =
    t_H(z) [yr], ``gal_ids`` and one ``(n_snap, n_gal)`` dataset per column, rows from the anchor back).
    An existing group is replaced; with ``overwrite=False`` it is kept."""
    cosmology = cosmology or _default_cosmo
    os.makedirs(os.path.dirname(os.path.abspath(str(path))), exist_ok=True)
    with h5py.File(path, "a") as f:
        for a, st in state.items():
            gk = f"snap{int(a):03d}"
            if gk in f and not overwrite:
                continue
            if gk in f:
                del f[gk]
            g = f.create_group(gk)
            zs = np.asarray(st["z"], float)
            g["snaps"] = st["snaps"]; g["z"] = zs; g["t_yr"] = cosmology.age(zs).value * 1e9; g["gal_ids"] = st["ids"]
            for k in ("end_snap", "end_snap_requested", "tree_links"):
                if k in st:
                    g.attrs[k] = st[k]
            for k, v in st["data"].items():
                g[k] = v
    return path
