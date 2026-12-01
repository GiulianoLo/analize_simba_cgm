import os
import numpy as np
import h5py
from ..io.paths import output_dir as _output_root


def indices_to_ranges(idx):
    """
    Convert sorted integer indices into contiguous ranges.

    Example
    -------
    [10,11,12,20,21] → [(10,13), (20,22)]
    """

    if len(idx) == 0:
        return []

    ranges = []
    start = idx[0]
    prev = idx[0]

    for i in idx[1:]:
        if i != prev + 1:
            ranges.append((start, prev + 1))
            start = i
        prev = i

    ranges.append((start, prev + 1))

    return ranges


def read_ranges(dataset, idx):
    """
    Efficiently read arbitrary particle indices from an HDF5 dataset
    using contiguous range reads.
    """

    idx = np.asarray(idx)

    if len(idx) == 0:
        return np.empty((0,) + dataset.shape[1:], dtype=dataset.dtype)

    idx = np.sort(idx)

    ranges = indices_to_ranges(idx)

    pieces = [dataset[a:b] for a, b in ranges]

    return np.concatenate(pieces, axis=0)




def extract_particles(
        cs,
        simfile,
        snap,
        galaxy_id=None,
    galaxy_ids=None,
        halo_id=None,
        center=None,
        radius=None,
        orientation="none",
        ptypes=("PartType0", "PartType4"),
        ignore_fields=None,
        output=None,
        sim_name=None,
    prefix="",
    verbose=1,
    overwrite=False,
):
    """
    Unified particle extraction from a simulation snapshot.

    Particles can be selected either from a CAESAR catalog object
    (galaxy or halo) or from a spatial aperture.

    Parameters
    ----------
    cs : caesar object
        Loaded CAESAR catalog.

    simfile : str
        Path to snapshot HDF5 file.

    snap : int
        Snapshot number.

    galaxy_id : int, optional
        Galaxy GroupID to extract.

    galaxy_ids : iterable of int, optional
        List of galaxy GroupIDs to extract in one pass from a single open
        snapshot file. When provided, one output file is created per galaxy.
        Combined with *radius*, each file holds ALL particles in a spherical
        region of that radius (proper kpc) around the galaxy centre instead
        of the caesar member particles (glist/slist).

    halo_id : int, optional
        Halo GroupID to extract.

    center : array-like (3), optional
        Spatial center [x,y,z].

    radius : float, optional
        Aperture radius. With *galaxy_ids*: **proper kpc** around each galaxy
        centre (converted to code units internally; periodic minimum-image
        selection, coordinates unwrapped around the centre). With *center*:
        snapshot coordinate units (legacy behaviour).

    orientation : str
        'face-on' (default), 'edge-on', or 'none'.

    ptypes : tuple
        Particle types to include.

    ignore_fields : list
        Dataset names to skip.

    output : str, optional
        Full output HDF5 file path.  If omitted, the file is saved as
        ``output/filtered_particles/snap_NNN/snap<snap>_gal<id:06>.h5`` (or
        ``halo<id>`` / ``aperture`` for the other selection modes).

    sim_name : str, optional
        Simulation label used for the default output filename.  Derived
        from *simfile* when not provided.

    prefix : str
        Prefix prepended to the default output filename.

    verbose : int
        Verbosity level.

    overwrite : bool, optional
        If True, overwrite existing output files. If False (default),
        existing files are kept unchanged and skipped.
    """

    from .frames import shrink_center, principal_axes, rotate_to_frame

    def _build_particle_lists_from_obj(obj):
        plist_map = {
            "PartType0": obj.glist,
            "PartType1": getattr(obj, "dmlist", []),
            "PartType4": obj.slist,
            "PartType5": obj.bhlist,
        }

        particle_lists_local = {}
        for pt in ptypes:
            idx_local = np.array(plist_map.get(pt, []))
            if len(idx_local) > 0:
                particle_lists_local[pt] = np.sort(idx_local)

        return particle_lists_local

    def _write_output(inp, particle_lists_local, outpath, unwrap=None):
        # unwrap = (center_code, box_size): write Coordinates as the periodic
        # minimum image around center_code so a cutout crossing the box edge
        # stays spatially contiguous for downstream gridding.
        center_vec_local = None
        evecs_local = None

        if orientation != "none":

            if "PartType4" in particle_lists_local:

                idx_local = particle_lists_local["PartType4"]

                pos_local = read_ranges(inp["PartType4"]["Coordinates"], idx_local)
                mass_local = read_ranges(inp["PartType4"]["Masses"], idx_local)

                center_vec_local = shrink_center(pos_local, masses=mass_local)

                _, _, evecs_local, _ = principal_axes(pos_local - center_vec_local, masses=mass_local)

            else:

                pt0_local = next(iter(particle_lists_local))
                pos_local = inp[pt0_local]["Coordinates"][particle_lists_local[pt0_local]]

                center_vec_local = pos_local.mean(axis=0)
                _, _, evecs_local, _ = principal_axes(pos_local - center_vec_local)

        write_mode = "w" if overwrite else "x"
        with h5py.File(outpath, write_mode) as out:

            inp.copy(inp["Header"], out, "Header")

            for pt, idx_local in particle_lists_local.items():

                out.create_group(pt)

                for k in inp[pt]:

                    if k in ignore_fields:
                        continue

                    dataset = inp[pt][k]

                    data = read_ranges(dataset, idx_local)

                    if k == "Coordinates" and unwrap is not None:
                        uw_center, uw_box = unwrap
                        d = data - uw_center
                        data = uw_center + (d - uw_box * np.round(d / uw_box))

                    if k in ("Coordinates", "Velocities") and orientation != "none":

                        if k == "Coordinates":
                            data = data - center_vec_local

                        data = rotate_to_frame(data, 0, evecs_local)

                        if orientation == "edge-on":
                            data = data[:, [0, 2, 1]]

                    out[pt].create_dataset(k, data=data)

                n = len(idx_local)
                pindex = int(pt[-1])

                for attr in ("NumPart_ThisFile", "NumPart_Total"):

                    arr = out["Header"].attrs[attr].copy()
                    arr[pindex] = n
                    out["Header"].attrs[attr] = arr

        if verbose:
            print("Finished extraction ->", outpath)

        return outpath

    if ignore_fields is None:
        ignore_fields = []

    if galaxy_ids is not None and galaxy_id is not None:
        raise ValueError("Provide either galaxy_id or galaxy_ids, not both")

    if galaxy_ids is not None and (halo_id is not None or center is not None):
        raise ValueError("galaxy_ids mode cannot be combined with halo/center selection")

    if sim_name is None:
        # Derive from the simfile basename, stripping snap-number suffix
        sim_name = os.path.splitext(os.path.basename(simfile))[0]

    out_dir = os.path.join(str(_output_root()), sim_name, 'filtered_particles', f'snap_{snap:03}')
    os.makedirs(out_dir, exist_ok=True)

    if galaxy_ids is not None:
        if output is not None:
            raise ValueError("output is not supported with galaxy_ids; one file is written per galaxy")

        galaxy_ids = list(galaxy_ids)
        outputs = []

        if verbose:
            print("Reading snapshot once for batch extraction:", simfile)

        with h5py.File(simfile, "r") as inp:
            coords_code = None
            radius_code = None
            box_code = None
            if radius is not None:
                # spherical region of `radius` (proper kpc) around each galaxy,
                # in snapshot code units (same convention as g.pos 'code_length')
                hdr = inp["Header"].attrs
                a_scale = float(hdr["Time"])
                hubble = float(hdr["HubbleParam"])
                box_code = float(hdr["BoxSize"])
                radius_code = float(radius) / a_scale * hubble
                coords_code = {pt: inp[pt]["Coordinates"][:]
                               for pt in ptypes if pt in inp}
                if verbose:
                    print(f"Region mode: r = {radius} pkpc -> {radius_code:.1f} code units "
                          f"(a={a_scale:.4f}, h={hubble}, box={box_code:g})")

            for gid in galaxy_ids:
                gid = int(gid)
                fname = (f'{prefix}_snap{snap:03}_gal{gid:06}.h5' if prefix
                         else f'snap{snap:03}_gal{gid:06}.h5')
                outpath = os.path.join(out_dir, fname)

                if os.path.exists(outpath) and not overwrite:
                    if verbose:
                        print("Output exists, skipping (overwrite=False):", outpath)
                    outputs.append(outpath)
                    continue

                gal = cs.galaxies[gid]
                unwrap = None
                if radius is not None:
                    center_code = gal.pos.in_units('code_length').value
                    unwrap = (center_code, box_code)
                    particle_lists = {}
                    for pt, pos in coords_code.items():
                        d = pos - center_code
                        d -= box_code * np.round(d / box_code)   # minimum image
                        rr = np.sqrt(np.sum(d ** 2, axis=1))
                        idx = np.where(rr <= radius_code)[0]
                        if len(idx) > 0:
                            particle_lists[pt] = idx
                else:
                    particle_lists = _build_particle_lists_from_obj(gal)

                if verbose:
                    for pt in particle_lists:
                        print(f"gal {gid} {pt} particles:", len(particle_lists[pt]))

                outputs.append(_write_output(inp, particle_lists, outpath, unwrap=unwrap))

        return outputs

    if output is None:
        if galaxy_id is not None:
            sel_tag = f'gal{galaxy_id:06}'
        elif halo_id is not None:
            sel_tag = f'halo{halo_id}'
        else:
            sel_tag = 'aperture'
        fname = (f'{prefix}_snap{snap:03}_{sel_tag}.h5' if prefix
                 else f'snap{snap:03}_{sel_tag}.h5')
        output = os.path.join(out_dir, fname)

    if os.path.exists(output) and not overwrite:
        if verbose:
            print("Output exists, skipping (overwrite=False):", output)
        return output

    if verbose:
        print("Reading snapshot:", simfile)

    with h5py.File(simfile, "r") as inp:

        particle_lists = {}

        # ---------------------------------------------------------
        # 1. Determine particle selection
        # ---------------------------------------------------------

        if galaxy_id is not None:
            gal = cs.galaxies[galaxy_id]
            particle_lists = _build_particle_lists_from_obj(gal)

        elif halo_id is not None:

            halo = cs.halos[halo_id]
            particle_lists = _build_particle_lists_from_obj(halo)

        elif center is not None and radius is not None:

            center = np.asarray(center)

            for pt in ptypes:

                if pt not in inp:
                    continue

                pos = inp[pt]["Coordinates"][:]

                r = np.sqrt(np.sum((pos - center) ** 2, axis=1))
                mask = r <= radius

                idx = np.where(mask)[0]

                if len(idx) > 0:
                    particle_lists[pt] = idx

        else:
            raise ValueError(
                "Must specify galaxy_id, halo_id, or (center + radius)"
            )

        if verbose:
            for pt in particle_lists:
                print(pt, "particles:", len(particle_lists[pt]))

        return _write_output(inp, particle_lists, output)


# ═════════════════════════════════════════════════════════════════════════════
# Moved from ks_tracks_lib.py (the K-S track measurements), unchanged
# ═════════════════════════════════════════════════════════════════════════════

# ── reduced particle files ────────────────────────────────────────────────────────────────────────
def reduced_path(reduced_dir, prefix, snap, gx):
    """output/<sim>/reduced_particles/snap_NNN/<prefix>_snapNNN_galGGGGGG.h5"""
    return os.path.join(reduced_dir, "snap_%03d" % int(snap),
                        "%s_snap%03d_gal%06d.h5" % (prefix, int(snap), int(gx)))

def load_reduced(path, keys=None, bad=None):
    """Read one reduced file -> {attrs..., 'gas': {...}, 'star': {...}}; None if absent/corrupt.

    keys=None reads every dataset; keys={'gas': (...), 'star': (...)} reads only those. A corrupt
    (truncated) file is reported once into the optional `bad` list and skipped.
    """
    if not os.path.exists(path):
        return None
    try:
        out = {}
        with h5py.File(path, "r") as f:
            for k in f.attrs:
                out[k] = f.attrs[k]
            for grp in ("gas", "star"):
                if grp in f:
                    if keys is None:
                        want = list(f[grp].keys())
                    else:
                        want = [k for k in keys.get(grp, ()) if k in f[grp]]
                    out[grp] = {k: f[grp][k][:] for k in want}
        return out
    except (OSError, RuntimeError) as e:            # inflate() failed etc.
        if bad is not None and path not in bad:
            bad.append(path)
        print("  [load_reduced] SKIP corrupt file %s: %s" % (os.path.basename(path), e))
        return None


# ═════════════════════════════════════════════════════════════════════════════
# Cutout and reduced-file paths, header units, extraction plans
# ═════════════════════════════════════════════════════════════════════════════

def cutout_path(hydro_dir, prefix, snap, gid):
    """``<hydro_dir>/snap_NNN/<prefix>_snapNNN_galGGGGGG.h5``: one Stage-0 per-galaxy particle cutout."""
    return os.path.join(hydro_dir, f"snap_{int(snap):03d}", f"{prefix}_snap{int(snap):03d}_gal{int(gid):06d}.h5")


def parse_reduced_name(basename):
    """``"<prefix>_snapNNN_galGGGGGG.h5"`` -> ``(snap, gx)``; None for any other name."""
    try:
        return int(basename.split("_snap")[1].split("_")[0]), int(basename.split("_gal")[1].split(".")[0])
    except (IndexError, ValueError):
        return None


def header_units(f):
    """``(scale factor a, h)`` from an open snapshot or cutout's ``Header`` (1.0, 0.68 when absent)."""
    hdr = f["Header"].attrs if "Header" in f else {}
    return float(hdr.get("Time", 1.0)), float(hdr.get("HubbleParam", 0.68))


def code_to_kpc(x, a, h):
    """Comoving kpc/h (GIZMO code length) -> physical kpc."""
    return np.asarray(x, float) * a / h


def code_to_msun(m, h):
    """1e10 Msun/h (GIZMO code mass) -> Msun."""
    return np.asarray(m, float) * 1e10 / h


def read_cutout(path, center_code, ptype, fields=()):
    """One particle type of a cutout -> ``dict(pos [physical kpc about center_code], a, h, <fields> raw)``.

    ``center_code`` (code units) is subtracted before the a/h conversion. A requested field
    absent from the file is None. Returns None when the centre, the file or the particle type is missing.
    """
    if center_code is None or not os.path.exists(path):
        return None
    with h5py.File(path, "r") as f:
        if ptype not in f:
            return None
        a, hh = float(f["Header"].attrs["Time"]), float(f["Header"].attrs["HubbleParam"])
        out = dict(a=a, h=hh, pos=(np.asarray(f[f"{ptype}/Coordinates"][:], float) - center_code) * a / hh)
        for fld in fields:
            out[fld] = np.asarray(f[f"{ptype}/{fld}"][:]) if fld in f[ptype] else None
    return out


def read_star_formation(path, min_particles=20):
    """Star particles of a cutout -> ``(formation scale factor, current mass [Msun])``; None when too few.

    Pair with :func:`~simbanator.io.catalogs.make_a_to_t` and
    :func:`~simbanator.histories.sfh.formed_mass_sfh` for an archaeological SFH (current masses:
    the old bins are low by the return fraction unless divided by ``mfrac_of`` first).
    """
    if not os.path.exists(path):
        return None
    with h5py.File(path, "r") as f:
        if "PartType4" not in f:
            return None
        a = np.asarray(f["PartType4/StellarFormationTime"][:], float)
        m = np.asarray(f["PartType4/Masses"][:], float)
        h = float(f["Header"].attrs["HubbleParam"])
    ok = np.isfinite(a) & (a > 0) & (a <= 1)
    if ok.sum() < min_particles:
        return None
    return a[ok], m[ok] * 1e10 / h


def reduced_has(path, required=(("gas", "vel"), ("star", "vel"))):
    """True when the reduced file opens and carries every ``(group, dataset)`` in ``required`` (e.g. the velocities)."""
    try:
        with h5py.File(path, "r") as f:
            return all(ds in f[grp] for grp, ds in required)
    except (OSError, KeyError):
        return False


def write_extraction_plan(path, snaps, gxs, sim_name, extra=None, attrs=None):
    """The plan file ``build_reduced_particles_job.py`` reads: ``entry_snap`` / ``entry_gx`` (+ any ``extra`` datasets).

    ``attrs`` are written as file attributes next to ``sim_name``. Returns the path.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with h5py.File(path, "w") as out:
        out.attrs["sim_name"] = sim_name
        for k, v in (attrs or {}).items():
            out.attrs[k] = v
        out.create_dataset("entry_snap", data=np.asarray(snaps, np.int32))
        out.create_dataset("entry_gx", data=np.asarray(gxs, np.int64))
        for k, v in (extra or {}).items():
            out.create_dataset(k, data=np.asarray(v))
    return path


def write_reduced_plan(path, sim_name, pairs, note, provenance=None, **attrs):
    """A plan for ``build_reduced_particles_job.py``: ``sim_name`` attr + ``entry_snap`` / ``entry_gx`` (in the
    order given) + optional ``map`` group of provenance columns the job ignores (``{name: array}``; strings
    stored as variable-length). Extra ``attrs`` go on the file. Written to ``<path>.part`` and moved into place,
    so a crash never leaves half a plan. (ks_tracks Parts 2 / 2b, box_resolution Part 2.)"""
    pairs = [(int(s), int(g)) for s, g in pairs]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = str(path) + ".part"
    with h5py.File(tmp, "w") as f:
        f.attrs["sim_name"] = sim_name
        f.attrs["note"] = note
        for k, v in attrs.items():
            f.attrs[k] = v
        f.create_dataset("entry_gx", data=np.array([g for _, g in pairs], np.int64))
        f.create_dataset("entry_snap", data=np.array([s for s, _ in pairs], np.int32))
        if provenance:
            m = f.create_group("map")
            for c, v in provenance.items():
                v = np.asarray(v)
                if v.dtype.kind in "USO":
                    m.create_dataset(c, data=np.asarray(v, dtype=object), dtype=h5py.string_dtype())
                else:
                    m.create_dataset(c, data=v.astype(np.int64) if v.dtype.kind in "iub" else v)
    os.replace(tmp, path)
    return path


def read_reduced_plan(path):
    """The (snap, gx) entries of a plan, in file order."""
    with h5py.File(path, "r") as f:
        return list(zip(f["entry_snap"][:].astype(int).tolist(), f["entry_gx"][:].astype(int).tolist()))
