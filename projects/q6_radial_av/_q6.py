"""Shared setup of the Q6 notebooks (projects/q6_radial_av, 2026-12-01).

- the Q4 peel on the m25 RT sample: :func:`peel_groups` reads the ``peel_labels`` product (written by
  projects/q4_dgr_split/the_split.ipynb), :func:`rt_groups` puts every RT galaxy in one group: the star-forming
  controls in ``SF``, a quenched galaxy in its peel group, or ``UNLABELLED`` when the peel did not place it
  (the intermediates, and the RT anchors outside the peel's sample: log M* <= 10.25 or younger than 1.5 Gyr);
- :func:`anchor_row0`: the anchor-epoch values read from the anchor caesar catalogue, in place of powderday_flux
  Part 0b's ``anchor_row0`` on the old per-anchor caesar-progen histories (``SFHDIR``, gone): row 0 of a history was
  the anchor galaxy's own catalogue entry, so this is the same number for the quenched galaxies AND the star-forming
  controls (``anchor_histories`` holds the quenched anchors only).

The AGN coupling classes these notebooks were drawn with are gone (user decision 2026-12-01): the peel is the only
division.
"""
import os

import numpy as np

__all__ = ["SF", "UNLABELLED", "peel_groups", "rt_groups", "anchor_row0"]

SF = "star_forming"
"""The group of the RT star-forming controls (the old selection's ``agn_class == "star_forming"``)."""

UNLABELLED = "unlabelled"
"""The group of a quenched RT galaxy the peel did not place."""


def peel_groups(box, groups, verbose=True):
    """``{(anchor snap, gal_id): group}`` of ``peel_labels`` for ``box``, only the ``groups`` named; ``{}`` when the
    product does not exist yet."""
    import pandas as pd
    from simbanator.io import products
    st = products.check("peel_labels")
    if st["status"] == "missing":
        if verbose:
            print("peel_labels missing: every quenched galaxy is unlabelled "
                  "(projects/q4_dgr_split/the_split.ipynb with WRITE_PEEL_LABELS = true)")
        return {}
    p = pd.read_csv(st["path"])
    p = p[p["box"].astype(str).str.strip() == box]
    out = {(int(s), int(g)): str(c) for s, g, c in zip(p["snap"], p["gal_id"], p["grp_peel"]) if str(c) in groups}
    if verbose:
        print(f"peel_labels ({box}): " + ", ".join(f"{g} {sum(v == g for v in out.values())}" for g in groups))
    return out


def rt_groups(snaps, gids, pops, peel):
    """The group of every RT galaxy (``pops`` = the selection's ``pop``, Q / SF) -> array of str."""
    out = []
    for s, g, p in zip(snaps, gids, pops):
        p = p.decode() if isinstance(p, (bytes, np.bytes_)) else str(p)
        out.append(SF if p.strip() == "SF" else peel.get((int(s), int(g)), UNLABELLED))
    return np.array(out, dtype=object).astype(str)


def anchor_row0(keys, pairs, sim):
    """Anchor-epoch values ``keys`` (caesar ``galaxy_data/dicts`` names, e.g. ``"masses.H2"``) of the galaxies
    ``pairs`` = [(anchor snap, gal_id)] -> ``{(snap, gal_id): {key: value, 'z0': anchor redshift}}`` (GroupID = row
    of the caesar file). A key the catalogue lacks is missing from the dicts (as before); a snapshot without a
    catalogue is skipped with a warning."""
    import h5py
    need = {}
    for s, g in pairs:
        need.setdefault(int(s), set()).add(int(g))
    db = {}
    for snap, gids in sorted(need.items()):
        cf = sim.get_caesar_file(snap)
        if not os.path.exists(cf):
            print(f"WARNING: no caesar file for snap {snap} -> its anchor values are missing")
            continue
        with h5py.File(cf, "r") as f:
            d = f["galaxy_data/dicts"]
            vals = {k: d[k][:] for k in keys if k in d}
            z0 = float(f["simulation_attributes"].attrs["redshift"])
        for g in sorted(gids):
            if g < len(next(iter(vals.values()), [])):
                db[(snap, g)] = {k: float(v[g]) for k, v in vals.items()}
                db[(snap, g)]["z0"] = z0
    return db
