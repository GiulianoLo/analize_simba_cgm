"""Shared code of the Q3 notebooks (projects/q3_agn_mergers, restructure step 7, 2026-12-01).

:func:`dose_table` replaces the two products the Q3 sources read and that left the registry with the rejected AGN
divisions (2026-11-27 / 2026-12-01): ``ism_prediction_agn_classes`` (paper_ism_prediction_boxes Part 6a: SFT / QT /
tau_q, w_pre, the onset, the classes) and ``ism_prediction_xray_exposure`` (its Part 9: the exposure integrals since
SFT). It keeps the CONTINUOUS measurements only (no class, no route) and computes them on the shared products:

- the chains are ``anchor_histories`` (G4: star-ID links in cis25 / cis100, caesar progen in cis50 / cis50nox), the
  events G3's ``critical_points`` (D1: SFR = 0 snapshots dropped);
- the jet weight follows D2 (a non-accreting BH has w_jet = 0), so ``w_pre`` and the doses are lower where the BH
  sleeps than in Part 6a / Part 9;
- the integrals are Part 9's own function, :func:`simbanator.agn.exposure_integrals`;
- the X-ray onset is G3's ``t_x1`` (the X-ray state: a full-speed jet AND gas-poor), not Part 6a's first snapshot
  with the gated jet weight >= 0.5; ``lag_onset`` = t_x1 - t_SFT;
- cis50nox gets its WOULD-BE dose (the jets fire, the X-ray energy is never injected).
"""
import numpy as np
import pandas as pd

from simbanator import agn
from simbanator.histories import branch_pass
from simbanator.io import products

KEY = ["box", "snap", "gal_id"]
DOSE_COLUMNS = ["t_sft", "t_qt", "tau_q", "t_ign", "t_jet", "t_x1", "lag_onset", "w_pre", "dt_sft", "dt_qt", "e_x", "e_jet",
                "e_x_qt", "e_x_pre", "e_jet_pre", "t_gaspoor", "f_x", "f_jet", "r_x", "lag_gate", "gate_at_sft",
                "fgas_sft", "fgas_anchor"]


def dose_table(sample, boxes=None, drop_broken=True, pre_window=1.0, gate=0.2, jet_logmbh=7.5, jet_fedd=0.2,
               w_full=0.999, verbose=True):
    """The AGN dose of every ``sample`` row (``box``, ``snap``, ``gal_id``) with a chain -> DataFrame KEY + DOSE_COLUMNS.

    ``boxes``: the runs to do (default every box of ``sample``); a box without ``anchor_histories`` or
    ``critical_points`` is skipped (and said). Rows without a chain (or on a dropped broken one) are absent: merge
    with ``how="left"``. Times in Gyr.
    """
    boxes = list(dict.fromkeys(sample["box"])) if boxes is None else list(boxes)
    out = []
    for box in boxes:
        st = {n: products.check(n, box=box) for n in ("anchor_histories", "critical_points")}
        miss = [n for n, s in st.items() if s["status"] == "missing"]
        if miss:
            if verbose:
                print(f"dose_table {box:9s} SKIPPED: missing " + ", ".join(miss))
            continue
        smp = sample.loc[sample["box"] == box, KEY]
        if not len(smp):
            continue
        F, R = branch_pass(box, sample=smp, hist_file=st["anchor_histories"]["path"],
                           events=pd.read_csv(st["critical_points"]["path"]), quantities=("wjet", "xcoup", "lfgas"),
                           epochs=("sft",), drop_broken=drop_broken, gate=gate, jet_logmbh=jet_logmbh,
                           jet_fedd=jet_fedd, w_full=w_full, verbose=False)
        rows = []
        for r in F.itertuples():
            s = R[r.ridx]
            t = np.asarray(s["t"], float)
            fg = np.where(np.isfinite(s["lfgas"]), 10.0 ** np.asarray(s["lfgas"], float), 0.0)   # no gas = gas-poor
            ev = bool(np.isfinite(r.t_sft) and np.isfinite(r.t_qt))
            d = agn.exposure_integrals(t, s["xcoup"], s["wjet"], fg, r.t_sft, r.t_qt, pre_window_gyr=pre_window,
                                       gate=gate)
            rows.append(dict(box=box, snap=int(r.snap), gal_id=int(r.gal_id), t_sft=r.t_sft, t_qt=r.t_qt,
                             tau_q=r.tau_q, t_ign=r.t_ign, t_jet=r.t_jet, t_x1=r.t_x1,
                             lag_onset=r.t_x1 - r.t_sft if ev else np.nan,
                             w_pre=agn.pre_event_mean(t, s["wjet"], r.t_sft, pre_window)[0] if ev else np.nan,
                             **{k: d[k] for k in DOSE_COLUMNS if k in d}))
        T = pd.DataFrame(rows, columns=KEY + DOSE_COLUMNS)
        if verbose:
            print(f"dose_table {box:9s} {len(T):5d} of {len(smp)} sample rows on a chain, {int(np.isfinite(T['e_x']).sum())} with "
                  f"a quench event (E_x defined)")
        out.append(T)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=KEY + DOSE_COLUMNS)
