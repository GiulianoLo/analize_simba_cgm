"""Step 7, Q4 (projects/q4_dgr_split): what separates the high-DGR from the low-DGR quenched galaxies (2026-12-01).

    python tools/restructure/build_q4.py          # writes projects/q4_dgr_split/*.ipynb + params.toml

Sources = the local notebooks (code identical to the cluster copies on 2026-12-01; the local ones keep the outputs).
User decisions 2026-12-01: three notebooks + one panel of the rejected divisions.

  the_split      starburst_vs_aging Part 0 + Part 1 -> _ba.py (view V1 on the library); Part 1b = THE PEEL
                 (selection.peel, writes the peel_labels product every project reads), Parts 1c, 2, 3; views V2 / V3
                 (the canonical dusty_qgs_kappa Parts 6 / 7, agn_states Parts 22 / 23 merged into them) drawn under
                 the peel AND the kappa_gas division (the two live divisions)
  origin         dusty_qgs_kappa_selection Parts 4, 4b, 11, 14, 15 (fixed: no double exponential), 16 on _kap.py
                 (its Parts 0 + 2 + 3, params [origin]), then agn_states_dusty_vs_pure Parts 16, 35 on _agn.py (its
                 Parts 0 + 2a, params [origin_agn]); both standalone (no [common]): their samples are their own
  paper_figures  starburst_vs_aging Parts 10-12b on _ba.py; the peel re-run and checked against peel_labels
  (no rejected.ipynb: user decision 2026-12-01, no trace of the AGN coupling-class division in the live code)

Knobs: the Part 0 / Part 1 / peel knobs -> [common] (both the_split and paper_figures peel with them); every other
cell's literal knobs -> its notebook's section. The environment-variable knobs become literals first (their defaults).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from nbsplit import build, save, write_params, extract_knobs  # noqa: E402

SRC = {"sba": ROOT / "starburst_vs_aging.ipynb", "kap": ROOT / "dusty_qgs_kappa_selection.ipynb",
       "agn": ROOT / "agn_states_dusty_vs_pure.ipynb"}
OUT = ROOT / "projects" / "q4_dgr_split"
NBS = {k: json.load(open(p)) for k, p in SRC.items()}       # loaded once; the env edits are applied in memory
NB = {k: d["cells"] for k, d in NBS.items()}


def src(nb, i):
    return "".join(NB[nb][i]["source"])


def edited(nb, i, *pairs):
    """Cell source with exact replacements (each asserted once)."""
    s = src(nb, i)
    for old, new in pairs:
        assert s.count(old) == 1, f"{nb}[{i}]: {s.count(old)} matches for {old[:70]!r}"
        s = s.replace(old, new)
    return s


# ── the environment-variable knobs -> literals (their defaults), before the knobs are extracted ─────────────────
ENV_EDITS = [
    ("sba", 1, 'XRAY_FGAS_MAX = float(os.environ.get("XRAY_FGAS_MAX", "0.2"))', "XRAY_FGAS_MAX = 0.2"),
    ("sba", 1, 'NBOOT = int(os.environ.get("BA_NBOOT", "400"))    # the bootstrap band; drop it for a smoke test',
     "NBOOT = 400    # the bootstrap band; drop it for a smoke test"),
    ("sba", 7, 'P1C_TEST  = bool(int(os.environ.get("BA_TEST", "0")))', "P1C_TEST  = False"),
    ("sba", 9, 'P2_TEST   = bool(int(os.environ.get("BA_TEST", "0")))   # ALSO run Silverman on each axis drawn (env BA_TEST=1)',
     "P2_TEST   = False   # ALSO run Silverman on each axis drawn"),
    ("sba", 9, 'P2_SILV_K, P2_SILV_N, P2_SILV_P = 1, int(os.environ.get("BA_SILV", "200")), 0.10',
     "P2_SILV_K, P2_SILV_N, P2_SILV_P = 1, 200, 0.10"),
    ("sba", 6, "`BA_TEST=1` adds", "`P1C_TEST = true` (params.toml) adds"),
    # Part 1c: at k = 0 (or k = n) the flat-prior Beta band does not contain k/n, so the drawn error bar went negative
    # (older matplotlib drew it silently; 3.5+ raises). The bars are clipped at 0; the printed bands are unchanged.
    ("sba", 7, '_el.append(_rr[0]["fast"] - _rr[0]["fast_lo"])', '_el.append(max(0.0, _rr[0]["fast"] - _rr[0]["fast_lo"]))'),
    ("sba", 7, '_eh.append(_rr[0]["fast_hi"] - _rr[0]["fast"])', '_eh.append(max(0.0, _rr[0]["fast_hi"] - _rr[0]["fast"]))'),
    # origin: the env knobs of dusty_qgs_kappa_selection / agn_states_dusty_vs_pure Part 0 (+ agn Part 2a)
    ("kap", 1, 'float(os.environ.get("XRAY_FGAS_MAX", "0.2"))', "0.2"),
    ("kap", 1, 'int(os.environ.get("AGN_NBOOT", "500"))', "500"),
    ("agn", 1, 'float(os.environ.get("XRAY_FGAS_MAX", "0.2"))', "0.2"),
    ("agn", 1, 'int(os.environ.get("AGN_NBOOT", "500"))', "500"),
    ("agn", 5, 'float(os.environ.get("P7_FEDD_ACT", "1e-4"))', "1e-4"),
    # the_split (user 2026-12-01): no galaxy SIZE in what it shows - caesar's half-mass radii of few-particle galaxies are
    # not an observer's sizes, and Sigma_H2 / Sigma_gas are built on R50(gas) (caesar has no H2 radius). The branch pass
    # still computes them ([common] P1_TRK, P1_PKQ / P1_MNQ: paper_figures' Figure 3 reads them)
    ("sba", 11, 'P3_TRK   = ["ldh2", "lms", "lssfr", "age", "lmdot", "lsig_h2", "comp", "kappa_gas", "lfgas", "lfd", "lfh2"]',
     'P3_TRK   = ["ldh2", "lms", "lssfr", "age", "lmdot", "kappa_gas", "lfgas", "lfd", "lfh2"]'),
    # origin Part 11 (agn Part 21): the ks epochs no longer carry the AGN class (2026-12-01)
    ("agn", 37, '"tau_q_gyr", "agn_class", "xstr_quench",', '"tau_q_gyr", "xstr_quench",'),
    # paper_figures: Part 10's Silverman switch
    ("sba", 33, 'bool(int(os.environ.get("BA_PSILV", "0")))', "False"),
]
for nb, i, old, new in ENV_EDITS:
    s = src(nb, i)
    assert s.count(old) == 1, f"env edit {nb}[{i}]: {s.count(old)} matches for {old[:60]!r}"
    NB[nb][i]["source"] = s.replace(old, new).splitlines(keepends=True)

# ── origin Part 2 (kappa Part 9, moved from Q3 2026-12-01): the branch INDEX comes from the same chains as its tracks ──
# Block (B) walked the caesar most-massive-progenitor pointers (the progen_links sidecars, cached in kappa_m25_branch_ids)
# while block (A) reads the star-ID anchor_histories: two different chains. The index is now the histories' cat_idx.
_K9 = src("kap", 21).split("\n")
_b0 = [k for k, l in enumerate(_K9) if l.strip().startswith("# ── (B) the branch INDEX")]
_b1 = [k for k, l in enumerate(_K9) if l.strip().startswith('BR9["t"] = BR9["snap"].map(T9)')]
assert len(_b0) == 1 and len(_b1) == 1, (_b0, _b1)
_K9 = _K9[:_b0[0]] + """    # ── (B) the branch INDEX on the SAME chains as (A): the anchor histories' cat_idx (2026-12-01; it was a separate
    #    most-massive-progenitor walk over the caesar progen_links sidecars, cached in kappa_m25_branch_ids) ──
    _rows9 = []
    with h5py.File(HIST_FILE.format(box=P9_BOX), "r") as _f9:
        for _k9 in _f9:
            _g9 = _f9[_k9]; _a9 = int(_k9[4:])
            if "cat_idx" not in _g9:
                continue
            _ids = np.asarray(_g9["gal_ids"][:]).astype(np.int64)
            _sn9 = np.asarray(_g9["snaps"][:]).astype(int)
            _ci9 = np.asarray(_g9["cat_idx"][:], float)
            for _j, _gid in enumerate(_ids):
                if (_a9, int(_gid)) not in CH9:
                    continue
                for _s_, _x in zip(_sn9, _ci9[:, _j]):
                    if np.isfinite(_x) and _x >= 0:
                        _rows9.append((_a9, int(_gid), int(_s_), int(_x)))
    BR9 = pd.DataFrame(_rows9, columns=["anchor_snap", "gal_id", "snap", "gx"]).astype(int)
    _ncov9 = BR9.groupby(["anchor_snap", "gal_id"]).ngroups if len(BR9) else 0
    print(f"  the branch index (anchor histories' cat_idx): {len(BR9)} nodes, {_ncov9} chains")
    if _ncov9 < len(CH9):
        print(f"  WARNING: {len(CH9) - _ncov9} of the {len(CH9)} anchor rows have no cat_idx (anchor histories built before "
              "2026-11-30? re-run projects/pipeline/jobs/submit_anchor_histories.sh); Parts 9-13 run on the rest")""".split("\n") + _K9[_b1[0]:]
_K9 = "\n".join(_K9)
for _old, _new in (('P9_LINKDIR = str(output_dir("{box}", "progen_links"))   # the m25 merger-tree sidecars\n', ""),
                   ('P9_IDX     = str(products.path("kappa_m25_branch_ids"))                  # the branch index cache (delete to rebuild)\n', ""),
                   ("P9_SMIN    = 10             # the walk stops here (below the sidecars' range; the branch simply ends)\n", ""),
                   ('"Part 9: {HIST_FILE.format(box=P9_BOX)} is missing — paper_ism_prediction_boxes Part 6a builds it."',
                    '"Part 9: {HIST_FILE.format(box=P9_BOX)} is missing — projects/pipeline/jobs/submit_anchor_histories.sh builds it."')):
    assert _K9.count(_old) == 1, _old[:50]
    _K9 = _K9.replace(_old, _new)
_old9 = """# THE BRANCH INDEX is built here too, because Parts 10-12 need it: the most-massive-progenitor walk of every m25 galaxy of
# Part 0's sample, snapshot by snapshot, from its anchor back to the start of its chain — (anchor_snap, gal_id) -> gx(snap).
# It comes from the same merger-tree pointer the histories were built from (caesar tree_data/progen_galaxy_star, and for m25 —
# whose shared catalogues never got a tree — the progen_links sidecar find_progen_m25_job.py wrote), and it is cached."""
assert _K9.count(_old9) == 1
_K9 = _K9.replace(_old9, """# THE BRANCH INDEX is built here too, because Parts 10-12 need it: (anchor_snap, gal_id) -> gx(snap), the catalogue index
# of every snapshot of the chain, read from the anchor histories' cat_idx (the same star-ID chain as the tracks).""")
NB["kap"][21]["source"] = _K9.splitlines(keepends=True)
_M9 = src("kap", 20)
_i9 = _M9.index("This part also builds **the branch index**")
_j9 = _M9.index("\n\n", _i9) if "\n\n" in _M9[_i9:] else len(_M9)
NB["kap"][20]["source"] = (_M9[:_i9] + "This part also builds **the branch index** Parts 10–13 need: $(\\text{anchor snap}, \\text{gal id}) "
                           "\\rightarrow g_x(\\text{snap})$, the catalogue index at every snapshot of the chain, read from the anchor "
                           "histories' `cat_idx` (the same star-ID chain as the tracks; 2026-12-01: it was a separate caesar "
                           "most-massive-progenitor walk)." + _M9[_j9:]).splitlines(keepends=True)
for _c, _o, _n in ((32, "and 9 already read (`ism_prediction_histories_{box}.hdf5`)", "and 9 already read (`anchor_histories_{box}.hdf5`)"),
                   (33, "Part 3 and Part 9 already read (ism_prediction_histories_{box}.hdf5)", "Part 3 and Part 9 already read (anchor_histories_{box}.hdf5)")):
    _t = src("kap", _c); assert _t.count(_o) == 1, _o
    NB["kap"][_c]["source"] = _t.replace(_o, _n).splitlines(keepends=True)

def _lines_cut0(s, start, end, new=()):
    """Replace from the line starting (after indentation) with ``start`` up to, not including, the one starting with
    ``end`` (or to the end of the text when ``end`` is "\x00END") by ``new``; each marker must start exactly one line."""
    L = s.split("\n")
    i = [k for k, l in enumerate(L) if l.strip().startswith(start)]
    j = [len(L)] if end == "\x00END" else [k for k, l in enumerate(L) if l.strip().startswith(end)]
    assert len(i) == 1 and len(j) == 1 and j[0] > i[0], (start[:40], len(i), end[:40], len(j))
    return "\n".join(L[:i[0]] + list(new) + L[j[0]:])


# ── origin Part 10 (agn Part 16): the three routes (a rejected division) are stripped (user 2026-12-01): the DGR under the
#    quenching speed only, and the quenching-time distribution behind it ──
NB["agn"][26]["source"] = ("""## Part 16 — the DGR under the quenching speed, and the quenching-time distribution behind it

The division a quenched sample is usually cut with is the **speed of the quenching itself**,

$$r_q \;=\; \\log_{10}\\frac{\\tau_q}{\\tau(z)}\\ ,\\qquad \\tau_q \;=\; t_{\\rm QT}-t_{\\rm SFT}\\ ,$$

*fast* below `P16_TSQ_CUT` and *slow* at or above it (with the default $\\tau(z)$ this is the fast / slow dichotomy of the
other projects). **(a)** the dust-to-gas ratio cut by quenching speed; **(b)** the distribution of $r_q$ itself, which is
what the cut is drawn on.

**What $\\tau(z)$ is.** `t_sft` and `t_qt` are **cosmic** times (G3's critical points), so the age of the universe at the
quenching epoch *is* $t_{\\rm QT}$ and the default needs no cosmology. The printed clock check, median$(t_{\\rm anchor} -
t_{\\rm H}(z_{\\rm anchor}))$, says the branch times and the catalogue's age are the same clock. `P16_TAU` switches $\\tau(z)$ to
the anchor's $t_{\\rm H}$ or to the Hubble time $1/H(z_{\\rm QT})$.

**Which DGR.** `P16_DGR = "dh2"` is $\\log M_{\\rm dust}/M_{\\rm H_2}$ (bare H$_2$), `"dg"` $\\log M_{\\rm dust}/M_{\\rm gas}$; the figure stem
carries the choice.

**(a) is the test.** The quenching speed knows nothing about the dust: if the two histograms sit on top of each other,
the dust-to-gas ratio of a quenched galaxy is not set by how fast it quenched. The AUC is that statement as a number, and
$\\rho(r_q, {\\rm DGR})$ is the version that needs no cut at all.

**(b) is the sanity check on the division.** A fast/slow dichotomy is only worth drawing if $r_q$ really is two
populations: the density's interior minima (a Gaussian KDE) and $\\Delta$BIC$(2\\,{\\rm vs}\\,1)$ of a 1-D Gaussian mixture
(EM in the cell); "bimodal" only when both say so ($\\Delta$BIC $>$ `P16_DBIC` **and** a real trough). Drawn with it: the
**parent population** (`P16_PARENT`, every galaxy of the box with a quench event, none of the notebook's cuts), the cut, and
the snapshot-cadence floor. One point per quenching event (`P16_UNIQ` merges anchors of the same galaxy); (a) keeps every
anchor.

Output: `agn_states_dgr_<dgr>_vs_quenching_speed.{png,pdf}`, `agn_states_dgr_vs_quenching_speed.csv`,
`agn_states_dgr_vs_quenching_speed_contrasts.csv` (fast vs slow) and `agn_states_quenching_time_bimodality.csv`.
""").splitlines(keepends=True)
_P16 = src("agn", 27)
_P16 = _lines_cut0(_P16, "# ── Part 16 — the DGR under two divisions", "P16_DGR     =", [
    "# ── Part 16 — the DGR under the quenching speed, and the quenching-time distribution behind it ──",
    "# r_q = log10(tau_q / tau(z)) with tau_q = t_QT - t_SFT, fast below P16_TSQ_CUT and slow above it. (a) the DGR cut by it;",
    "# (b) the distribution of r_q (is it BIMODAL?), for this sample and the parent population, with two tests (the density's",
    "# interior minima, and BIC(1) - BIC(2) of a Gaussian mixture). tau(z): t_SFT / t_QT are COSMIC times, so tau = t_QT needs",
    "# no cosmology; \"anchor\" and \"hubble\" are the two other readings, one knob away."])
_P16 = _lines_cut0(_P16, "_r = [c for c in con16 if c[\"box\"] == b and c[\"split\"] == \"route\"", "_rho, _p = spearmanr(", [
    "        _s = [c for c in con16 if c[\"box\"] == b and np.isfinite(c[\"auc\"])]",
    "        if _s:",
    "            best16[b] = _s[0]"])
_P16 = _lines_cut0(_P16, "# (a) the DGR, split by the three routes", "# (b) the same DGR, split by the quenching speed")
for _o, _n in (
        (' (deliberately not the route colours)', ''),
        ('needs Part 2a\'s DOSE frame (the routes and the anchor columns)', 'needs Part 2a\'s DOSE frame (the anchor columns)'),
        ("# ── the frame: Part 2a's routed anchors + the quenching timings", "# ── the frame: Part 2a's anchors + the quenching timings"),
        ('print(f"Part 16 — the DGR ({P16_DGR}) distribution under TWO divisions of the same {len(D16)} galaxy-anchors (the three AGN "\n'
         '          f"routes of Part 2a, and the quenching SPEED), and the distribution of the quenching time itself.")',
         'print(f"Part 16 — the DGR ({P16_DGR}) distribution of {len(D16)} galaxy-anchors under the quenching SPEED, and the "\n'
         '          f"distribution of the quenching time itself.")'),
        ('print(f"  {_n16_0} routed anchors -> {len(D16)} used"', 'print(f"  {_n16_0} anchors -> {len(D16)} used"'),
        ('for split, groups, col in (("route", G3, "grp"), ("speed", SP16, "speed")):', 'for split, groups, col in (("speed", SP16, "speed"),):'),
        ('for split, pairs in (("route", GPAIRS), ("speed", [(SP16[0], SP16[1])])):', 'for split, pairs in (("speed", [(SP16[0], SP16[1])]),):'),
        ('col = "grp" if split == "route" else "speed"', 'col = "speed"'),
        ('{GSHORT.get(g1, g1)[:14]:>14s} vs {GSHORT.get(g0, g0)[:14]:<14s}', '{g1[:14]:>14s} vs {g0[:14]:<14s}'),
        ('# (b) the same DGR, split by the quenching speed\n        ax = axs[ri, 1]', '# (a) the DGR, split by the quenching speed\n        ax = axs[ri, 0]'),
        ('ax.text(0.985, 0.965, f"fast vs slow AUC {best16[b][1][\'auc\']:.2f}"', 'ax.text(0.985, 0.965, f"fast vs slow AUC {best16[b][\'auc\']:.2f}"'),
        ('# (c) the quenching time itself: the distribution the fast / slow division is drawn on\n        ax = axs[ri, 2]',
         '# (b) the quenching time itself: the distribution the fast / slow division is drawn on\n        ax = axs[ri, 1]'),
        ('fig, axs = plt.subplots(len(BOXES_OK), 3, figsize=(4.9 * 3,', 'fig, axs = plt.subplots(len(BOXES_OK), 2, figsize=(4.9 * 2,'),
        ('for ci in range(3):', 'for ci in range(2):'),
        ('if ci < 2:\n                axs[ri, ci].set_xlim(lo16, hi16)', 'if ci < 1:\n                axs[ri, ci].set_xlim(lo16, hi16)'),
        ('axs[ri, ci].set_xlabel([DGR_LAB, DGR_LAB, rf"$r_q', 'axs[ri, ci].set_xlabel([DGR_LAB, rf"$r_q'),
        ('for ci, t in enumerate([f"(a) {DGR_LAB} — the three AGN routes", f"(b) {DGR_LAB} — fast vs slow quenching",\n'
         '                                    "(c) the quenching time itself — bimodal?"]):',
         'for ci, t in enumerate([f"(a) {DGR_LAB} — fast vs slow quenching", "(b) the quenching time itself — bimodal?"]):'),
        ('fig.suptitle(rf"the dust-to-gas ratio under two divisions of the same sample: the AGN-timing routes, and the quenching speed "',
         'fig.suptitle(rf"the dust-to-gas ratio under the quenching speed "'),
        ('+ "\\n" + r"(c) is the distribution that cut is drawn on', '+ "\\n" + r"(b) is the distribution that cut is drawn on'),
):
    assert _P16.count(_o) == 1, (_P16.count(_o), _o[:70])
    _P16 = _P16.replace(_o, _n)
_P16 = _lines_cut0(_P16, 'print("READ IT LIKE THIS: (a) and (b) are the SAME galaxies', "\x00END", [
    '    print("READ IT LIKE THIS: (a) asks whether the quenching SPEED, which knows nothing about the dust, separates the DGR; "',
    '          "(b) is the check on the division itself: the fast / slow dichotomy is worth drawing only if r_q is really two "',
    '          f"populations. Where (b) comes out unimodal, the cut at {P16_TSQ_CUT:g} is a slice through one continuous distribution, "',
    '          "and a null result in (a) says the dust does not care about the quenching speed anywhere along it "',
    '          "(rho(r_q, DGR) above needs no cut at all).")'])
for _gone in ("route", "G3", "GPAIRS", "GRPS", "GSHORT"):
    assert _gone not in _P16, f"agn Part 16 still uses {_gone}"
NB["agn"][27]["source"] = _P16.splitlines(keepends=True)
NB["agn"][27]["outputs"], NB["agn"][27]["execution_count"] = [], None   # its outputs drew the routes

# ── [common]: Part 0 + Part 1 + the peel's knobs, the ones the Q4 notebooks use ─────────────────────────────────────
_PEEL_HEAD = src("sba", 5).split("\n\ndef _col_kde")[0]           # the knob block of Part 1b
_, _K0, _ = extract_knobs(src("sba", 1), "common")
_, _K1, _ = extract_knobs(src("sba", 3), "common")
_, _K5, _ = extract_knobs(_PEEL_HEAD, "common")
NOT_COMMON = {"P1_LAB", "P1_EV", "EPOCHS", "PK_EPOCH", "P1_FALLBACK", "P1_JUMP", "P1_FP", "P1_FPDEC", "GK", "GCOL",
              "GLAB", "GSH", "KAPPA_ISO", "KAPPA_VARF", "KAPPA_WEFF", "IN", "KIN", "KSEL", "OUT", "_EVTEX",
              "P1D_COL", "P1D_KEEP", "P1B_CMAP", "P1D_SCAN", "P1D_Q", "_CTX", "BOXES_ALL", "KEY", "PAPER_RC",
              "HAVE", "BOXES_OK"}
# P1_JUMP / P1_FP / P1_FPDEC are the critical_points job's now (broken chains + the de-duplication fingerprint);
# P1D_KEEP is gone (the membership is always written: the peel_labels product); P1B_CMAP / P1D_SCAN / P1D_Q are the
# figure knobs of the_split's Part 1.
EXTRA_COMMON = [
    ("TG_LO", -3.0, ["THE CLOCK: TG = histories.branches.clock_grid(TG_LO, TG_HI, TG_STEP), t - t_event [Gyr]",
                     "(starburst_vs_aging's np.arange(-3.0, 4.001, 0.25))"]),
    ("TG_HI", 4.0, []),
    ("TG_STEP", 0.25, []),
]
COMMON = []
for k, v, c in _K0 + _K1 + _K5:
    if k in NOT_COMMON:
        continue
    COMMON.append((k, v, c))
COMMON += EXTRA_COMMON
for k, _, c in COMMON:                                  # XRAY_FGAS_MAX / NBOOT: say they were environment variables
    if k == "XRAY_FGAS_MAX":
        c[:] = ["SIMBA's X-ray condition, M_gas/M_* below this (Dave+19); was the env variable XRAY_FGAS_MAX"]
    if k == "NBOOT":
        c[:] = ["the bootstrap band (was the env variable BA_NBOOT); drop it for a smoke test"]


# ── the_split ─────────────────────────────────────────────────────────────────────────────────────────────────
def setup(section, extra=""):
    return ("code", "# ── setup: the knobs (params.toml [common] + [" + section + "]), Part 0 (_ba.py) and Part 1, the branch "
            "pass of every box (view V1) ──\n"
            "from simbanator.io import params\n"
            f"globals().update(params.load(\"q4_dgr_split\", \"{section}\"))\n"
            "from _ba import *\n"
            "B1, FR, _BX1 = branch_state(P1_BOXES)\n"
            "BOXES_OK = list(_BX1)\n" + extra)


SPLIT_INTRO = """# Q4 — the split: which quenched galaxies keep their dust

**The question (Q4).** Long after quenching, some quenched galaxies hold a high dust-to-gas ratio and some a low one.
What separates them: the quenching time, the AGN mode, or the lead time from the AGN activation to the quenching?

This notebook makes **the division** every other project reads, and draws it:

- **Part 1 — the peel** (`selection.peel`): the map of $\\log M_{\\rm dust}/M_\\star$ on the jet clock, its two bright
  regions, and the three groups (dusty QGs / dust-poor QGs / intermediate). It writes the **`peel_labels`** product
  (`output/box_resolution/divisions/peel_labels.csv`): the other projects read the groups from there, never by re-running
  the peel (D4: an analysis is divided only when it names a division).
- **Part 1c** — does the peel divide the quenching time (SIMBA's fast / slow modes)?
- **Part 2** — the division adopted: the peel's two groups become `burst` / `aging` for Part 3 (the scalar-axis
  browser of starburst_vs_aging Part 2 is not ported: user 2026-12-01, it adds nothing to the peel).
- **Part 3** — the two groups on the clock.
- **Parts 4-5 — the views V2 / V3** (`plotting.view_division`, `plotting.view_resolved`) under the two live
  divisions: the peel, and the gas kinematics ($\\kappa_{\\rm gas}$ significance, `dusty_qgs_kappa_selection`'s cut).

Split from `starburst_vs_aging.ipynb` (Parts 0, 1, 1b, 1c, 2, 3), `dusty_qgs_kappa_selection.ipynb` (Parts 6, 7) and
`agn_states_dusty_vs_pure.ipynb` (Parts 22, 23, merged into them) on 2026-12-01. What changed:
- Parts 0-1 are `_ba.py` on the library (view V1): the histories are the shared G4 product `anchor_histories`
  (star-ID chains, the kinematics on the same chain) and the events the G3 product `critical_points` (D1). The old
  kinematic sidecar and the SFT / QT of the old `ism_prediction` event table are not read any more.
- The peel is `simbanator.selection.peel`, the same cell line by line (checked on the cluster products: identical
  groups, regions, stage maps and overlaps); its knobs are in `params.toml [common]` so `paper_figures` peels the same
  way. Everything is written to `output/box_resolution/q4_dgr_split/`.
- No environment variables: `XRAY_FGAS_MAX`, `NBOOT`, `P1C_TEST`, `P2_TEST`, `P2_SILV_N` are knobs.

Next: `origin.ipynb` (where and when the split is made), `paper_figures.ipynb` (figures 1-3), `rejected.ipynb`.
"""

P1_MD_EDITS = [
    ("## Part 1b — the selection: the peel", "## Part 1 — the selection: the peel"),
]

_c5 = src("sba", 5)
_FIG = _c5[_c5.index("# ── FIG 1 — the three stages"):_c5.index("# ── the membership, carried back to the branch table")]

P1_CODE = '''# ── Part 1 — THE SELECTION: the peel (simbanator.selection.peel; knobs P1B_* / P1D_* in params.toml [common]) ──
# STAGE 1  the whole map: the brightest connected region at HIGH f_dust -> GROUP 1 (P1D_NAMES[0]).
# STAGE 2  the same map WITHOUT group 1's tracks: the brightest region at LOW f_dust -> GROUP 2.
# STAGE 3  what is left -> GROUP 3, the intermediates.  Calibrated on P1D_CAL (pooled), the same cells peeled off
#          every box.  The membership is written to the peel_labels product (every project reads it from there).
# figure knobs: P1B_CMAP, P1D_Q, P1D_SCAN (params.toml [the_split])
from simbanator.selection import peel as _P
PEELRES = run_peel(B1, _BX1)
PEEL, _YE, _YC = PEELRES["boxes"], PEELRES["ye"], PEELRES["yc"]
_CALB, _MASKS, _NOTE = PEELRES["calibrated_on"], PEELRES["masks"], PEELRES["notes"]
print(f"THE PEEL on {P1D_ON} over the {P1B_CLOCK} clock  —  regions after t = {P1D_T0:+g} Gyr, bright = "
      f"{P1D_BRIGHT:g} of the peak of its own side of the valley, a track joins at {P1D_NHIT} epochs inside")
if _CALB:
    print(f"  CALIBRATED on {' + '.join(_CALB)} pooled ({sum(len(PEEL[b]['A']) for b in _CALB)} galaxies) and the "
          f"SAME CELLS peeled off every box — a box is never asked to find regions it has no statistics for."
          + ("   [" + "; ".join(_NOTE) + "]" if _NOTE else ""))
else:
    print("  each box finds its own regions (P1D_CAL = None)")

# ── how restrictive to be: what the other settings would give ──
if P1D_SCAN and _CALB:
    _w3 = max(10, max(len(str(g)) for g in _G3) + 2)
    print(f"  HOW RESTRICTIVE?  the calibration pool under other settings — the row marked <- is the one in force:")
    print(f"      {'bright':>8s} {'nhit':>5s}" + "".join(f"{g:>{_w3}s}" for g in _G3) + f"{'crossers':>10s}{'overlap':>9s}")
    for _s in _P.restrictiveness(np.vstack([PEEL[b]["A"] for b in _CALB]), TG, _YE, _YC, PEELRES["config"]):
        print(f"      {_s['bright']:8.2f} {_s['nhit']:5d}" + "".join(f"{_s[g]:{_w3}d}" for g in _G3)
              + f"{_s['crossers']:10d}" + (f"{_s['overlap'] * 100:8.0f} %" if np.isfinite(_s['overlap']) else "      n/a")
              + (" <-" if _s["current"] else "   "))
    print("      crossers = tracks that qualify for BOTH regions (P1D_PURE sends them to the intermediates);\\n"
          "      overlap = the share of the upper group that also enters the lower region, measured BEFORE that.")

# ── the membership, box by box ──
ROW1D = []
for _b in _BX1:
    _p = PEEL[_b]; _grp, _xo, _xo2, _nb = _p["grp"], _p["overlap"], _p["overlap_back"], _p["crossers"]
    print(f"  {_b:9s} " + "  ".join(f"{g} {int((_grp == g).sum()):4d}" for g in _G3)
          + f"   unlabelled {int((_grp == '').sum()):4d} of {len(_grp)}"
          + (f";  {_xo * 100:3.0f} % of the {_G3[0]} group ALSO enters the {_G3[1]} region" if np.isfinite(_xo) else
             ";  no " + ("upper" if _p["masks"][0] is None else "lower") + " region")
          + (f", {_xo2 * 100:3.0f} % the other way" if np.isfinite(_xo2) else "")
          + (f";  {_nb} crossers -> the intermediates" if _nb and P1D_PURE else
             f";  {_nb} crossers kept in {_G3[0]}" if _nb else "")
          + ("   [" + "; ".join(_p["notes"]) + "]" if _p["notes"] and not _CALB else ""))
    for _g in _G3:
        ROW1D.append(dict(box=_b, group=_g, n=int((_grp == _g).sum()), overlap_hi_into_lo=_xo,
                          calibrated_on="+".join(_CALB) if _CALB else _b, quantity=P1D_ON, clock=P1B_CLOCK))
print("      THE OVERLAP IS THE POINT OF STAGE 2: a high fraction means the two bright regions are the SAME\\n"
      "      galaxies caught at two times — one story, seen twice.  A low one means they are two populations.")

''' + _FIG + '''# ── the membership: on every branch row (B1[box]["F"]["grp_peel"], set by run_peel), FR, and the product ──
FR = pd.concat([B1[b]["F"] for b in _BX1], ignore_index=True)
print(f"\\nthe membership is in FR['grp_peel'] (anchors of one galaxy inherit it through gid): "
      + ", ".join(f"{g} {int((FR['grp_peel'] == g).sum())}" for g in _G3)
      + f", unlabelled {int((FR['grp_peel'] == '').sum())} branch rows")
pd.DataFrame(ROW1D).to_csv(os.path.join(OUT, f"split_peel_{P1D_ON}_{P1B_CLOCK}.csv"), index=False)
PEEL_LABELS = peel_table(B1, _BX1)
if WRITE_PEEL_LABELS:
    _pl = products.path("peel_labels")
    os.makedirs(os.path.dirname(_pl), exist_ok=True)
    PEEL_LABELS.to_csv(_pl, index=False)
    products.stamp(_pl, "peel_labels", tree_links={b: tree_links_for(b) for b in _BX1},
                   peel={k: (list(v) if isinstance(v, tuple) else v) for k, v in peel_knobs().items()},
                   boxes=list(_BX1))
    print(f"product peel_labels -> {_pl}  ({len(PEEL_LABELS)} branch rows)")
else:
    _st = products.check("peel_labels")
    print(f"WRITE_PEEL_LABELS = false: nothing written; the product on disk is {_st['status']} ({_st['path']})")
    if _st["status"] != "missing":
        _old = pd.read_csv(_st["path"]).fillna({"grp_peel": ""})
        _m = PEEL_LABELS.merge(_old, on=KEY, how="outer", suffixes=("", "_disk"), indicator=True)
        _b = _m[_m["_merge"] == "both"]
        print(f"  vs the file: {int((_m['_merge'] == 'both').sum())} rows in both, "
              f"{int((_m['_merge'] == 'left_only').sum())} only here, {int((_m['_merge'] == 'right_only').sum())} only "
              f"on disk; the label differs on {int((_b['grp_peel'] != _b['grp_peel_disk']).sum())} common rows")
print("table ->", os.path.join(OUT, f"split_peel_{P1D_ON}_{P1B_CLOCK}.csv"))
'''

P1_FIGKNOBS = '''# ── Part 1's figure knobs (the peel's own knobs are in [common]) ──
P1B_CMAP  = "magma"
P1D_Q     = ["kappa_gas", "lfh2", "lfgas", "lssfr", "age", "lmdot"]    # what FIG 2 carries the three
                         # groups onto (the peeled quantity itself is always dropped from that list)
P1D_SCAN  = True         # print what other (P1D_BRIGHT, P1D_NHIT) settings would give
WRITE_PEEL_LABELS = False   # True = write the peel_labels product (+ its .prov.json); False = compare with the file only
'''

V2_MD = """## Part 4 — the division picture (view V2) under the two live divisions

`plotting.view_division` is `dusty_qgs_kappa_selection` Part 6 out of the notebook (`agn_states_dusty_vs_pure` Part 22
merged into it, Part 33 deleted): **Figure 1** per box, (a) the fan of the dust ratio on each galaxy's own quenching
clock, one curve before $t_{\\rm QT}$ and one per side after it, (b) with `axis` the dust against the division's own
continuous axis; **Figures 2-3** per box (`V2_DETAIL`): the gas and its kinematics walked through the critical
points, the $\\Sigma_{\\rm dust}$-$\\Sigma_{\\rm H_2}$ plane walked on the quenching clock, and the rejuvenation test.
One row per galaxy (the de-duplicated branches).

It is drawn twice, once per live division:
- **the peel** (`grp_peel`, Part 1): dusty QGs against dust-poor QGs, the intermediates in neither;
- **the gas kinematics**: rotating = $(\\kappa_{\\rm gas} - 1/3)/s_{\\rm iso}(N_{\\rm gas}) >$ `V2_ROT_SIG` at the anchor
  (`dusty_qgs_kappa_selection`'s `ROT_SIG = 5`, `ROT_MASS` off as the cluster ran it), with that significance as
  Figure 1 (b)'s axis.

The view runs its own branch pass with `V2_QUANTITIES` (V1's quantities + $\\Sigma_{\\rm dust}$, $\\Sigma_{\\rm SFR}$)
and the AGN ignition as an extra epoch; the labels are merged onto it by (box, snap, gal_id).
"""

V2_CODE = '''# ── Part 4 — view V2 under the peel and under the gas kinematics ──
from simbanator.histories import V2_QUANTITIES
from simbanator.plotting import view_division
V2_RUNS = {}
for _b in [b for b in V2_BOXES if b in _BX1]:
    _ev = pd.read_csv(products.require("critical_points", box=_b))
    _F, _R = branch_pass(_b, sample=QM, hist_file=str(products.require("anchor_histories", box=_b)), events=_ev,
                         quantities=V2_QUANTITIES, epochs=("ign",) + tuple(EPOCHS), drop_broken=P1_DROP_BROKEN,
                         he=HE, floor=FLOOR, ssfr_floor=SSFR_FLOOR, zdust=P1_ZDUST, passive_factor=PASSIVE_FACTOR,
                         mass_floor=MASS_FLOOR, tol=P1_TOL, gate=XRAY_FGAS_MAX, jet_logmbh=JET_LOGMBH,
                         jet_fedd=JET_FEDD, w_full=W_FULL, verbose=False)
    _F = _F.merge(B1[_b]["F"][KEY + ["grp_peel"]], on=KEY, how="left")
    _rot = _F["kz_cat"].to_numpy(float) > V2_ROT_SIG
    if V2_ROT_MASS is not None:
        _rot &= _F["log_mstar"].to_numpy(float) > V2_ROT_MASS
    _F["rot"] = np.where(np.isfinite(_F["kz_cat"].to_numpy(float)), _rot, None)     # no kappa -> no side
    V2_RUNS[_b] = (_F, _R)
V2_OUT = {}
V2_OUT["peel"] = view_division(V2_RUNS, "grp_peel", q=V2_Q, clock=V2_CLOCK, order=_G3[:2], colors=P1D_COL,
                               detail=V2_DETAIL, outdir=OUT, stem="split_v2_peel")
V2_OUT["kappa"] = view_division(V2_RUNS, "rot", q=V2_Q, clock=V2_CLOCK, axis="kz_cat", cut=V2_ROT_SIG,
                                names={True: "rotating gas", False: "no resolved rotation"}, detail=V2_DETAIL,
                                outdir=OUT, stem="split_v2_kappa")
'''

V3_MD = """## Part 5 — the division in the resolved m25 products (view V3)

`plotting.view_resolved` is `dusty_qgs_kappa_selection` Part 7 out of the notebook (`agn_states_dusty_vs_pure` Part 23
merged into it): **(A)** the radial anatomy of the two sides with the m25 star-forming controls, **(B)** the K-S plane
in the H$_2$ half-mass aperture through the critical points, intrinsic and as ALMA-C11 would see it (the two-tier
beam rule), with the observed table and one relation, **(C)** printed: the offsets from the relation, and with V1's
`F` / `R` of the box, $\\tau_q$ and the burst before the SFT per side.

The resolved products exist for the m25 RT sample (`powderday_selection`, the quenched rows). A label is a table keyed
on (anchor snap, gal_id):
- **the peel**: `grp_peel` of the anchors in both the RT sample and Part 1's sample (log M* > 10.25, age >= 1.5 Gyr);
  the RT quenched anchors outside it are unlabelled;
- **the gas kinematics**: every RT quenched anchor, rotating at $(\\kappa_{\\rm gas} - 1/3)/s_{\\rm iso} >$ `V2_ROT_SIG`
  (the catalogue's kappa).
"""

V3_CODE = '''# ── Part 5 — view V3 under the peel and under the gas kinematics (the m25 resolved products) ──
from simbanator.plotting import view_resolved
_need = ["powderday_selection", "annulus_ism_truth", "aperture_truth", "annulus_kinematics"]
_miss = [n for n in _need if products.check(n, sim=V3_BOX)["status"] == "missing"]
if _miss or V3_BOX not in V2_RUNS:
    print(f"Part 5 skipped: {V3_BOX} " + (f"lacks {_miss}" if _miss else "has no branch pass above"))
else:
    _S = read_table(products.require("powderday_selection", sim=V3_BOX)).to_pandas()
    _Q = _S[_S["pop"].astype(str).str.strip() == "Q"][["snap", "gal_id"]].astype(int)
    _C = CAT[CAT["box"].astype(str).str.strip() == V3_BOX][["snap", "gal_id", "kappa_gas", "ngas"]]
    V3_LAB = _Q.merge(_C, on=["snap", "gal_id"], how="left")
    V3_LAB["kz_cat"] = kappa_z(V3_LAB["kappa_gas"], V3_LAB["ngas"])
    V3_LAB["rot"] = np.where(np.isfinite(V3_LAB["kz_cat"]), V3_LAB["kz_cat"] > V2_ROT_SIG, None)
    _pl = B1[V3_BOX]["F"][["snap", "gal_id", "grp_peel"]]
    V3_LAB = V3_LAB.merge(_pl, on=["snap", "gal_id"], how="left")
    V3_LAB["grp_peel"] = V3_LAB["grp_peel"].where(V3_LAB["grp_peel"].isin(_G3[:2]), None)
    print(f"V3 labels: {len(V3_LAB)} RT quenched anchors of {V3_BOX};  peel: "
          + ", ".join(f"{g} {int((V3_LAB['grp_peel'] == g).sum())}" for g in _G3[:2])
          + f";  rotating {int((V3_LAB['rot'] == True).sum())} / not {int((V3_LAB['rot'] == False).sum())}")
    _F3, _R3 = V2_RUNS[V3_BOX]
    V3_OUT = {}
    V3_OUT["peel"] = view_resolved(V3_LAB, "grp_peel", box=V3_BOX, F=_F3, R=_R3, order=_G3[:2], colors=P1D_COL,
                                   outdir=OUT, stem="split_v3_peel")
    V3_OUT["kappa"] = view_resolved(V3_LAB, "rot", box=V3_BOX, F=_F3, R=_R3,
                                    names={True: "rotating gas", False: "no resolved rotation"},
                                    outdir=OUT, stem="split_v3_kappa")
'''

V_KNOBS = '''# ── Parts 4-5's knobs ──
V2_BOXES  = ["cis100", "cis50", "cis25"]   # Figure 1: one column per box (dusty_qgs Part 6's P6_BOXES)
V2_DETAIL = ["cis25"]    # the boxes Figures 2-3 are drawn for (P6_BOX; None = every box)
V2_Q      = "ldh2"       # the dust ratio of the fan and of the axis panel: log M_dust / 1.36 M_H2
V2_CLOCK  = "qt"         # the fan's clock
V2_ROT_SIG = 5.0         # THE KINEMATIC CUT: rotating = (kappa_gas - 1/3)/s_iso(N_gas) above this (dusty_qgs ROT_SIG)
V2_ROT_MASS = None       # log M* strictly above this, ANDed with the kinematic cut (dusty_qgs ROT_MASS; None = off)
V3_BOX    = "cis25"      # the box with the resolved products
'''




SPLIT_P2_MD = """## Part 2 — the division: the peel adopted

starburst_vs_aging Part 2 adopted Part 1b's selection by default (`P2_ADOPT = "peel"`) and otherwise browsed scalar
axes (KDEs, dips, cuts per box). The browser is not ported (user 2026-12-01: its plot adds nothing; its default axes
were size-based). This cell does only what the default did: the peel's upper group -> `burst`, the lower -> `aging`,
the intermediates in neither, with the peel's names and colours, for Part 3.
"""

SPLIT_P2_CODE = '''# ── Part 2 — THE DIVISION: the peel adopted (the upper group -> "burst", the lower -> "aging", the intermediates in neither) ──
_GMAP = {P1D_NAMES[0]: "burst", P1D_NAMES[1]: "aging"}
for _b in _BX1:
    B1[_b]["F"]["grp"] = [_GMAP.get(g, "") for g in B1[_b]["F"]["grp_peel"]]
FR = pd.concat([B1[b]["F"] for b in _BX1], ignore_index=True)
GLAB.update(GLAB0); GSH.update(GSH0)
GLAB["burst"], GLAB["aging"] = str(P1D_NAMES[0]), str(P1D_NAMES[1])
GSH["burst"], GSH["aging"] = str(P1D_NAMES[0]), str(P1D_NAMES[1])
GCOL["burst"], GCOL["aging"] = P1D_COL[P1D_NAMES[0]], P1D_COL[P1D_NAMES[1]]      # the peel's own colours
print("THE DIVISION (the peel): " + "; ".join(
    f"{b} {int((B1[b]['F']['grp'] == 'burst').sum())} {GSH['burst']} / {int((B1[b]['F']['grp'] == 'aging').sum())} "
    f"{GSH['aging']} / {int((B1[b]['F']['grp'] == '').sum())} neither" for b in _BX1) + "  (branch rows)")
'''


def the_split():
    spec = [
        ("md", SPLIT_INTRO),
        setup("the_split"),
        ("cells", "sba", 4, 4),
        ("knobs_code", P1_FIGKNOBS, "the_split"),
        ("code", P1_CODE),
        ("knobs", "sba", 6, 7, "the_split"),            # Part 1c
        ("md", SPLIT_P2_MD), ("code", SPLIT_P2_CODE),   # Part 2 = the peel adopted, no browser
        ("knobs", "sba", 10, 11, "the_split"),          # Part 3
        ("md", V2_MD),
        ("knobs_code", V_KNOBS, "the_split"),
        ("code", V2_CODE),
        ("md", V3_MD),
        ("code", V3_CODE),
    ]
    return spec


# ── origin ────────────────────────────────────────────────────────────────────────────────────────────────────
# Where and when the split is made. Two samples, as in the sources: dusty_qgs_kappa_selection's (Parts 1-5 here: _kap.py,
# params [origin]) and then agn_states_dusty_vs_pure's (Parts 6-7: _agn.py, params [origin_agn]). Neither reads [common]
# (that is starburst_vs_aging's sample + the peel): their DUSTY_CUT / AGE_MIN / P9_FLOOR / NMIN differ and are carried
# over as the cluster copies have them.
STANDALONE = {"origin", "origin_agn"}          # sections loaded with common=False


def _lines_cut(s, start, end, new=(), start_off=0):
    """Replace the lines from the one starting with ``start`` (+ start_off) up to, not including, the one starting with
    ``end`` by ``new``. Each marker must start exactly one line."""
    L = s.split("\n")
    i = [k for k, l in enumerate(L) if l.startswith(start)]
    j = [k for k, l in enumerate(L) if l.startswith(end)]
    assert len(i) == 1 and len(j) == 1, f"cut markers {start[:50]!r} ({len(i)}) / {end[:50]!r} ({len(j)})"
    i, j = i[0] + start_off, j[0]
    assert i < j, (start, end)
    return "\n".join(L[:i] + list(new) + L[j:])


# Part 15 = "fix": keep the state at the jet activation, DROP the double exponential (kappa Part 18 re-timed it; that part
# is not ported either, user 2026-12-01: it was not identified — 2 fits in 5 on a bound, 3/4 with f_slow < 1 %). Cut: its knobs, _lslope15 /
# _decay15 / _dcurve15, the per-galaxy fit and the decay-clock tracks in _pass15, its contrast rows, block (E) and FIG 3/4.
_c = src("kap", 39)
_c = _lines_cut(_c, "#   (4) THE DECAY, FITTED:", "#   (5) THE AFTER", [
    "#   (4) THE DECAY: not here any more. The double exponential this part fitted from the truncation to the anchor was",
    "#       not identified, and the decay timing (dusty_qgs_kappa_selection Part 18) is not ported (2026-12-01)."])
_c = _lines_cut(_c, "# ── THE DECAY: a double exponential per galaxy", "P15_PKW    = 3.0")
_c = _lines_cut(_c, "TDG    = np.arange(0.0, P15_DMAX", "D15, T15 = pd.DataFrame(), {}", [
    "_TK15  = list(P15_VKEYS)                      # the tracks carried, on the clock of P15_EPOCH",
    "_GRID15 = {q: TG for q in _TK15}", ""])
_c = _lines_cut(_c, "        from scipy.optimize import least_squares as _lsq15", "    def _at15(", [""], start_off=-1)
_c = _lines_cut(_c, "    def _lslope15(", "    KMS15 = ")
_c = _lines_cut(_c, "                    # ── THE DECAY from the truncation to the anchor",
                '                    for c in ("z", "age", "log_mstar", "log_mbh"')
_c = _lines_cut(_c, "    # ══ (E) THE DECAY, FITTED", "    # ══ (F) THE AFTER")
for _old, _new in [
        ('               ("lfd_s_early", "THE DECAY: the dust slope, the first Gyr"), ("lfd_s_late", "... and the last one"),\n'
         '               ("lfd_tau2", "the late e-folding of the dust [Gyr]"),\n', ""),
        # the outflow cache stays where the measurement was made (one anchor particle file per branch: slow to redo)
        ('P15_OCACHE = os.path.join(OUT, "kappa_jetstate_outflow_{box}.csv")',
         'P15_OCACHE = os.path.join(str(output_dir("box_resolution", "kappa_selection")), "kappa_jetstate_outflow_{box}.csv")'),
        ("plus Part 3's kinematic sidecar for the\n# radii and kappa", "plus the kinematics on the same chains for the\n# radii and kappa")]:
    assert _c.count(_old) == 1, _old[:60]
    _c = _c.replace(_old, _new)
for _gone in ("_decay15", "_dcurve15", "_lsq15", "_lslope15", "TDG", "P15_DQ", "P15_DWIN", "_WFIT15", "_DQ15", "dec_"):
    assert _gone not in _c, f"Part 15 still mentions {_gone}"
NB["kap"][39]["source"] = _c.splitlines(keepends=True)
NB["kap"][39]["outputs"], NB["kap"][39]["execution_count"] = [], None     # its outputs held the decay; the cell changed

_m = src("kap", 38)
_m = _lines_cut(_m, "### The decay, fitted galaxy by galaxy", "### The figures", [
    "### The decay", "",
    "The double exponential this part used to fit from the truncation to the anchor is gone (restructure 2026-12-01):",
    "it was not identified — two fits in five sat on one of the optimiser's bounds and three quarters gave",
    r"$f_{\rm slow} < 1\%$. The decay timing that replaced it (`dusty_qgs_kappa_selection` Part 18) is not ported either",
    "(user 2026-12-01; git keeps it). FIG 3 and FIG 4 went with it.", ""])
_m = _lines_cut(_m, "* **FIG 3 `kappa_jetstate_decay`**", "* **FIG 5 `kappa_jetstate_after`**")
for _old, _new in [("`kappa_jetstate_{clocks,dustage,decay,slopes,after,auc,cgm}{.png,.pdf}`",
                    "`kappa_jetstate_{clocks,dustage,after,auc,cgm}{.png,.pdf}`"),
                   ("plus Part 3's kinematic sidecar for", "plus the kinematics on the same chains for")]:
    assert _m.count(_old) == 1, _old[:60]
    _m = _m.replace(_old, _new)
NB["kap"][38]["source"] = _m.splitlines(keepends=True)

# the histories the moved cells name in their text: anchor_histories now (G4)
for _nb, _i in (("kap", 36), ("kap", 37), ("kap", 38), ("kap", 39)):
    _s = src(_nb, _i)
    assert "ism_prediction_histories_<box>.hdf5" in _s, (_nb, _i)
    NB[_nb][_i]["source"] = _s.replace("ism_prediction_histories_<box>.hdf5",
                                       "anchor_histories_<box>.hdf5").splitlines(keepends=True)
_s = src("kap", 10)
assert _s.count("`agn_states_kin_histories_<box>.hdf5` on its next run, one catalogue read per snapshot)") == 1
NB["kap"][10]["source"] = _s.replace(
    "`agn_states_kin_histories_<box>.hdf5` on its next run, one catalogue read per snapshot)",
    "the kinematics into `anchor_histories_<box>.hdf5` itself since the restructure)").splitlines(keepends=True)

# agn Part 35: its dose axis f_x_post came from Part 28's frames (Part 22's engine), both deleted -> Part 2a's own
_c = src("agn", 65)
for _old, _new in [
        ('    _dose35 = P35_DOSE or ("f_x_post" if ("FR28" in globals() and any(b in FR28 for b in P35_BOXES)) else "f_x")',
         '    _dose35 = P35_DOSE or ("f_x_post" if "f_x_post" in DOSE_ALL.columns else "f_x")   # Part 2a\'s f_x_post (_agn.py)'),
        ('    _dcols = ["box", "snap", "gal_id", "zgas", "e_x", "f_x", "n_x", "t_quiet", "t_anchor"]',
         '    _dcols = ["box", "snap", "gal_id", "zgas", "e_x", "f_x", "f_x_post", "n_x", "t_quiet", "t_anchor"]'),
        ('        if _dose35 == "f_x_post":\n'
         '            if "FR28" in globals() and _b in FR28 and "f_x_post" in FR28[_b].columns:\n'
         '                _Q = _Q.merge(FR28[_b][["snap", "gal_id", "f_x_post"]].drop_duplicates(["snap", "gal_id"]), on=["snap", "gal_id"], how="left")\n'
         '            else:\n'
         '                _Q["f_x_post"] = np.nan\n', ""),
        ("(None = f_x_post from Part 28's frames if they exist, else Part 2a's whole-branch f_x)",
         "(None = f_x_post, the X-ray duty since t_SFT that Part 2a now carries, else its whole-branch f_x)")]:
    assert _c.count(_old) == 1, _old[:70]
    _c = _c.replace(_old, _new)
NB["agn"][65]["source"] = _c.splitlines(keepends=True)

# the knobs of the two setups (the modules read them back from params.toml)
_SETUP_EXCLUDE = {"KEY", "P3_LAB", "P3_KIN_COLS", "P3_KIN_BUILD", "P3_BOXES", "P3_QTY", "P3_SPAG"}
_, _KK0, _ = extract_knobs(src("kap", 1), "origin")
_, _KK3, _ = extract_knobs(src("kap", 7).split("\n_P3B = ")[0], "origin")
_, _KA0, _ = extract_knobs(src("agn", 1), "origin_agn")
_, _KA2, _ = extract_knobs(src("agn", 5).split("\n# ── the three routes")[0] + "\n" +
                           "\n".join(l for l in src("agn", 5).split("\n") if l.startswith(("PF_EX", "PF_TQ"))), "origin_agn")
_EXTRA_STANDALONE = [
    ("TG_LO", -3.0, ["THE CLOCK: TG = np.arange(TG_LO, TG_HI + 1e-3, TG_STEP), t - t_event [Gyr] (the source's",
                     "np.arange(-3.0, 4.001, 0.25))"]),
    ("TG_HI", 4.0, []),
    ("TG_STEP", 0.25, []),
    ("DROP_BROKEN", True, ["t_SFT / t_QT come from the G3 critical_points product (D1): drop the chains it flags broken",
                           "(= starburst_vs_aging's P1_DROP_BROKEN)"]),
]
ORIGIN_SETUP = [x for x in _KK0 + _KK3 if x[0] not in _SETUP_EXCLUDE] + [(k, v, list(c)) for k, v, c in _EXTRA_STANDALONE]
ORIGIN_AGN_SETUP = [x for x in _KA0 + _KA2 if x[0] not in _SETUP_EXCLUDE] + [(k, v, list(c)) for k, v, c in _EXTRA_STANDALONE]
for _sec in (ORIGIN_SETUP, ORIGIN_AGN_SETUP):
    for k, _, c in _sec:
        if k == "XRAY_FGAS_MAX":
            c[:] = ["SIMBA's X-ray condition, M_gas/M_* below this (Dave+19); was the env variable XRAY_FGAS_MAX"]
        if k == "NBOOT":
            c[:] = ["the bootstrap band (was the env variable AGN_NBOOT); drop it for a smoke test"]
        if k == "P7_FEDD_ACT":
            c.insert(0, "(was the env variable P7_FEDD_ACT)")

ORIGIN_INTRO = """# Q4 — the origin: where and when the split is made

`the_split` makes the division (the peel; the gas kinematics). This notebook asks **where it comes from**: what the
two kinematic classes looked like at the truncation and at the jet activation, in what order the events happen, and
which term of the dust budget the split actually lives in.

| here | was | the question |
|---|---|---|
| Part 1 | `dusty_qgs_kappa_selection` Part 4 | the channel, the truncation, and where the two classes part company |
| Part 1b | `dusty_qgs_kappa_selection` Part 4b | where they come from: the gas rotation, the ISM and the stellar surface densities on the clock |
| Part 2 | `dusty_qgs_kappa_selection` Part 9 | the m25 branch on the clock: the X-ray mode, and what the dust is divided by |
| Part 3 | `dusty_qgs_kappa_selection` Part 11 | were the anchor-rotators already denser in H$_2$ at the truncation? (m25 resolved products) |
| Part 4 | `dusty_qgs_kappa_selection` Part 12d | the accretion history behind the split: is the black hole the upstream cause? |
| Part 5 | `dusty_qgs_kappa_selection` Part 13 | the ejection and the heating: the CGM on the clock of the X-ray onset |
| Part 6 | `dusty_qgs_kappa_selection` Part 14 | the jet leg as the upstream cause |
| Part 7 | `dusty_qgs_kappa_selection` Part 15 | the state at the jet activation (**fixed**: the double exponential is gone) |
| Part 8 | `dusty_qgs_kappa_selection` Part 16 | the order of events (t_jet -> t_SFT -> t_x1) and the CGM cycle the truncation starts |
| Part 9 | `agn_states_dusty_vs_pure` Part 8 | exposure is *necessary* for dust destruction: the data read as an implication |
| Part 10 | `agn_states_dusty_vs_pure` Part 16 | the DGR under the quenching speed, and the quenching-time distribution (the routes stripped) |
| Part 11 | `agn_states_dusty_vs_pure` Part 21 | the chain: AGN history -> gas structure -> dust |
| Part 12 | `agn_states_dusty_vs_pure` Part 35 | why $\\kappa_{\\rm gas}$ and $M_\\star$: the split is in the grains (the depletion), not in the gas or the metals |

**Two samples, as in the sources.** Parts 1-8 run on `dusty_qgs_kappa_selection`'s sample and its kinematic classes
(`_kap.py`: its Parts 0, 2 and 3; knobs `params.toml [origin]`); Parts 9-12 switch to `agn_states_dusty_vs_pure`'s
sample (`_agn.py`: its Parts 0 and 2a; knobs `[origin_agn]`; AGE_MIN 3 Gyr, DUSTY_CUT -4). Neither reads `[common]`.
The text of every part keeps its source notebook's part numbers.

**What changed** (restructure step 7, 2026-12-01):
- the main branches are the shared `anchor_histories` (G4, star-ID chains where particle files exist) and the
  kinematics come from the same chains: the `agn_states_kin_histories` sidecar and its catalogue walk are gone;
- t_SFT / t_QT / tau_q are the G3 `critical_points` (D1), not the old `ism_prediction` event table (broken chains dropped);
- Part 7 (kappa Part 15): the double-exponential decay fit, its table and FIG 3 / FIG 4 are removed; its outputs are
  cleared (the cell changed). Its outflow cache is still read from `box_resolution/kappa_selection/`;
- Part 12 (agn Part 35): the dose axis `f_x_post` came from Part 28 (on Part 22's engine), both deleted with the
  dose x extent division; Part 2a now carries `f_x_post` (the X-ray duty since t_SFT, kappa Part 3's definition);
- kappa Parts 9, 12d, 13 and agn Parts 8, 21 were assigned to Q3 by the process map and moved here (user 2026-12-01: they
  run on these two samples); kappa Part 9 and 13 now feed the optional blocks of Parts 3, 7 and 8 (`BR9`, `D13`); kappa
  Part 10 (`Z10`) is not ported (user 2026-12-01), so that block prints that it is skipped;
- agn Part 21: its column list matches the current ks epochs table;
- Part 10 (agn Part 16): the three routes (a rejected division) are stripped: the DGR under the quenching speed only, its
  outputs cleared (user 2026-12-01);
- no environment variables; everything is written to `output/box_resolution/q4_dgr_split/`.

The outputs under the copied cells are the source notebooks' last saved run on the old inputs, kept as a record
(Parts 10 and 12 had none saved; Part 7's were cleared because its code changed).
"""

ORIGIN_SETUP_CODE = """# ── setup: dusty_qgs_kappa_selection's sample, its kinematic classes and its branch pass (_kap.py; params [origin]) ──
from simbanator.io import params
globals().update(params.load("q4_dgr_split", "origin", common=False))
from _kap import *
H = branch_state()           # Part 3 of the source: H[box] = dict(F = one row per branch, T[q]["sft" | "x1"] = the tracks)
"""

ORIGIN_ST12_CODE = """# ── kappa Part 12's critical points of the Part 9 chains (ST12) and its legend helper: Part 12d reads them. Part 12
#    itself (the radial profiles, the central hole) is Q6's; only these lines are copied ──
P12_AGNFRAC = 0.5          # "the AGN ignites" = the BHAR first reaches this fraction of its own pre-SFT peak


def _leg12b(ax, **kw):
    if ax.get_legend_handles_labels()[0]:
        ax.legend(**{"frameon": False, "fontsize": 8, **kw})


ST12 = {}
if "KEEP9" in globals():
    for _k12 in KEEP9:
        _d12, _ts12 = CH9[_k12], _tsft9.get(_k12, np.nan)
        _t12, _st12, _md12 = _d12["t"], _d12["st"], _d12["mdot"]
        _pre = np.isfinite(_md12) & (_md12 > 0) & (_t12 <= (_ts12 if np.isfinite(_ts12) else np.inf))
        _pk = float(np.nanmax(_md12[_pre])) if _pre.any() else np.nan
        _ign = _t12[np.isfinite(_md12) & (_md12 >= P12_AGNFRAC * _pk)] if np.isfinite(_pk) else np.array([])
        _jet = _t12[np.nan_to_num(_st12, nan=-1) >= 2]
        _xr = _t12[np.nan_to_num(_st12, nan=-1) >= 3]
        ST12[_k12] = {"agn_ign": float(_ign[0]) if len(_ign) else np.nan,
                      "jet_on": float(_jet[0]) if len(_jet) else np.nan,
                      "xray_on": float(_xr[0]) if len(_xr) else np.nan,
                      "sft": _ts12, "anchor": T9.get(int(_k12[0]), np.nan)}
    print(f"ST12: the critical points of {len(ST12)} Part 9 chains")
else:
    print("ST12: Part 9 did not run (KEEP9 missing) - Part 12d will skip itself")
"""

ORIGIN_SWITCH_MD = """## From here: agn_states_dusty_vs_pure's sample

Parts 9-12 are `agn_states_dusty_vs_pure`'s, on its own sample (its Part 0: AGE_MIN 3 Gyr, DUSTY_CUT -4, the
floor at -8.5) and its Part 2a integrals (`_agn.py`, knobs `[origin_agn]`). The next cell
**replaces** `QM`, `CAT`, `CLS`, `POPS`, `DUSTY_CUT`, `NMIN`, `med_band`, ... in the kernel: run Parts 1-8 again from
the setup cell above if you go back to them.
"""

ORIGIN_SWITCH_CODE = """# ── switch: agn_states_dusty_vs_pure Parts 0 + 2a (_agn.py; params [origin_agn]) ──
globals().update(params.load("q4_dgr_split", "origin_agn", common=False))
from _agn import *
DOSE_ALL, DOSE = dose_frame()
"""

ORIGIN_HEAD = {   # (source nb, md cell) -> (old heading prefix, new heading prefix, source label)
    ("kap", 8): ("## Part 4 —", "## Part 1 —", "`dusty_qgs_kappa_selection` Part 4"),
    ("kap", 10): ("## Part 4b —", "## Part 1b —", "`dusty_qgs_kappa_selection` Part 4b"),
    ("kap", 20): ("## Part 9 —", "## Part 2 —", "`dusty_qgs_kappa_selection` Part 9"),
    ("kap", 24): ("## Part 11 —", "## Part 3 —", "`dusty_qgs_kappa_selection` Part 11"),
    ("kap", 32): ("## Part 12d —", "## Part 4 —", "`dusty_qgs_kappa_selection` Part 12d"),
    ("kap", 34): ("## Part 13 —", "## Part 5 —", "`dusty_qgs_kappa_selection` Part 13"),
    ("kap", 36): ("## Part 14 —", "## Part 6 —", "`dusty_qgs_kappa_selection` Part 14"),
    ("kap", 38): ("## Part 15 —", "## Part 7 —", "`dusty_qgs_kappa_selection` Part 15"),
    ("kap", 40): ("## Part 16 —", "## Part 8 —", "`dusty_qgs_kappa_selection` Part 16"),
    ("agn", 12): ("## Part 8 —", "## Part 9 —", "`agn_states_dusty_vs_pure` Part 8"),
    ("agn", 26): ("## Part 16 —", "## Part 10 —", "`agn_states_dusty_vs_pure` Part 16"),
    ("agn", 36): ("## Part 21 —", "## Part 11 —", "`agn_states_dusty_vs_pure` Part 21"),
    ("agn", 64): ("## Part 35 —", "## Part 12 —", "`agn_states_dusty_vs_pure` Part 35"),
}
for (_nb, _i), (_old, _new, _lab) in ORIGIN_HEAD.items():
    _s = src(_nb, _i)
    _first, _rest = _s.split("\n", 1)
    assert _first.startswith(_old), (_nb, _i, _first[:40])
    NB[_nb][_i]["source"] = (_new + _first[len(_old):] + "\n\n*Was " + _lab + "; the part numbers in the text are "
                             "that notebook's.*\n" + _rest).splitlines(keepends=True)


def origin():
    return [
        ("md", ORIGIN_INTRO),
        ("code", ORIGIN_SETUP_CODE),
        ("knobs", "kap", 8, 11, "origin"),          # Parts 4, 4b
        ("knobs", "kap", 20, 21, "origin"),         # Part 9 (from Q3, 2026-12-01)
        ("knobs", "kap", 24, 25, "origin"),         # Part 11
        ("knobs_code", ORIGIN_ST12_CODE, "origin"),  # kappa Part 12's critical points (ST12) for Part 12d
        ("knobs", "kap", 32, 35, "origin"),         # Parts 12d, 13 (from Q3, 2026-12-01)
        ("knobs", "kap", 36, 42, "origin"),         # Parts 14, 15 (fixed), 16
        ("md", ORIGIN_SWITCH_MD),
        ("code", ORIGIN_SWITCH_CODE),
        ("knobs", "agn", 12, 13, "origin_agn"),     # Part 8 (from Q3, 2026-12-01)
        ("knobs", "agn", 26, 27, "origin_agn"),     # Part 16
        ("knobs", "agn", 36, 37, "origin_agn"),     # Part 21 (from Q3, 2026-12-01)
        ("knobs", "agn", 64, 65, "origin_agn"),     # Part 35
    ]


# ── paper_figures ─────────────────────────────────────────────────────────────────────────────────────────────
# starburst_vs_aging Parts 10, 10b, 10c, 11, 12, 12b (paper figures 1, 1b, 1c, 2, 3, 3b), copied with their knobs.
# They need Part 1 (the branch pass: _ba.branch_state), Part 1b's map and regions (PEEL, _YE, _YC, _CALB: the peel is
# RE-RUN here with the [common] knobs and checked against the peel_labels product) and Part 2 under P2_ADOPT = "peel"
# (grp = burst / aging / "" from grp_peel, the group names and the paper colours PFC) — that much of Part 2, not its
# axis browser.
PF_INTRO = """# Q4 — the paper figures: the split, and the gas at the onset

Figures 1-3 of the paper on the Q4 division. They draw `the_split`'s division and nothing else:

- **Part 10 — figure 1**: where the two dust modes are on the jet-clock map, and when they appear;
- **Part 10b — figure 1b**: the selection alone, one map per resolution; **Part 10c — figure 1c**: the peel stage by
  stage in the 100 Mpc box;
- **Part 11 — figure 2**: the two groups through the truncation, with the statistics behind them;
- **Part 12 — figure 3**: the gas at the onset (the jet activation); **Part 12b — figure 3b**: the same in the 25 Mpc box.

Split from `starburst_vs_aging.ipynb` (Parts 10-12b) on 2026-12-01; the part numbers are that notebook's. What changed:
- Part 0-1 are `_ba.py` (view V1 on `anchor_histories` + `critical_points`), as in `the_split`;
- **the peel is re-run here** with the same `[common]` knobs and checked against the `peel_labels` product: if the
  product exists and a label differs the notebook stops (`PF_PEEL_CHECK`), so a figure can never show a division the
  other projects do not read;
- the division is Part 2 under `P2_ADOPT = "peel"` and nothing more: dusty QGs -> `grp = "burst"`, dust-poor QGs ->
  `"aging"`, the intermediates in neither; the group names are the peel's, the colours the peel's red and blue;
- `PF1_SILV` (was the env variable BA_PSILV) is a knob; everything is written to `output/box_resolution/q4_dgr_split/`.

The outputs under the copied cells are the source notebook's last saved run on the old inputs, where it had one.
"""

PF_KNOBS = '''# ── the peel's figure knob and the check against the product ──
P1B_CMAP  = "magma"      # the colour map of the jet-clock dust maps (the same knob as the_split's)
PF_PEEL_CHECK = True     # True = stop if the re-run peel differs from the peel_labels product on any common row;
                         # False = only print the difference (a missing product is never an error)
'''

PF_PEEL_CODE = '''# ── THE PEEL, re-run (Part 1b's map and regions) and checked against the peel_labels product; THE DIVISION (Part 2) ──
PEELRES = run_peel(B1, _BX1)
PEEL, _YE, _YC = PEELRES["boxes"], PEELRES["ye"], PEELRES["yc"]
_CALB = PEELRES["calibrated_on"]
FR = pd.concat([B1[b]["F"] for b in _BX1], ignore_index=True)
_st = products.check("peel_labels")
if _st["status"] == "missing":
    print(f"peel_labels not written yet ({_st[\'path\']}): nothing to check against — the_split writes it")
else:
    _old = pd.read_csv(_st["path"]).fillna({"grp_peel": ""})
    _m = peel_table(B1, _BX1).merge(_old, on=KEY, how="inner", suffixes=("", "_disk"))
    _nd = int((_m["grp_peel"] != _m["grp_peel_disk"]).sum())
    print(f"the peel vs peel_labels ({_st[\'status\']}): {len(_m)} common branch rows, {_nd} labels differ")
    if _nd and PF_PEEL_CHECK:
        raise RuntimeError(f"{_nd} peel labels differ from {_st[\'path\']}: the knobs or the products changed since "
                           "the_split wrote it — re-run the_split (WRITE_PEEL_LABELS = true) or set PF_PEEL_CHECK = false")

# Part 2 under P2_ADOPT = "peel": the upper group -> "burst", the lower -> "aging", the intermediates in neither
_GMAP = {P1D_NAMES[0]: "burst", P1D_NAMES[1]: "aging"}
for _b in _BX1:
    B1[_b]["F"]["grp"] = [_GMAP.get(g, "") for g in B1[_b]["F"]["grp_peel"]]
FR["grp"] = [_GMAP.get(g, "") for g in FR["grp_peel"]]
GLAB.update(GLAB0); GSH.update(GSH0)
GLAB["burst"], GLAB["aging"] = str(P1D_NAMES[0]), str(P1D_NAMES[1])
GSH["burst"], GSH["aging"] = str(P1D_NAMES[0]), str(P1D_NAMES[1])
PFC = {"burst": P1D_COL[P1D_NAMES[0]], "aging": P1D_COL[P1D_NAMES[1]]}      # the paper colours: the peel's own
print("THE DIVISION (the peel): " + "; ".join(
    f"{b} {int((B1[b][\'F\'][\'grp\'] == \'burst\').sum())} {GSH[\'burst\']} / {int((B1[b][\'F\'][\'grp\'] == \'aging\').sum())} "
    f"{GSH[\'aging\']} / {int((B1[b][\'F\'][\'grp\'] == \'\').sum())} neither" for b in _BX1) + "  (branch rows)")
'''


def paper_figures():
    return [
        ("md", PF_INTRO),
        setup("paper_figures"),
        ("knobs_code", PF_KNOBS, "paper_figures"),
        ("code", PF_PEEL_CODE),
        ("knobs", "sba", 32, 43, "paper_figures"),
    ]


# ── assembly (knob-carrying new cells are extracted the same way as copied ones) ─────────────────────────────────
def assemble(spec):
    knobs, kept, real = {}, {}, []
    for piece in spec:
        if piece[0] == "knobs_code":
            s, kn, kp = extract_knobs(piece[1], piece[2])
            knobs.setdefault(piece[2], []).extend(kn)
            kept.setdefault(piece[2], []).extend(kp)
            real.append(("code", s))
        else:
            real.append(piece)
    nb, kn2, kp2 = build(real, NBS)
    for k, v in kn2.items():
        knobs.setdefault(k, []).extend(v)
    for k, v in kp2.items():
        kept.setdefault(k, []).extend(v)
    return nb, knobs, kept


def _md_edit(nb, i, pairs):
    c = nb["cells"][i]
    s = "".join(c["source"])
    for old, new in pairs:
        assert s.count(old) == 1, f"md edit [{i}]: {s.count(old)} matches for {old!r}"
        s = s.replace(old, new)
    c["source"] = s.splitlines(keepends=True)


def main():
    sections = {"common": COMMON, "origin": list(ORIGIN_SETUP), "origin_agn": list(ORIGIN_AGN_SETUP)}
    setup_names = {"origin": {k for k, _, _ in ORIGIN_SETUP}, "origin_agn": {k for k, _, _ in ORIGIN_AGN_SETUP}}
    texts = {"common": [open(OUT / "_ba.py").read()], "origin": [open(OUT / "_kap.py").read()],
             "origin_agn": [open(OUT / "_agn.py").read()]}
    for name, fn, md_edits in (("the_split", the_split, {2: P1_MD_EDITS}), ("origin", origin, {}),
                                ("paper_figures", paper_figures, {})):
        nb, knobs, kept = assemble(fn())
        for i, pairs in md_edits.items():
            _md_edit(nb, i, pairs)
        for sec, kn in knobs.items():
            sections.setdefault(sec, []).extend(kn)
        save(nb, OUT / f"{name}.ipynb")
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        if name == "origin":                       # the two halves read their own setup's knobs
            cut = next(i for i, c in enumerate(code) if c.startswith("# ── switch: agn_states"))
            texts["origin"] += code[:cut]
            texts["origin_agn"] += code[cut:]
        else:
            texts["common"] += code
        print(f"{name}: {len(nb['cells'])} cells; knobs " + ", ".join(f"[{s}] {len(k)}" for s, k in knobs.items())
              + (f"; kept in code: {sorted(set(sum(kept.values(), [])))}" if any(kept.values()) else ""))
    # a setup section keeps only the knobs something reads (Part 0 had knobs of the parts that went elsewhere)
    for sec in ("common", "origin", "origin_agn"):
        _all = "\n".join(texts[sec])
        cand = [k for k, _, _ in sections[sec] if sec == "common" or k in setup_names[sec]]
        unused = [k for k in cand if not re.search(r"(?<![\w.])" + k + r"\b", _all.replace(f"{k} =", ""))]
        sections[sec] = [x for x in sections[sec] if x[0] not in unused]
        print(f"[{sec}] dropped (read by nothing):", unused)
    for sec, kn in sections.items():                  # a knob defined twice in one section would be ambiguous
        names = [k for k, _, _ in kn]
        dup = {k for k in names if names.count(k) > 1}
        assert not dup, f"[{sec}] knobs defined twice: {dup}"
    common = {k for k, _, _ in sections["common"]}
    for sec, kn in sections.items():
        if sec != "common" and sec not in STANDALONE:
            clash = common & {k for k, _, _ in kn}
            assert not clash, f"[{sec}] redefines [common] knobs {clash}"
    write_params(OUT / "params.toml", sections, header=(
        "# Knobs of the Q4 notebooks (G8): [common] is read by every notebook (projects/q4_dgr_split/_ba.py: Part 0,\n"
        "# Part 1 and THE PEEL of starburst_vs_aging), each notebook reads its own section on top\n"
        "# (simbanator.io.params.load). Values carried over from the cluster copies on 2026-12-01; tune them here,\n"
        "# never in the cells. TOML has no null: \"None\" = None."))
    print("params ->", OUT / "params.toml", {s: len(k) for s, k in sections.items()})


if __name__ == "__main__":
    main()
