"""R1 — RT campaign staging: preflight, plan (reconcile + census), stage, verify, submit commands.

One function per step of the powderday campaigns that used to be copied between
``analogues_specphot_almac11_rt`` (canonical), ``analogues_specphot_cis100_rt_agn``,
``powderday_flux_quenched_m25_rt`` and ``multiscale_figure`` section 4:

    arms = {'dust_on': arm('dust_on'), 'dust_off': arm('dust_off'),
            'nenkova_i90': arm('nenkova_i90', who='agn', reuse=[('old_tag', OLD_ROOT)])}
    C = Campaign(sim, arms, keys, sed_out=SED_OUT, hydro_dir_base=CUTS, prefix='m100n1024',
                 subsets={'agn': agn_keys})
    pf = C.preflight()                  # raises on any FAIL; read-only, never imports powderday
    C.verify_cutouts(need_bh='agn')     # PartType5 vs caesar nbh (after the extraction)
    P = C.plan(); P.report(); P.write(reuse_map)          # who runs, who is reused / done / pending
    C.stage(P, pf)                      # MakeSED.selection_gals + create_master per arm (jobs NOT submitted)
    C.verify(P); print('\\n'.join(C.submit_commands(P)))
    C.plan().write(source_map)          # after the RT: the census = the same plan, re-taken

An ARM is a dict: ``tag`` (the run tree under ``sed_out``, default = the arm name), ``paramf`` (a
master in ``simbanator/rt/masters``), ``expect`` (knobs the master must carry: BH_SED, BH_model,
dust_grid_type, n_theta, incl; None = not checked), ``who`` ('all' or a key of ``subsets``),
``stage`` (False = an existing tree: census only, never restaged), ``reuse`` (other trees whose
COMPLETE SED stands in for this arm: ``(tag, root)`` pairs or ``f(key) -> (tag, root) | None``),
``root`` (the arm's own tree root, default ``sed_out``) and ``cost`` (in dust_on-equivalent runs).

Plan status per (arm, galaxy): ``done`` (own tree complete) > ``reused`` (a reuse source
complete) > ``to_run`` (stage=True) or ``pending`` (stage=False: resubmit the existing tree's
``submit_all_snaps.sh``). Completeness is always ``outputs.sed_is_complete`` (the Peeled SEDs),
never the file's existence.

Deviations from the notebooks (all deliberate):
- the plan checks the arm's own tree first, so re-planning after a partial RT never restages a
  finished galaxy (almac11 Part 3 put every non-reused galaxy in RUN);
- reuse is decided by ``sed_is_complete`` everywhere (cis100_rt_agn Part 3 used ``os.path.exists``,
  which counts a crashed run as done);
- the reuse map lists only rows that are actually reused (almac11 also listed incomplete
  candidates with COMPLETE=False);
- the preflight runs each check only where an arm needs it: CLUMPY for Nenkova arms, the Hopkins
  template round trip for Hopkins arms, PartType5 in the cutouts when any arm has BH_SED=True;
- arm homogeneity is checked against ONE reference arm (default ``dust_on`` or the first arm) with
  the almac11 allow-list; pass ``allowed=BH_KEYS`` for the stricter AGN-on/off test of cis100_rt_agn.
"""
import contextlib
import copy
import glob
import io
import os
import re
import zipfile
from collections import defaultdict

import numpy as np
import h5py

from . import MASTERS_DIR
from .outputs import parse_master, sed_is_complete, tree_rtout_path

__all__ = [
    "ARM_PRESETS", "ALLOWED_ARM_DIFFS", "BH_KEYS", "BH_FIELDS", "arm",
    "Preflight", "preflight", "powderday_front_end", "check_bh_fields", "check_masters",
    "check_arm_homogeneity", "check_hopkins_template", "check_snapshots",
    "verify_bh_cutouts", "Plan", "plan_runs", "stage_arms", "verify_staged", "submit_commands", "Campaign",
    "write_keys", "read_keys",
]

# ═════════════════════════════════════════════════════════════════════════════
# Arms
# ═════════════════════════════════════════════════════════════════════════════

ARM_PRESETS = {
    "dust_on": dict(paramf="parameters_master.py", cost=1.0,
                    expect=dict(BH_SED="False", dust_grid_type="manual", n_theta=4, incl=None)),
    "dust_off": dict(paramf="parameters_master-nodust.py", cost=0.2,
                     expect=dict(BH_SED="False", dust_grid_type="dtm", n_theta=4, incl=None)),
    "agn_hopkins": dict(paramf="parameters_master-agn.py", cost=8.0,
                        expect=dict(BH_SED="True", BH_model="Hopkins", dust_grid_type="manual",
                                    n_theta=4, incl=None)),
    **{f"nenkova_i{i}": dict(paramf=f"parameters_master-nenkova-i{i}.py", cost=2.0,
                             expect=dict(BH_SED="True", BH_model="Nenkova", dust_grid_type="manual",
                                         n_theta=1, incl=i))
       for i in (90, 60, 30)},
}
"""The masters of ``simbanator/rt/masters`` and the knobs they must carry. Costs in units of one
4-sightline dust_on galaxy (~9 cpu-h at 1e6 photons, CEERS benchmark): dust_off ~0.2 (no dust RT),
AGN ~8x, the single-sightline torus arms 8/4 = 2."""

# Only these knobs may differ from the reference arm (almac11 / m25 Part 1 check 4).
ALLOWED_ARM_DIFFS = frozenset({"BH_SED", "BH_eta", "BH_model", "BH_modelfile", "BH_var", "nenkova_params",
                               "THETA", "PHI", "dust_grid_type", "dusttometals_ratio",
                               "n_photons_raytracing_dust"})
# The AGN-on vs AGN-off test of cis100_rt_agn: nothing but the BH settings may differ.
BH_KEYS = frozenset({"BH_SED", "BH_eta", "BH_model", "BH_modelfile", "BH_var", "nenkova_params"})
BH_FIELDS = ("coordinates", "luminosity", "nu", "sed")
_BAD_BH_MARKER = '("bh' + "','"        # ("bh','<name>") = ONE string, not a tuple: yt 4.4 raises on it


def arm(name, tag=None, *, preset=None, who="all", stage=True, reuse=(), root=None, **overrides):
    """One arm: the preset ``preset`` (default ``name``) with ``overrides`` (paramf, expect, cost)."""
    spec = copy.deepcopy(ARM_PRESETS.get(preset or name, {}))
    if "expect" in overrides and "expect" in spec:
        spec["expect"] = {**spec["expect"], **overrides.pop("expect")}
    spec.update(overrides)
    if "paramf" not in spec:
        raise ValueError(f"arm {name!r}: no preset of that name, so paramf= is required")
    spec.setdefault("expect", {})
    spec.setdefault("cost", 1.0)
    spec.update(name=name, tag=tag or name, who=who, stage=bool(stage), reuse=list(reuse), root=root)
    return spec


def _bh_arm(spec):
    return str(spec.get("expect", {}).get("BH_SED")) == "True"


def _expect_mismatch(values, expect):
    return [k for k, want in expect.items()
            if want is not None and values.get(k) != str(want) and values.get(k) != want]


# ═════════════════════════════════════════════════════════════════════════════
# Preflight (read-only; powderday is never imported)
# ═════════════════════════════════════════════════════════════════════════════

class Preflight:
    """Collected FAIL / WARN lines, the info printed, and the resolved powderday paths."""

    def __init__(self):
        self.fails, self.warns, self.lines = [], [], []
        self.pd_front_end = self.pd_dir = None
        self.masters = {}               # arm -> (values, source)

    @property
    def ok(self):
        return not self.fails

    def fail(self, msg):
        self.fails.append(msg)

    def warn(self, msg):
        self.warns.append(msg)

    def info(self, msg):
        self.lines.append(msg)

    def report(self, file=None):
        for line in self.lines:
            print(line, file=file)
        print("\n" + "=" * 78, file=file)
        for w in self.warns:
            print("WARN:", w, file=file)
        for f_ in self.fails:
            print("FAIL:", f_, file=file)
        print("PREFLIGHT PASSED" if self.ok else "PREFLIGHT FAILED - do NOT extract or stage", file=file)

    def require(self):
        if not self.ok:
            raise RuntimeError(f"Preflight failed ({len(self.fails)} FAIL) - do NOT run the extraction or staging.")


def powderday_front_end(setup_script):
    """``PD_FRONT_END`` of the cluster job template -> (front end, its dir) or (None, None).
    Python puts the front end's directory first on sys.path, so THAT tree is the powderday the jobs run."""
    if not os.path.exists(setup_script):
        return None, None
    m = re.search(r'PD_FRONT_END=\\?"([^"\\]+)', open(setup_script).read())
    if m is None:
        return None, None
    return m.group(1), os.path.dirname(m.group(1))


def check_bh_fields(source_text, expected=BH_FIELDS):
    """gadget2pd.py BH field names -> ``(ok, n malformed, names found)``."""
    bad = source_text.count(_BAD_BH_MARKER)
    good = sorted(set(re.findall(r'add_field\(\("bh","(\w+)"\)', source_text)))
    return (bad == 0 and good == sorted(expected)), bad, good


def check_masters(arms, masters_dir, pf):
    """Every arm's master exists and carries its ``expect`` knobs; BH arms keep BH_var False."""
    pf.info("\nper-arm parameter masters:")
    for name, spec in arms.items():
        p = os.path.join(masters_dir, spec["paramf"])
        if not os.path.exists(p):
            pf.fail(f"{name}: {spec['paramf']} not found in {masters_dir}")
            continue
        v, src = parse_master(p)
        pf.masters[name] = (v, src)
        bad = _expect_mismatch(v, spec["expect"])
        pf.info(f"  {name:12s} {spec['paramf']:34s} BH_SED={str(v['BH_SED']):5s} model={str(v['BH_model']):8s} "
                f"i={str(v['incl']):4s} n_theta={v['n_theta']} grid={v['dust_grid_type']} "
                f"-> {'PASS' if not bad else 'FAIL ' + str(bad)}")
        if bad:
            pf.fail(f"{name}: {spec['paramf']} knobs {bad} do not match {spec['expect']}")
        if v["BH_SED"] == "True" and v["BH_var"] != "False":
            pf.fail(f"{name}: BH_var must be False (L_AGN = 0.1 Mdot c^2, consistent with the f_Edd split)")


def _code_lines(src):
    return [l for l in src.splitlines() if l.strip() and not l.strip().startswith("#")]


def check_arm_homogeneity(masters, pf, reference=None, allowed=ALLOWED_ARM_DIFFS):
    """Arms may differ from the reference arm only in ``allowed`` knobs, else an arm difference no
    longer isolates the dust / AGN / torus effect. ``masters`` = {arm: (values, source)}."""
    if not masters:
        return
    reference = reference if reference in masters else ("dust_on" if "dust_on" in masters else next(iter(masters)))
    ref = set(_code_lines(masters[reference][1]))
    pf.info(f"\narm homogeneity (vs {reference}; allowed: {sorted(allowed)}):")
    for name, (_, src) in masters.items():
        if name == reference:
            continue
        keys = set()
        for line in sorted(ref ^ set(_code_lines(src))):
            mk = re.match(r"\s*(\w+)\s*=", line)
            keys.add(mk.group(1) if mk else line.strip())
        extra = sorted(keys - set(allowed))
        pf.info(f"  {name:12s} differs in: {sorted(keys)}")
        if extra:
            pf.fail(f"{name}: differs from {reference} outside the allowed knobs ({extra})")


def check_hopkins_template(pd_dir, pf, lbol=1e43):
    """Load powderday's hopkins.py from its file (numpy only; bypasses powderday/__init__), take the
    template at ``lbol`` erg/s exactly as gadget2pd does, integrate it back: must return ~lbol."""
    import importlib.util as ilu
    hop = os.path.join(pd_dir, "powderday", "agn_models", "hopkins.py")
    try:
        s = ilu.spec_from_file_location("_pd_hopkins_standalone", hop)
        mod = ilu.module_from_spec(s)
        s.loader.exec_module(mod)
        lsun = 3.9e33                                  # erg/s, as the template defines it
        with contextlib.redirect_stdout(io.StringIO()):
            lognu, lognulnu = mod.agn_spectrum(np.log10(lbol / lsun))
        lognu = np.asarray(lognu)[:-4]                 # the last 4 are band luminosities
        nulnu = 10.0 ** np.asarray(lognulnu)[:-4]
        trap = getattr(np, "trapezoid", None) or np.trapz
        ratio = np.log(10) * trap(nulnu, lognu) / lbol
        pf.info(f"\nHopkins template: {len(lognu)} SED points, L_bol {lbol:.1e} erg/s in -> ratio {ratio:.2f} "
                "back (<1: the grid stops at 300 um / 100 keV)")
        if not 0.5 < ratio < 1.5:
            pf.fail(f"the Hopkins template returns {ratio:.3g}x its L_bol - the erg/s vs Lsun convention changed")
    except Exception as e:                             # noqa: BLE001 - any failure here is a FAIL line
        pf.fail(f"could not evaluate the Hopkins template at {hop}: {e!r}")


def check_snapshots(sim, snaps, pf, hydro_dir_base=None, prefix=None, need_bh=False):
    """Per anchor snapshot: a caesar catalogue, and either the snapshot (for an extraction) or the
    cutouts; with ``need_bh``, existing cutouts must carry PartType5."""
    pf.info("")
    for s in sorted({int(x) for x in snaps}):
        cat = os.path.exists(sim.get_caesar_file(s))
        try:
            snp = os.path.exists(sim.get_snapshot_file(s))
        except Exception:                              # noqa: BLE001
            snp = False
        cuts, p5 = [], None
        if hydro_dir_base:
            cdir = os.path.join(hydro_dir_base, f"snap_{s:03d}")
            cuts = sorted(glob.glob(os.path.join(cdir, f"{prefix or ''}*_snap{s:03d}_gal*.h5")))
            if cuts:
                with h5py.File(cuts[0], "r") as f:
                    p5 = "PartType5" in f
        pf.info(f"  snap {s:03d}: catalog {cat} | snapshot {snp} | cutouts {len(cuts)} | PartType5 in first: {p5}")
        if not cat:
            pf.fail(f"snap {s}: no caesar catalog")
        if not snp and not cuts:
            pf.fail(f"snap {s}: neither the snapshot (for an extraction) nor cutouts")
        if need_bh and cuts and not p5:
            # The extraction step re-extracts every selected cutout without PartType5 from the snapshot, and
            # verify_bh_cutouts is the gate before staging; only without the snapshot is this unrecoverable.
            if snp:
                pf.warn(f"snap {s}: cutouts without PartType5 (first file) - the extraction re-extracts the "
                        "selected ones from the snapshot; the BH check after it is the gate")
            else:
                pf.fail(f"snap {s}: cutouts lack PartType5 and the snapshot is missing - BH_SED arms cannot run")


def preflight(arms, sim=None, snaps=(), *, hydro_dir_base=None, prefix=None, masters_dir=MASTERS_DIR,
              setup_script=None, reference=None, allowed=ALLOWED_ARM_DIFFS, hopkins_lbol=1e43,
              check_egg=True, repo_masters=None, raise_on_fail=True, verbose=True):
    """Will the arms run what we think? Read-only, no powderday import. Returns a ``Preflight``
    (``.ok``) and raises on any FAIL unless ``raise_on_fail=False``."""
    pf = Preflight()
    pf.info(f"paramf files resolve against the IMPORTED simbanator: {masters_dir}")
    if repo_masters is None:
        from ..io import repo_root
        repo_masters = os.path.join(str(repo_root()), "simbanator", "rt", "masters")
    if os.path.realpath(masters_dir) != os.path.realpath(repo_masters):
        pf.warn(f"imported simbanator ({masters_dir}) is not the repo copy ({repo_masters}); "
                "sync / reinstall first or the masters there may be missing or stale")

    # 1. the powderday copy the jobs import, its BH field names, its consumer side
    setup_script = setup_script or os.path.join(masters_dir, "cosmology_setup_all_cluster.cis.sh")
    pf.pd_front_end, pf.pd_dir = powderday_front_end(setup_script)
    if pf.pd_front_end is None:
        pf.fail(f"could not read PD_FRONT_END out of {setup_script}")
    else:
        pf.info(f"jobs run       : python {pf.pd_front_end} . parameters_master snapNN_ID")
        if not os.path.exists(pf.pd_front_end):
            pf.fail(f"{pf.pd_front_end} does not exist")
        psd = os.path.join(os.environ.get("POWDERDAY_ROOT", os.path.expanduser("~")), "powderday")
        if os.path.realpath(psd) != os.path.realpath(pf.pd_dir):
            pf.warn(f"parameters_master pd_source_dir -> {psd}, but the jobs import {pf.pd_dir}")
        g2p = os.path.join(pf.pd_dir, "powderday", "front_ends", "gadget2pd.py")
        if not os.path.exists(g2p):
            pf.fail(f"{g2p} not found")
        else:
            ok, bad, good = check_bh_fields(open(g2p).read())
            pf.info(f"BH field names : malformed {bad} | correct {good}")
            if not ok:
                pf.fail("gadget2pd.py BH field names are malformed - every BH_SED=True job would raise "
                        "ValueError. Re-apply the fix (*.pre-bhfix-20260730.bak).")
        sc = os.path.join(pf.pd_dir, "powderday", "source_creation.py")
        if os.path.exists(sc) and 'reg["bh","sed"]' not in open(sc).read().replace("'", '"'):
            pf.fail('source_creation.py no longer indexes reg["bh","sed"] - the field-name contract changed')
        if check_egg:
            _check_egg(pf)

    # 2. masters, 3. the AGN models they need, 4. homogeneity
    check_masters(arms, masters_dir, pf)
    models = {str(pf.masters[a][0].get("BH_model")) for a in pf.masters if pf.masters[a][0].get("BH_SED") == "True"}
    if "Nenkova" in models:
        clumpy = os.path.join(os.environ.get("POWDERDAY_ROOT", os.path.expanduser("~")),
                              "powderday", "agn_models", "clumpy_models_201410_tvavg.hdf5")
        if os.path.exists(clumpy):
            pf.info(f"\nCLUMPY grid    : {clumpy} ({os.path.getsize(clumpy) / 1e9:.2f} GB)")
        else:
            pf.fail(f"CLUMPY grid missing: {clumpy} - the Nenkova arms cannot run")
    if "Hopkins" in models and pf.pd_dir:
        check_hopkins_template(pf.pd_dir, pf, lbol=hopkins_lbol)
    check_arm_homogeneity(pf.masters, pf, reference=reference, allowed=allowed)

    # 5. catalogues + snapshots / cutouts
    if sim is not None and len(snaps):
        check_snapshots(sim, snaps, pf, hydro_dir_base=hydro_dir_base, prefix=prefix,
                        need_bh=any(_bh_arm(s) for s in arms.values()))
    if verbose:
        pf.report()
    if raise_on_fail:
        pf.require()
    return pf


def _check_egg(pf):
    """The installed powderday egg is only a fallback: malformed BH names there are a WARN."""
    import importlib.util as ilu
    try:
        sp = ilu.find_spec("powderday")                # locates, does not execute
        origin = sp.origin if sp else None
    except Exception as e:                             # noqa: BLE001
        pf.warn(f"could not locate an installed powderday: {e}")
        return
    if origin and ".egg" + os.sep in origin:
        egg = origin.split(".egg" + os.sep)[0] + ".egg"
        try:
            with zipfile.ZipFile(egg) as z:
                ok, bad, _ = check_bh_fields(z.read("powderday/front_ends/gadget2pd.py").decode("utf8"))
        except Exception as e:                         # noqa: BLE001
            pf.warn(f"could not read {egg}: {e}")
            return
        if not ok:
            pf.warn(f"{os.path.basename(egg)} still has the malformed BH names; the jobs use the "
                    "PD_FRONT_END tree, but anything importing powderday from elsewhere would crash")


# ═════════════════════════════════════════════════════════════════════════════
# Cutouts: PartType5 against caesar
# ═════════════════════════════════════════════════════════════════════════════

def verify_bh_cutouts(sim, keys, hydro_dir_base, prefix, agn_keys=(), raise_on_fail=True, verbose=True):
    """Every cutout exists, its BH count equals caesar's ``nbh``, its PartType5 has BH_Mass /
    BH_Mdot / Coordinates, and every key in ``agn_keys`` hosts >= 1 BH. Returns the counts and
    the problem lists; raises on any problem (or when no cutout has a BH at all)."""
    from ..particles.cutouts import cutout_path
    keys = sorted({(int(s), int(g)) for s, g in keys})
    agn_keys = {(int(s), int(g)) for s, g in agn_keys}
    nbh_cat = {}
    for s in sorted({k[0] for k in keys}):
        with h5py.File(sim.get_caesar_file(s), "r") as f:
            nbh_cat[s] = dict(zip(np.asarray(f["galaxy_data/GroupID"][:], int),
                                  np.asarray(f["galaxy_data/nbh"][:], int)))
    out = dict(n=0, n_with_bh=0, n_bh=0, nbh={}, missing=[], mismatch=[], no_fields=[], agn_no_bh=[])
    for s, g in keys:
        p = cutout_path(hydro_dir_base, prefix, s, g)
        if not os.path.exists(p):
            out["missing"].append((s, g))
            continue
        out["n"] += 1
        with h5py.File(p, "r") as f:
            grp = f["PartType5"] if "PartType5" in f else None
            n_here = grp["BH_Mass"].shape[0] if grp is not None and "BH_Mass" in grp else 0
            if grp is not None and not {"BH_Mass", "BH_Mdot", "Coordinates"} <= set(grp.keys()):
                out["no_fields"].append((s, g, sorted(grp.keys())))
        out["nbh"][(s, g)] = n_here
        if n_here:
            out["n_with_bh"] += 1
            out["n_bh"] += n_here
        if n_here != nbh_cat[s].get(g, 0):
            out["mismatch"].append((s, g, n_here, nbh_cat[s].get(g, 0)))
        if (s, g) in agn_keys and n_here == 0:
            out["agn_no_bh"].append((s, g))
    if verbose:
        print(f"cutouts found        : {out['n']} / {len(keys)}")
        print(f"  with >=1 black hole: {out['n_with_bh']} ({out['n_bh']} BH particles)")
        for k, label in (("missing", "MISSING cutouts"), ("no_fields", "PartType5 lacks BH_Mass/BH_Mdot/Coordinates"),
                         ("mismatch", "nbh != caesar (snap, gid, cutout, caesar)"),
                         ("agn_no_bh", "AGN host without a BH particle")):
            if out[k]:
                print(f"  !! {label}: {len(out[k])} e.g. {out[k][:5]}")
    bad = out["missing"] or out["no_fields"] or out["mismatch"] or out["agn_no_bh"]
    if raise_on_fail and out["n"] and out["n_with_bh"] == 0:
        raise RuntimeError("no cutout contains a black hole - re-extract with PartType5; staging now "
                           "would reproduce an AGN-free run")
    if raise_on_fail and bad:
        raise RuntimeError("cutouts inconsistent with caesar - resolve before staging")
    if verbose and not bad:
        print("PartType5 verified - safe to stage.")
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Plan = reconcile before the RT, census after it
# ═════════════════════════════════════════════════════════════════════════════

PLAN_COLUMNS = ("ARM", "SNAPSHOT", "GROUPID_SNAPSHOT", "TREE_TAG", "RTOUT_PATH", "COMPLETE", "STATUS")


class Plan:
    """``rows`` = one per (arm, galaxy): dict with the PLAN_COLUMNS; ``run`` = {arm: [keys to stage]}."""

    def __init__(self, arms, rows):
        self.arms, self.rows = arms, rows
        self.run = {a: [(r["SNAPSHOT"], r["GROUPID_SNAPSHOT"]) for r in rows
                        if r["ARM"] == a and r["STATUS"] == "to_run"] for a in arms}

    def count(self, arm, status):
        return sum(1 for r in self.rows if r["ARM"] == arm and r["STATUS"] == status)

    def cost(self):
        """New RT cost in dust_on-equivalent galaxy runs."""
        return sum(len(self.run[a]) * float(self.arms[a].get("cost", 1.0)) for a in self.arms)

    def table(self, status=None):
        from astropy.table import Table
        rows = [r for r in self.rows if status is None or r["STATUS"] in np.atleast_1d(status)]
        if not rows:
            return Table(names=PLAN_COLUMNS, dtype=(str, int, int, str, str, bool, str))
        return Table(rows=[tuple(r[c] for c in PLAN_COLUMNS) for r in rows], names=PLAN_COLUMNS)

    def write(self, path, status=None):
        """The source map (every row) or, with ``status='reused'``, the reuse map."""
        self.table(status).write(path, overwrite=True)
        return path

    def report(self, file=None):
        print(f'{"arm":12s} {"tree":34s} {"to run":>7s} {"done":>6s} {"reused":>7s} {"pending":>8s}', file=file)
        for a, spec in self.arms.items():
            print(f'{a:12s} {spec["tag"]:34s} {len(self.run[a]):7d} {self.count(a, "done"):6d} '
                  f'{self.count(a, "reused"):7d} {self.count(a, "pending"):8d}'
                  + ("" if spec["stage"] else "   existing tree: pending = rerun its submit_all_snaps.sh"),
                  file=file)
        print(f"\nnew RT cost ~ {self.cost():.0f} dust_on-equivalent galaxy runs "
              "(CEERS benchmark: ~9 cpu-h each at 1e6 photons)", file=file)


def _reuse_sources(spec, key):
    for src in spec.get("reuse", ()):
        got = src(key) if callable(src) else src
        if got:
            yield got


def plan_runs(arms, keys, sed_out, subsets=None):
    """Which galaxy of which arm is done, reused, to run or pending. ``keys`` = (snap, gid) of the
    whole sample; ``subsets`` = {who: keys} for arms restricted to e.g. AGN / BH hosts."""
    keys = sorted({(int(s), int(g)) for s, g in keys})
    subsets = {w: {(int(s), int(g)) for s, g in ks} for w, ks in (subsets or {}).items()}
    rows = []
    for a, spec in arms.items():
        who = spec.get("who", "all")
        if who != "all" and who not in subsets:
            raise KeyError(f"arm {a!r}: who={who!r} is not in subsets {sorted(subsets)}")
        for key in keys:
            if who != "all" and key not in subsets[who]:
                continue
            snap, gid = key
            own = tree_rtout_path(spec.get("root") or sed_out, spec["tag"], snap, gid)
            row = dict(ARM=a, SNAPSHOT=snap, GROUPID_SNAPSHOT=gid, TREE_TAG=spec["tag"], RTOUT_PATH=own,
                       COMPLETE=False, STATUS="to_run" if spec["stage"] else "pending")
            if sed_is_complete(own):
                row.update(COMPLETE=True, STATUS="done")
            else:
                for tag, root in _reuse_sources(spec, key):
                    p = tree_rtout_path(root, tag, snap, gid)
                    if sed_is_complete(p):
                        row.update(TREE_TAG=tag, RTOUT_PATH=p, COMPLETE=True, STATUS="reused")
                        break
            rows.append(row)
    return Plan(arms, rows)


# ═════════════════════════════════════════════════════════════════════════════
# Stage, verify, submit
# ═════════════════════════════════════════════════════════════════════════════

def _snap_dir(sed_out, tag, s):
    jdir = os.path.join(sed_out, tag, "powderday_sed_out", f"snap_{int(s):03d}")
    if not os.path.isdir(jdir):
        alt = os.path.join(sed_out, tag, "powderday_sed_out", f"snap_{int(s)}")
        if os.path.isdir(alt):
            return alt
    return jdir


def stage_arms(sim, plan, preflight_result, *, sed_out, hydro_dir_base, prefix, partition,
               subset="plist", radius=None, selection_prefix="rt", arms_to_stage=None, makesed=None, **master_kw):
    """MakeSED.selection_gals + create_master for every arm with galaxies to run. Jobs are written,
    never submitted. Refuses without a passed preflight. ``makesed`` = the MakeSED class (tests)."""
    if preflight_result is None or not preflight_result.ok:
        raise RuntimeError("Preflight did not pass - nothing staged.")
    if makesed is None:
        from .makesed import MakeSED as makesed
    staged = {}
    for a, spec in plan.arms.items():
        if arms_to_stage is not None and a not in arms_to_stage:
            continue
        keys = plan.run[a]
        if not spec["stage"] or not keys:
            print(f"{a:12s}: nothing to run - skipped")
            continue
        snaps = np.array([k[0] for k in keys], int)
        ids = np.array([k[1] for k in keys], int)
        root = spec.get("root") or sed_out
        ms = makesed(sim, nnodes=1, model_run_name=spec["tag"], hydro_dir_base=hydro_dir_base,
                     selection_file=f"{selection_prefix}_{a}", output_dir=root, run_tag=spec["tag"])
        ms.selection_gals(snaps=snaps, galaxyID=ids)
        ms.create_master("cluster", subset, radius=radius, partition=partition, prefix=prefix,
                         paramf=spec["paramf"], snaps_to_run=None, **master_kw)
        staged[a] = os.path.join(root, spec["tag"])
        print(f"{a:12s}: staged {len(keys)} galaxies over snaps {sorted(set(snaps.tolist()))} -> {staged[a]}")
    return staged


def verify_staged(plan, sed_out, verbose=True):
    """Each staged snapshot: the master written there carries the arm's knobs and ids.txt lists
    exactly the planned galaxies. Returns (ok, rows)."""
    rows, ok = [], True
    for a, spec in plan.arms.items():
        if not spec["stage"] or not plan.run[a]:
            continue
        exp = spec["expect"]
        if verbose:
            print(f"=== {a} -> {spec['tag']} (expect {exp}) ===")
        for s in sorted({k[0] for k in plan.run[a]}):
            jdir = _snap_dir(spec.get("root") or sed_out, spec["tag"], s)
            pm = os.path.join(jdir, "parameters_master.py")
            nexp = sum(1 for k in plan.run[a] if k[0] == s)
            if not os.path.exists(pm):
                rows.append(dict(arm=a, snap=s, ok=False, n_ids=0, n_expected=nexp, bad=["no parameters_master.py"]))
                ok = False
                if verbose:
                    print(f"  snap {s:03d}: !! no parameters_master.py")
                continue
            v, _ = parse_master(pm)
            idf = os.path.join(jdir, "ids.txt")
            ids = sorted(int(x) for x in open(idf).read().split()) if os.path.exists(idf) else []
            want = sorted(k[1] for k in plan.run[a] if k[0] == s)
            bad = _expect_mismatch(v, exp)
            good = not bad and ids == want
            ok &= good
            rows.append(dict(arm=a, snap=s, ok=good, n_ids=len(ids), n_expected=nexp, bad=bad))
            if verbose:
                print(f"  snap {s:03d}: BH_SED={v['BH_SED']} model={v['BH_model']} i={v['incl']} "
                      f"n_theta={v['n_theta']} grid={v['dust_grid_type']} | ids {len(ids)} (expect {nexp})"
                      f"{'' if ids == want or len(ids) != nexp else ' (different ids)'} -> {'OK' if good else 'FAIL'}")
    if verbose:
        print("\n" + ("staging verified" if ok else "!! STAGING PROBLEM - do not submit"))
    return ok, rows


def submit_commands(plan, sed_out, order=None):
    """The sbatch lines (cheap arms first by cost unless ``order``), then the resubmits of existing
    trees with pending SEDs. Never runs anything."""
    order = list(order) if order else sorted(plan.arms, key=lambda a: float(plan.arms[a].get("cost", 1.0)))
    out = []
    for a in order:
        spec = plan.arms[a]
        for s in sorted({k[0] for k in plan.run[a]}):
            jdir = _snap_dir(spec.get("root") or sed_out, spec["tag"], s)
            jobs = sorted(glob.glob(os.path.join(jdir, "master.snap*.job")))
            out.append(f"cd {jdir} && sbatch {os.path.basename(jobs[-1])}" if jobs
                       else f"# !! no master.snap*.job in {jdir} - staging failed?")
    pending = defaultdict(int)
    for r in plan.rows:
        if r["STATUS"] == "pending":
            pending[r["ARM"]] += 1
    for a, n in sorted(pending.items()):
        tree = os.path.join(plan.arms[a].get("root") or sed_out, plan.arms[a]["tag"], "powderday_sed_out")
        out.append(f"# {a}: {n} SEDs incomplete in the EXISTING tree\ncd {tree} && bash submit_all_snaps.sh")
    return out


# ═════════════════════════════════════════════════════════════════════════════
# A free-standing set of galaxies (the rt_keys product)
# ═════════════════════════════════════════════════════════════════════════════

def write_keys(path, keys, note="", **cols):
    """Write the (snap, gal_id) of an RT set to ``path`` (CSV, the ``rt_keys`` product), de-duplicated in first-seen
    order; ``cols`` = extra per-key columns (lists aligned with ``keys``, e.g. ``label=...``), the first value of a
    repeated key kept. ``note`` goes on a leading ``#`` line. -> the number of keys written."""
    import pandas as pd
    seen, rows = set(), []
    for i, (s, g) in enumerate(keys):
        k = (int(s), int(g))
        if k in seen:
            continue
        seen.add(k)
        rows.append(dict(snap=k[0], gal_id=k[1], **{c: v[i] for c, v in cols.items()}))
    d = os.path.dirname(str(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        if note:
            f.write("".join(f"# {ln}\n" for ln in str(note).splitlines()))
        pd.DataFrame(rows, columns=["snap", "gal_id", *cols]).to_csv(f, index=False)
    return len(rows)


def read_keys(path):
    """The ``rt_keys`` CSV -> (sorted unique [(snap, gal_id)], the DataFrame)."""
    import pandas as pd
    df = pd.read_csv(path, comment="#")
    return sorted({(int(s), int(g)) for s, g in zip(df["snap"], df["gal_id"])}), df


# ═════════════════════════════════════════════════════════════════════════════
# The view
# ═════════════════════════════════════════════════════════════════════════════

class Campaign:
    """One RT campaign: the arms, the sample, where the trees and cutouts live. Thin wrapper that
    passes its settings to the functions above."""

    def __init__(self, sim, arms, keys, *, sed_out, hydro_dir_base, prefix, partition=None,
                 subset="plist", radius=None, subsets=None, selection_prefix="rt"):
        self.sim, self.arms = sim, arms
        self.keys = sorted({(int(s), int(g)) for s, g in keys})
        self.sed_out, self.hydro_dir_base, self.prefix = sed_out, hydro_dir_base, prefix
        self.partition = partition or "INTEL_SKYLAKE,INTEL_CASCADE,INTEL_PHI,INTEL_HASWELL"
        self.subset, self.radius, self.selection_prefix = subset, radius, selection_prefix
        self.subsets = subsets or {}
        self.preflight_result = None

    @property
    def snaps(self):
        return sorted({k[0] for k in self.keys})

    def preflight(self, **kw):
        kw.setdefault("hydro_dir_base", self.hydro_dir_base)
        kw.setdefault("prefix", self.prefix)
        self.preflight_result = preflight(self.arms, self.sim, self.snaps, **kw)
        return self.preflight_result

    def verify_cutouts(self, need_bh=None, **kw):
        """PartType5 vs caesar for every galaxy of a BH arm; ``need_bh`` = the subset whose members
        must host a BH (e.g. 'agn')."""
        keys = sorted({k for a, s in self.arms.items() if _bh_arm(s)
                       for k in (self.keys if s["who"] == "all" else self.subsets[s["who"]])}) or self.keys
        agn = self.subsets.get(need_bh, ()) if need_bh else ()
        return verify_bh_cutouts(self.sim, keys, self.hydro_dir_base, self.prefix, agn_keys=agn, **kw)

    def plan(self):
        return plan_runs(self.arms, self.keys, self.sed_out, self.subsets)

    def stage(self, plan, preflight_result=None, **kw):
        return stage_arms(self.sim, plan, preflight_result or self.preflight_result, sed_out=self.sed_out,
                          hydro_dir_base=self.hydro_dir_base, prefix=self.prefix, partition=self.partition,
                          subset=self.subset, radius=self.radius, selection_prefix=self.selection_prefix, **kw)

    def verify(self, plan, **kw):
        return verify_staged(plan, self.sed_out, **kw)

    def submit_commands(self, plan, order=None):
        return submit_commands(plan, self.sed_out, order=order)
