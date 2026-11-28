"""Inventory of the notebooks, the library and the tests, for the process map.

Read-only on the repo. Writes ``docs/process_map/inventory.json``:

- ``notebooks``  one entry per root notebook: modified date, imports (simbanator / legacy), sizes
- ``sections``   one entry per markdown level-1/2 section: code lines, defs, knobs, the registry
                 products it mentions, division keyword hits, the October triage verdict if the
                 section still exists
- ``defs``       every top-level function / class of a notebook: lines, body hash, thin-wrapper flag,
                 library name it shadows
- ``def_clusters``     near-duplicate defs across notebooks (token 4-gram Jaccard > DEF_JACCARD)
- ``section_pairs``    sections copied across notebooks (6-gram containment > SEC_CONTAINMENT)
- ``library``    public library names: module, number of notebooks / scripts that call them
- ``tests``      pytest files: test count, legacy imports

Usage: ``python tools/process_map/inventory.py [--triage docs/process_map/triage_oct.json]``
"""
import argparse
import ast
import collections
import glob
import hashlib
import json
import os
import re
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "docs", "process_map", "inventory.json")

DEF_JACCARD = 0.45
SEC_CONTAINMENT = 0.30
SEC_MIN_LINES = 40
DEF_MIN_LINES = 8

SHORT = {
    "powderday_flux_quenched_m25": "pdf", "powderday_flux_quenched_m25_rt": "pdfrt",
    "ks_tracks_quenched_m25": "ks", "paper_ism_prediction_boxes": "ism",
    "paper_figures_quenched_m25": "pfig", "paper_xray_classes_m25": "pxr",
    "agn_states_dusty_vs_pure": "agn", "dusty_qgs_kappa_selection": "kap",
    "starburst_vs_aging": "sba", "noxray_analogues": "nox",
    "quench_mode_vs_sigma_gas": "qm", "residual_dust_quenching": "rdq",
    "residual_dust_quenching_1206": "rdq1206", "box_resolution_comparison": "box",
    "analogues_specphot_almac11": "a11", "analogues_specphot_almac11_rt": "a11rt",
    "analogues_specphot_cis100": "a100", "analogues_specphot_cis100_rt": "a100rt",
    "analogues_specphot_cis100_rt_agn": "a100agn", "analogues_specphot_cis25": "a25",
    "dust_attenuation_vs_bt_z03": "dabt", "multiscale_figure": "msf",
    "agn_feedback_view": "afv", "merger_tracking": "mrg", "sed_critical_epochs": "sce",
}

# Keyword hits that tell which division a section works under (counted, not parsed).
DIVISIONS = {
    "quench_mode": r"\btau_q\b|\bt_QT\b|\bfast\b|\bslow\b|FAST|SLOW|quench(?:ing)?[_ ]mode",
    "kappa_peel": r"kappa_gas|KAPPA|\bpeel|P22_GCUT|s_iso|\brotator",
    "agn_coupling_xray": r"x_coup|XCOUP|coupling|XSCHEME|xray_class|X-ray class|AGN_CLASSIFIER",
    "dose_routes": r"\bdose|\broute|ROUTE|\be_x\b|e_jet",
}

LIB_ALIASES = r"\b(?:sb|io|stats|agn|hist|histories|particles|pf|figs|plotting|rt|phot|photometry|obs|" \
              r"selection|sel|kl|products|catalogs|events|trees|ks|grains|profiles|frames|cutouts|kin|" \
              r"kinematics|tables)\.\w+\("
LEGACY_IMPORT = r"(?:from|import)\s+(modules[\w.]*|ks_tracks_lib|simbanator\.(?:analysis|sed|utils|visualization|data)[\w.]*)"


def _clean(src):
    return "\n".join(l for l in src.split("\n") if not l.lstrip().startswith(("%", "!")))


def _shingles(text, k):
    toks = re.findall(r"\w+|[^\s\w]", text)
    return set(zip(*(toks[i:] for i in range(k))))


def _section_key(title, seen):
    m = re.match(r"\s*(?:Part|Section)\s+([0-9IVX]+[a-z0-9]*)", title)
    m2 = re.match(r"\s*([IVX]+(?:-b)?\.\d+|[0-9]+(?:\.\d+)?)\s", title)
    if m:
        key = "P" + m.group(1)
    elif m2:
        key = "S" + m2.group(1)
    else:
        key = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:24] or "intro"
    base, n = key, 2
    while key in seen:
        key = f"{base}~{n}"
        n += 1
    seen.add(key)
    return key


def library_names():
    lib, src = {}, {}
    for f in sorted(glob.glob(os.path.join(ROOT, "simbanator", "**", "*.py"), recursive=True)):
        rel = os.path.relpath(f, os.path.join(ROOT, "simbanator"))
        if "masters" in rel:
            continue
        text = open(f).read()
        src[rel] = text
        legacy = rel.split("/")[0] in ("analysis", "sed", "utils", "visualization", "data")
        for node in ast.parse(text).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_") and not legacy:
                lib[node.name] = rel
    return lib, src


def read_products():
    import sys
    sys.path.insert(0, ROOT)
    from simbanator.io import registry
    out = {}
    for name, e in registry.PRODUCTS.items():
        base = os.path.basename(e["path"])
        chunks = [c for c in re.split(r"\{[^}]*\}", base) if len(c.strip("_.")) >= 6]
        out[name] = dict(path=e["path"], producer=e.get("producer", ""), stale=e.get("stale", ""),
                         depends_on=list(e.get("depends_on", ())), needle=max(chunks, key=len) if chunks else None)
    return out


def scan_notebooks(lib, products):
    notebooks, sections, defs = [], [], []
    for path in sorted(glob.glob(os.path.join(ROOT, "*.ipynb"))):
        nb = os.path.basename(path)[:-6]
        short = SHORT.get(nb, nb)
        cells = json.load(open(path))["cells"]
        code_all = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        notebooks.append(dict(
            nb=nb, short=short, mtime=time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(path))),
            ncells=len(cells), code_lines=code_all.count("\n"),
            legacy_imports=sorted(set(re.findall(LEGACY_IMPORT, code_all))),
            uses_library="simbanator" in code_all))
        seen, cur = set(), None
        for i, cell in enumerate(cells):
            s = "".join(cell["source"])
            if cell["cell_type"] == "markdown":
                m = re.search(r"^(#{1,2})\s+(.*)", s, re.M)
                if m:
                    title = re.sub(r"\s+", " ", m.group(2)).strip()
                    cur = dict(id=f"{short}:{_section_key(title, seen)}", nb=nb, title=title, cells=[i, i],
                               md=s[:600], src="")
                    sections.append(cur)
                continue
            if cell["cell_type"] != "code":
                continue
            if cur is None:
                cur = dict(id=f"{short}:pre", nb=nb, title="(no header)", cells=[i, i], md="", src="")
                seen.add("pre")
                sections.append(cur)
            cur["cells"][1] = i
            src = _clean(s)
            cur["src"] += src + "\n"
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            for node in tree.body:
                for n in ([node] if not isinstance(node, (ast.If, ast.Try, ast.With)) else node.body):
                    if not isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                        continue
                    body = ast.get_source_segment(src, n) or ""
                    nl = body.count("\n") + 1
                    doc = ast.get_docstring(n) or ""
                    defs.append(dict(
                        id=f"{short}:{n.name}@{i}", nb=nb, section=cur["id"], cell=i, name=n.name, lines=nl,
                        hash=hashlib.md5(ast.dump(n, annotate_fields=False).encode()).hexdigest()[:10],
                        wrapper=nl <= 6 and bool(re.search(LIB_ALIASES, body)),
                        shadows=lib.get(n.name), doc=doc.split("\n")[0][:160], body=body))
    for s in sections:
        src = s["src"]
        s["code_lines"] = src.count("\n")
        s["knobs"] = sorted(set(re.findall(r"^([A-Z][A-Z0-9_]{2,})\s*=", src, re.M)))[:40]
        s["products"] = sorted(k for k, p in products.items()
                               if (p["needle"] and p["needle"] in src) or re.search(r"[\"']" + k + r"[\"']", src))
        s["divisions"] = {k: len(re.findall(rx, src)) for k, rx in DIVISIONS.items() if re.search(rx, src)}
        s["legacy_imports"] = sorted(set(re.findall(LEGACY_IMPORT, src)))
        s["defs"] = [d["id"] for d in defs if d["section"] == s["id"]]
        s["figs"] = sorted(set(re.findall(r"[\"']([\w{}\-.]+\.(?:png|pdf))[\"']", src)))[:20]
    return notebooks, sections, defs


def def_clusters(defs, skip_nbs):
    real = [d for d in defs if not d["wrapper"] and d["lines"] >= DEF_MIN_LINES and d["nb"] not in skip_nbs]
    sh = [_shingles(d["body"], 4) for d in real]
    parent = list(range(len(real)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    sims = {}
    for i in range(len(real)):
        for j in range(i + 1, len(real)):
            if real[i]["nb"] == real[j]["nb"] and real[i]["name"] == real[j]["name"]:
                continue
            a, b = sh[i], sh[j]
            if not a or not b or min(len(a), len(b)) / max(len(a), len(b)) < DEF_JACCARD:
                continue
            jac = len(a & b) / len(a | b)
            if jac > DEF_JACCARD:
                parent[find(i)] = find(j)
                sims[(real[i]["id"], real[j]["id"])] = round(jac, 2)
    groups = collections.defaultdict(list)
    for i, d in enumerate(real):
        groups[find(i)].append(d["id"])
    out = []
    for members in groups.values():
        if len(members) < 2:
            continue
        ms = set(members)
        pair = [dict(a=a, b=b, jaccard=v) for (a, b), v in sims.items() if a in ms]
        by = {d["id"]: d for d in real}
        out.append(dict(id="dc:" + "+".join(sorted({by[m]["name"] for m in members}))[:60], members=sorted(members),
                        notebooks=sorted({by[m]["nb"] for m in members}),
                        lines=sum(by[m]["lines"] for m in members), pairs=pair))
    out.sort(key=lambda c: -c["lines"])
    return out


def section_pairs(sections, skip_nbs):
    big = [s for s in sections if s["code_lines"] >= SEC_MIN_LINES and s["nb"] not in skip_nbs]
    sh = [_shingles(s["src"], 6) for s in big]
    out = []
    for i in range(len(big)):
        for j in range(i + 1, len(big)):
            if big[i]["nb"] == big[j]["nb"] or not sh[i] or not sh[j]:
                continue
            c = len(sh[i] & sh[j]) / min(len(sh[i]), len(sh[j]))
            if c > SEC_CONTAINMENT:
                out.append(dict(a=big[i]["id"], b=big[j]["id"], containment=round(c, 2)))
    out.sort(key=lambda p: -p["containment"])
    return out


def library_usage(lib, notebooks_src, scripts_src):
    out = []
    for name, mod in sorted(lib.items(), key=lambda kv: (kv[1], kv[0])):
        rx = re.compile(r"\b" + re.escape(name) + r"\b")
        nbs = sorted(nb for nb, s in notebooks_src.items() if rx.search(s))
        scr = sorted(f for f, s in scripts_src.items() if rx.search(s))
        out.append(dict(name=name, module=mod, notebooks=nbs, scripts=scr))
    return out


def scan_tests():
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "tests", "test_*.py"))):
        s = open(f).read()
        out.append(dict(file=os.path.relpath(f, ROOT), tests=len(re.findall(r"^def test_", s, re.M)),
                        legacy_imports=sorted(set(re.findall(LEGACY_IMPORT, s))),
                        imports=sorted(set(re.findall(r"from (simbanator[\w.]*) import", s)))))
    return out


def attach_triage(sections, triage_path):
    if not triage_path or not os.path.exists(triage_path):
        return
    rows = json.load(open(triage_path))
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["nb"], r["title"][:50])].append(r)
    for s in sections:
        hit = by.get((s["nb"], s["title"][:50]))
        if hit:
            r = hit[0]
            s["triage"] = dict(verdict=r["verdict"], project=r["project"], target=r.get("target", ""),
                               reason=r.get("reason", ""), summary=r.get("summary", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triage", default=os.path.join(ROOT, "docs", "process_map", "triage_oct.json"))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    lib, lib_src = library_names()
    products = read_products()
    notebooks, sections, defs = scan_notebooks(lib, products)
    attach_triage(sections, a.triage)
    skip = {"residual_dust_quenching_1206", "sph_visual"} | {n["nb"] for n in notebooks if n["nb"].startswith("test_")}
    dcl = def_clusters(defs, skip)
    spairs = section_pairs(sections, skip)
    nb_src = {s["nb"]: "" for s in sections}
    for s in sections:
        nb_src[s["nb"]] += s["src"]
    scripts = {os.path.relpath(f, ROOT): open(f).read()
               for f in glob.glob(os.path.join(ROOT, "*.py")) + glob.glob(os.path.join(ROOT, "omega_feasibility", "*.py"))}
    usage = library_usage(lib, nb_src, scripts)
    for s in sections:
        s.pop("src")
    for d in defs:
        d.pop("body")
    inv = dict(notebooks=notebooks, sections=sections, defs=defs, def_clusters=dcl, section_pairs=spairs,
               library=usage, products=products, tests=scan_tests(),
               counts=dict(notebooks=len(notebooks), sections=len(sections), defs=len(defs),
                           def_lines=sum(d["lines"] for d in defs), def_clusters=len(dcl),
                           section_pairs=len(spairs), library_names=len(usage),
                           library_unused=sum(1 for u in usage if not u["notebooks"] and not u["scripts"])))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(inv, fh, indent=1, sort_keys=True)
    print(json.dumps(inv["counts"]))


if __name__ == "__main__":
    main()
