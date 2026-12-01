"""Split / merge notebooks into the project folders (restructure step 7), keeping the cell outputs.

A spec is a list of pieces, each one of
  ("cells", "<source notebook>", lo, hi)   cells lo..hi (inclusive) copied with their outputs
  ("md", "<markdown text>")                a new markdown cell
  ("code", "<python source>")              a new code cell (no outputs)
  ("knobs", "<source notebook>", lo, hi, "<params section>")
                                           like "cells", but top-level literal knobs (ALL_CAPS names assigned
                                           a scalar / list / string-keyed dict literal) are MOVED to the
                                           params file section and replaced by a pointer comment
Edits on copied cells: ("edit", "<source nb>", cell, old, new) applied before the copy (exact, asserted once).

G8 rule: the knob values are carried over exactly; the user tunes them at the end.
"""
import ast
import copy
import json
import math
import re
from pathlib import Path

KNOB_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
# never knobs: physical constants and structural maps stay in the code
NOT_KNOBS = {"GYR", "MSUN_KG", "ZSUN", "SIMBA_H", "AGN_CLASSIFIERS"}


# ── TOML writing (the subset the knobs need) ─────────────────────────────────────────────────────
def toml_value(v):
    if v is None:
        return '"None"'
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_key(k)} = {toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(f"cannot write {type(v).__name__} to TOML: {v!r}")


def _key(k):
    return k if re.match(r"^[A-Za-z0-9_-]+$", k) else json.dumps(k)


def _tomlable(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return True
    if isinstance(v, list):
        return all(_tomlable(x) and not isinstance(x, dict) for x in v)
    if isinstance(v, dict):
        return all(isinstance(k, str) for k in v) and all(_tomlable(x) for x in v.values())
    return False


BLOCK_MARK = "# >>> block "


def write_params(path, sections, header=""):
    """sections: {name: [(knob, value, comment), ...]} -> the TOML file (comments kept above each knob).

    Blocks written by :func:`upsert_block` (other builders' sections) are kept at the end of the file."""
    blocks = _blocks(path)
    out = [header.rstrip() + "\n"] if header else []
    for name, knobs in sections.items():
        out.append(f"\n[{name}]")
        for k, v, c in knobs:
            for line in c:
                out.append(f"# {line}" if line else "#")
            out.append(f"{k} = {toml_value(v)}")
    text = "\n".join(out).lstrip("\n") + "\n"
    for name, body in blocks.items():
        text += f"\n{BLOCK_MARK}{name}\n{body.strip()}\n{BLOCK_MARK.replace('>>>', '<<<')}{name}\n"
    Path(path).write_text(text)


def _blocks(path):
    """{name: text} of the marked blocks in a parameter file."""
    if not Path(path).exists():
        return {}
    import re
    rx = re.compile(re.escape(BLOCK_MARK) + r"(\S+)\n(.*?)\n" + re.escape(BLOCK_MARK.replace(">>>", "<<<")) + r"\1\n",
                    re.S)
    return {m.group(1): m.group(2) for m in rx.finditer(Path(path).read_text())}


def upsert_block(path, name, body):
    """Put ``body`` (TOML sections) into the marked block ``name`` at the end of the parameter file, replacing an
    older copy of it; the rest of the file is left as it is."""
    import re
    text = Path(path).read_text() if Path(path).exists() else ""
    start, end = f"{BLOCK_MARK}{name}\n", f"{BLOCK_MARK.replace('>>>', '<<<')}{name}\n"
    text = re.sub(re.escape(start) + ".*?" + re.escape(end), "", text, flags=re.S).rstrip("\n") + "\n"
    Path(path).write_text(text + f"\n{start}{body.strip()}\n{end}")


# ── knob extraction ──────────────────────────────────────────────────────────────────────────────
def _literal(node):
    try:
        return True, ast.literal_eval(node)
    except Exception:
        return False, None


def extract_knobs(src, section, exclude=NOT_KNOBS, allow=()):
    """Move top-level literal ALL_CAPS assignments out of ``src`` -> (new src, [(knob, value, comments)], kept).

    ``allow``: names moved even though the cell assigns them again further down (a knob whose later assignment
    only normalises it, e.g. under a mode switch): the FIRST, top-level literal is the knob.

    Comments directly above a knob and its trailing inline comment travel with it. Tuple targets of literals
    (``A, B = 1, 2``) split into knobs. ``kept``: ALL_CAPS assignments left in the code (not literal / not TOML).
    """
    tree = ast.parse(src)
    lines = src.splitlines()
    knobs, kept, cut = [], [], []
    stores = {}                                             # a name assigned twice is state, not a knob
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            stores[n.id] = stores.get(n.id, 0) + 1
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        tgt = node.targets[0]
        pairs = []
        if isinstance(tgt, ast.Name) and KNOB_RE.match(tgt.id):
            ok, v = _literal(node.value)
            if ok and isinstance(v, tuple):
                v = list(v)
            empty = ok and isinstance(v, (list, dict)) and not v          # a result container, not a knob
            pairs = [(tgt.id, ok and not empty and tgt.id not in exclude and (stores[tgt.id] == 1 or tgt.id in allow)
                      and _tomlable(v), v)]
        elif isinstance(tgt, ast.Tuple) and all(isinstance(e, ast.Name) and KNOB_RE.match(e.id) for e in tgt.elts):
            ok, v = _literal(node.value)
            if ok and isinstance(v, tuple) and len(v) == len(tgt.elts):
                pairs = [(e.id, e.id not in exclude and (stores[e.id] == 1 or e.id in allow) and _tomlable(x)
                          and not (isinstance(x, (list, dict)) and not x), x)       # an empty container is a result
                         for e, x in zip(tgt.elts, v)]
            else:
                pairs = [(e.id, False, None) for e in tgt.elts]
        if not pairs:
            continue
        if not all(p[1] for p in pairs):
            kept += [p[0] for p in pairs]
            continue
        lo, hi = node.lineno - 1, node.end_lineno - 1
        # comments directly above (a contiguous block of '#' lines, not a section rule '# ──')
        c0 = lo
        while c0 > 0 and lines[c0 - 1].lstrip().startswith("#") and "──" not in lines[c0 - 1] \
                and lines[c0 - 1][:1] == "#":
            c0 -= 1
        # a block that starts the cell or follows a section rule describes the section, not this knob: leave it
        if c0 < lo and (c0 == 0 or "──" in lines[c0 - 1]):
            c0 = lo
        above = [l.strip()[1:].strip() for l in lines[c0:lo]]
        inline = []
        m = re.search(r"#(.*)$", lines[hi])
        if m and lines[hi].count('"') % 2 == 0 and lines[hi].count("'") % 2 == 0:
            inline = [m.group(1).strip()]
            # an inline comment wrapped onto indented comment-only lines below belongs to this knob too
            while hi + 1 < len(lines) and lines[hi + 1][:1] == " " and lines[hi + 1].lstrip().startswith("#"):
                hi += 1
                inline.append(lines[hi].strip()[1:].strip())
        indent = re.match(r"\s*", lines[lo]).group(0)
        names = ", ".join(p[0] for p in pairs)
        cut.append((c0, hi, f"{indent}# {names}: params.toml [{section}]"))
        for j, (k, _, v) in enumerate(pairs):
            knobs.append((k, v, (above if j == 0 else []) + (inline if j == len(pairs) - 1 else [])))
    for c0, hi, rep in sorted(cut, reverse=True):
        lines[c0:hi + 1] = [rep]
    return "\n".join(lines) + ("\n" if src.endswith("\n") else ""), knobs, kept


# ── notebook assembly ────────────────────────────────────────────────────────────────────────────
def _cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def build(spec, sources, edits=(), template=None):
    """-> (notebook dict, {section: knobs}, {section: kept names}). ``sources``: {name: path or an already loaded
    notebook dict (e.g. with edited cells)}."""
    nbs = {k: (copy.deepcopy(p) if isinstance(p, dict) else json.load(open(p))) for k, p in sources.items()}
    for nb_name, i, old, new in edits:
        s = "".join(nbs[nb_name]["cells"][i]["source"])
        assert s.count(old) == 1, f"edit {nb_name}[{i}]: {s.count(old)} matches for {old[:60]!r}"
        nbs[nb_name]["cells"][i]["source"] = s.replace(old, new).splitlines(keepends=True)
    base = nbs[template or next(iter(nbs))]
    out = {"cells": [], "metadata": copy.deepcopy(base["metadata"]), "nbformat": base["nbformat"],
           "nbformat_minor": base["nbformat_minor"]}
    knobs, kept = {}, {}
    for piece in spec:
        kind = piece[0]
        if kind in ("md", "code"):
            out["cells"].append(_cell("markdown" if kind == "md" else "code", piece[1]))
            continue
        nb_name, lo, hi = piece[1], piece[2], piece[3]
        for c in nbs[nb_name]["cells"][lo:hi + 1]:
            c = copy.deepcopy(c)
            c.get("metadata", {}).pop("id", None)
            c.pop("id", None)
            if kind == "knobs" and c["cell_type"] == "code":
                sec = piece[4]
                src, kn, kp = extract_knobs("".join(c["source"]), sec, allow=piece[5] if len(piece) > 5 else ())
                c["source"] = src.splitlines(keepends=True)
                knobs.setdefault(sec, []).extend(kn)
                kept.setdefault(sec, []).extend(kp)
            out["cells"].append(c)
    return out, knobs, kept


def save(nb, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
