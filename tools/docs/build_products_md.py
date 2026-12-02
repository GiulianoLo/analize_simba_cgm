"""Write docs/products.md from simbanator.io.registry (step 9). Never edit the markdown by hand: edit the registry
and re-run ``python tools/docs/build_products_md.py`` (``--check`` exits 1 when the file is out of date)."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simbanator.io import registry  # noqa: E402

OUT = ROOT / "docs" / "products.md"


def run_order(products):
    """Topological levels: level 0 depends on nothing, level n on products of levels < n (order kept within a level)."""
    level, todo = {}, list(products)
    while todo:
        rest = []
        for k in todo:
            deps = products[k].get("depends_on", ())
            if all(d in level for d in deps):
                level[k] = 1 + max((level[d] for d in deps), default=-1)
            else:
                rest.append(k)
        if len(rest) == len(todo):
            raise ValueError(f"dependency cycle among {rest}")
        todo = rest
    return level


def where(producer):
    p = producer or ""
    if p.startswith("projects/pipeline/jobs/"):
        return "cluster job"
    if p.startswith("projects/pipeline/") or "projects/pipeline/" in p:
        return "pipeline notebook"
    if p.startswith("projects/"):
        return p.split("/")[1]
    return "library"


def cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def build():
    P = registry.PRODUCTS
    lev = run_order(P)
    users = {k: sorted(j for j, e in P.items() if k in e.get("depends_on", ())) for k in P}
    out = ["# Products", "",
           "Generated from `simbanator/io/registry.py` by `tools/docs/build_products_md.py`; do not edit by hand.",
           "Paths are relative to the output root (`config/simulations.json` `output_root`, `simbanator.io.paths.output_dir`).",
           "Read them with `simbanator.io.products` (`path` / `require` / `read`; `check` compares a file's stamp with the",
           "conventions below).", "",
           "## Conventions in force", "", "| key | value |", "|---|---|"]
    out += [f"| `{k}` | `{v!r}` |" for k, v in registry.CONVENTIONS.items()]
    out += ["", "Per-run exception to `tree_links`: " + ", ".join(f"`{b}` -> `{v}`" for b, v in registry.TREE_LINKS_BY_BOX.items())
            + " (no particle files there).", "",
            "## Run order", "",
            "Level 0 needs no other product; a product of level n is built from products of lower levels only. Rebuild",
            "a product and everything under it in this order (`products.dependents(name)` lists what goes stale).", ""]
    for n in range(max(lev.values()) + 1):
        names = [k for k in P if lev[k] == n]
        out.append(f"{n}. " + ", ".join(f"`{k}`" for k in names))
    out += ["", "## Every product", "",
            "| product | level | made by | where | built from | read into | conventions | known stale |",
            "|---|---|---|---|---|---|---|---|"]
    for k in sorted(P, key=lambda x: (lev[x], x)):
        e = P[k]
        out.append(f"| `{k}` | {lev[k]} | {cell(e.get('producer', ''))} | {where(e.get('producer'))} | "
                   + ", ".join(f"`{d}`" for d in e.get("depends_on", ())) + " | "
                   + ", ".join(f"`{d}`" for d in users[k]) + " | "
                   + ", ".join(f"`{c}`" for c in e.get("params", ())) + f" | {cell(e.get('stale', ''))} |")
    out += ["", "## Paths and notes", ""]
    for k in sorted(P, key=lambda x: (lev[x], x)):
        e = P[k]
        out.append(f"- **`{k}`**: `{e['path']}`" + (f" — {cell(e['note'])}" if e.get("note") else ""))
    R = getattr(registry, "RETIRED", {})
    if R:
        out += ["", "## Retired", "",
                "No producer and no reader left (their notebooks were deleted in steps 7-8). Listed so that a file met on",
                "the cluster can be named; `products.path` refuses them.", "", "| product | path | was made by |", "|---|---|---|"]
        out += [f"| `{k}` | `{e['path']}` | {cell(e.get('producer', ''))} |" for k, e in R.items()]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 if docs/products.md differs from the registry")
    a = ap.parse_args()
    text = build()
    if a.check:
        ok = OUT.exists() and OUT.read_text() == text
        print("docs/products.md is " + ("current" if ok else "OUT OF DATE: run python tools/docs/build_products_md.py"))
        sys.exit(0 if ok else 1)
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(registry.PRODUCTS)} products, {len(getattr(registry, 'RETIRED', {}))} retired)")
