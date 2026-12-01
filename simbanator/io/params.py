"""The projects' parameter files (G8): one visible, hand-editable ``projects/<project>/params.toml`` per project.

Each notebook of a project has its own ``[section]``; a ``[common]`` section, when present, is read first and the
notebook's section overrides it. Every knob a notebook uses lives there (thresholds, bins, gates, overwrite
switches, build gates ...); no knob values in the analysis cells, no environment variables. The values are
carried over exactly as the cluster copies of the notebooks had them; the user tunes them, not the code.

TOML has no null: the string ``"None"`` reads as None. Lists stay lists (convert to arrays in the notebook when
the code needs one). Python 3.11+ reads TOML with ``tomllib``; older interpreters (the cluster's pd39 is 3.9)
with ``tomli``.

Typical notebook head::

    from simbanator.io import params
    KNOBS = params.load("pipeline", "m25_selection")     # prints every value it read
    globals().update(KNOBS)
"""
from pathlib import Path

from .paths import repo_root

__all__ = ["projects_dir", "params_file", "read", "load", "sections"]

NONE = "None"


def _toml():
    try:
        import tomllib
    except ModuleNotFoundError:                         # Python < 3.11
        import tomli as tomllib
    return tomllib


def projects_dir():
    """``<repo_root>/projects``."""
    return Path(repo_root()) / "projects"


def params_file(project):
    """``projects/<project>/params.toml``."""
    return projects_dir() / project / "params.toml"


def _nones(v):
    if isinstance(v, str) and v == NONE:
        return None
    if isinstance(v, list):
        return [_nones(x) for x in v]
    if isinstance(v, dict):
        return {k: _nones(x) for k, x in v.items()}
    return v


def read(path):
    """A whole parameter file -> ``{section: {knob: value}}`` (``"None"`` -> None)."""
    with open(path, "rb") as f:
        return _nones(_toml().load(f))


def sections(project):
    """The section names of a project's parameter file."""
    return list(read(params_file(project)))


def load(project, section, show=True, path=None, common=True):
    """The knobs of one notebook: ``[common]`` updated with ``[section]`` -> dict.

    ``common=False`` reads ``[section]`` alone (a notebook outside the chain that ``[common]`` belongs to).
    ``show`` prints every knob and its value (the notebook's record of what it ran with). An unknown section is
    an error, never an empty dict.
    """
    p = Path(path) if path is not None else params_file(project)
    if not p.exists():
        raise FileNotFoundError(f"no parameter file {p}")
    allp = read(p)
    if section not in allp:
        raise KeyError(f"[{section}] not in {p} (sections: {', '.join(allp)})")
    out = dict(allp.get("common", {})) if common else {}
    out.update(allp[section])
    if show:
        w = max((len(k) for k in out), default=0)
        print(f"knobs from {p} [{'common + ' if common else ''}{section}]:")
        for k, v in out.items():
            print(f"  {k:<{w}} = {v!r}")
    return out
