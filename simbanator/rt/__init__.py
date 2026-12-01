"""Radiative transfer with powderday.

- ``makesed``  MakeSED: target selection files, job staging, SED reading (needs caesar + hyperion; loaded on first use)
- ``campaign`` view R1: preflight, plan (reconcile / census), stage, verify and submit an RT campaign
- ``outputs``  tree layout, completeness / job status, staged masters, SED readers (hyperion only inside the readers)
- ``spectra``  mock spectra of star particles (G6): Synthesizer lines + continuum, the observer's measurements,
  the PyNeb line diagnostics (Synthesizer / PyNeb imported only inside the functions)
- ``masters/``  the powderday parameter masters and the cluster setup scripts. MakeSED resolves a bare
  ``paramf`` name inside this folder.
"""
import os as _os

MASTERS_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "masters")

from .outputs import *  # noqa: F401,F403
from . import spectra  # noqa: F401  (numpy only at import)

_LAZY = {n: "makesed" for n in ("MakeSED", "list_sed_apertures", "read_selection_centers", "flatten_results")}

def __getattr__(name):
    # Heavy modules load on first use, so importing this package stays light.
    sub = _LAZY.get(name)
    if sub is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    return getattr(importlib.import_module(f"{__name__}.{sub}"), name)

