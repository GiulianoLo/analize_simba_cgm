# Projects

The notebooks, grouped by the question they answer (restructure step 7, decided 2026-11-27 / 2026-12-01). The
library (`simbanator/`) holds everything used by two projects or more; a project keeps what only it uses.

| folder | question |
|---|---|
| `pipeline/` | the shared products every project reads: samples, histories, events, particle files, RT, CIGALE |
| `q1_environment/` | Q1 — environment and assembly history of the selected galaxies |
| `q2_scaling/` | Q2 — scaling relations between stellar and ISM properties of QGs at evolutionary points |
| `q3_agn_mergers/` | Q3 — impact of AGN activity and major / minor mergers on the post-quenching cold gas and dust |
| `q4_dgr_split/` | Q4 — what separates the high-DGR from the low-DGR population long after quenching |
| `q5_observable/` | Q5 — an observable that makes that classification |
| `q6_radial_av/` | Q6 — radial A_V: do redder centres mean higher DGR and a specific evolutionary path |
| `visuals/` | renders, galleries, time GIFs |

Every folder exists (2026-12-01); the root notebooks they replace were deleted in step 8 (2026-12-02; git history keeps them).

## Rules

- **Knobs** (G8): every knob a notebook uses lives in its project's `params.toml`, one `[section]` per notebook
  (+ `[common]`), read at the top with `simbanator.io.params.load(project, section)`. No knob values in the
  analysis cells, no environment variables. The values were carried over from the cluster copies; tune them there.
- **Code**: used once -> stays in the notebook; reused inside a project -> `projects/<p>/_<name>.py`; used by two
  projects -> the library.
- **Products**: notebooks hand results to each other only through registered products (`simbanator.io.products`,
  `simbanator/io/registry.py`), never through a session's memory.
- **Divisions** (D4): no default split. An analysis is undivided unless it names a scheme; the coupling / X-ray
  class and dose x extent were tested and rejected and are removed from the live code (their continuous AGN
  quantities stay as columns; no class column, comparison panel or class-tagged path remains).
- Notebooks run with the notebook's folder as the working directory (Jupyter's default), so `import _m25` finds the
  project's helper module; paths never depend on it (`simbanator.io.paths`).
