# Exceptional Points and Rate–Shape Identifiability in Pseudoscalar–Toponium Mixing

Numerical reproducibility package accompanying the manuscript by Jingxu Wu, Junyi Zhang, Maxim Khlopov, and Maxim Krasnov. It contains the four public CMS input tables used in the analysis, the calculation and plotting code, numerical benchmarks, and all 13 figures in PDF and PNG. After dependency installation, the full run works offline with the included tables.

## Run the full reproduction

Use CPython 3.13. From the repository root, create a virtual environment and install the pinned dependencies.

**Linux and macOS**

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_reproduction.py
```

**Windows PowerShell**

```powershell
python --version
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run_reproduction.py
```

The complete run took 11–21 minutes in the Windows validation runs. It prints the location of a fresh `build/run-*/` directory with `data/`, `figures/`, per-stage `logs/`, and `reproduction_report.json`. A failed stage exits with a nonzero status and gives the log path. The reference files can be inspected directly without running Python.

```sh
python run_reproduction.py --verify-only
```

The quick check uses the Python standard library to verify the archived files and the original HEPData table hashes. The full run also checks the regenerated outputs. JSON and EP scan values are compared with relative tolerance `1e-5` and absolute tolerance `1e-8`. The EP solver residual is required to be below `1e-7`. Numeric mesh comparisons use `3e-5` relative and `2e-5` absolute tolerance. Grid coordinates and the locations of undefined mesh entries are checked exactly. The printed EP table rows are compared as text. The figures are checked for valid PNG encoding, comparable dimensions, and PDF header and end markers.

The GitHub Actions workflow checks archive integrity on pushes and pull requests. Use **Actions → Reproduce manuscript results → Run workflow** to start a full run and download its outputs as a workflow artifact.

## Figures

The paths below point to the archived manuscript figures. Each script can also be run on its own from the repository root, for example `python reproduce/rate_geometry.py`. Individual scripts write to `build/figures/` and `build/data/` as needed. `python reproduce/shape_analysis.py --figures-only` renders Figs. 9–12 using the archived statistical scan for the profile plots.

| Figure | PDF | Generator |
| --- | --- | --- |
| 1 | [Production diagrams](reference/figures/production.pdf) | `production.py` |
| 2 | [Threshold Green function](reference/figures/green.pdf) | `theory.py` |
| 3 | [Complex pole trajectories](reference/figures/poles.pdf) | `theory.py` |
| 4 | [Splitting and branch exchange](reference/figures/splitting.pdf) | `theory.py` |
| 5 | [Coherent interference](reference/figures/interference.pdf) | `theory.py` |
| 6 | [Three-layer rate likelihood and equal-yield width](reference/figures/layered_likelihood.pdf) | `rate_geometry.py` |
| 7 | [Recoil distributions](reference/figures/recoil.pdf) | `theory.py` |
| 8 | [Off-shell sampling](reference/figures/offshell.pdf) | `offshell.py` |
| 9 | [Public CMS template-rate likelihood](reference/figures/cms_rate.pdf) | `shape_analysis.py` |
| 10 | [Public CMS post-fit distributions](reference/figures/cms_postfit.pdf) | `shape_analysis.py` |
| 11 | [Asimov profiles](reference/figures/shape_profile.pdf) | `shape_analysis.py` |
| 12 | [Equal-yield shape comparison and local contours](reference/figures/shape_degeneracy.pdf) | `shape_analysis.py` |
| 13 | [Zeros and poles](reference/figures/zeros_and_poles.pdf) | `theory.py` |

## Numerical results

| File in `reference/data/` | Contents |
| --- | --- |
| [`ep_scan.csv`](reference/data/ep_scan.csv) | 17 exceptional-point solutions, including scale and width variations. The critical coupling `g_ep` is dimensionless. Masses, shifts, and pole energy coordinates are in GeV. `ReEps` and `ImEps` use the potential-subtracted energy convention and `ReM` is the real pole mass. |
| [`ep_table.tex`](reference/data/ep_table.tex) | Rounded rows for the manuscript EP table. |
| [`theory_checks.json`](reference/data/theory_checks.json) | Insertion-convergence diagnostics, pole exchange, local splitting, minima, and recoil benchmarks. |
| [`offshell.json`](reference/data/offshell.json) | Off-shell Monte Carlo summary, signed yield per proposal, and its Monte Carlo standard error. |
| [`statistics.json`](reference/data/statistics.json) | Public template-rate minimum and crossings in pb, signed Asimov points, Fisher matrices, and benchmark separations. Asimov parameter triples follow `(m_A − 2m_t^pole [GeV], g_t, Γ_other [GeV])`. |
| [`toy_contours.npz`](reference/data/toy_contours.npz) | Fig. 11. Arrays `fixed`, `width_profiled`, and `rate_fixed` are indexed by `(g_t, m_A)`. Masses in `m_A` are in GeV. |
| [`layered_likelihood.npz`](reference/data/layered_likelihood.npz) and [`layered_likelihood.json`](reference/data/layered_likelihood.json) | Fig. 6. `relative_likelihood` is indexed by `(width slice, surface_g_t, surface_m_A)`, with width slices at 0 and 2 GeV. `matched_width` is in GeV and indexed by `(g_t, m_A)` with `NaN` where no unique bracketed width was retained. |
| [`additional_checks.json`](reference/data/additional_checks.json) and [`review_checks.json`](reference/data/review_checks.json) | Perturbative continuation, response identities, boundary toys, single-pole comparison, subtraction and narrow-width checks, and the comparison of 63 and seven bins. |

The potential-subtracted benchmarks give `g_ep = 0.2007051392` for the Coulomb kernel and `0.1777433376` after a single one-loop static-potential insertion. The public CMS table has an observed template-rate minimum at `5.144 pb`. The off-shell Monte Carlo uses seed `20261228` and 240,000 proposals. The conditional Poisson toys use seed `1228`.

## Data provenance and interpretation

See [Data sources](DATA_SOURCES.md) for the versioned HEPData identifiers, each table’s role, and the limits of the statistical model. The package’s 63-bin Asimov study uses a parametric response and simplified nuisance model. Its contours and benchmark separations are conditional projections. Please cite the accompanying study and the CMS record when using the archived tables. The study authors are listed in [`CITATION.cff`](CITATION.cff). See [Licensing](LICENSING.md) for the terms that apply to the source tables and the status of the accompanying code and outputs.
