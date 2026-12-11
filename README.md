# Project JANUS — Experimental Scripts, Audit Reports, & Raw Result Logs (Sprints 01–03)

This repository archives the raw execution scripts, self-audit reports, preserved failed-search diagnostics, and JSON outputs for **Project JANUS** (`Track G`: Non-Normal Multi-Agent Game Dynamics & Saturation–Stability–Shear Trade-off; `Track I`: Kernel Alignment vs. Unseen-Noise Transport & Lazy–Rich Representation Repair).

All experimental scripts enforce zero `assert` statements (`require()` runtime checks invariant under `python -O`), `parse_known_args()` CLI compatibility, and bitwise SHA-256 verification (`CHECKSUMS.sha256`).

---

## Repository Map

### 1. Sprint 03 (`janus_sprint_03/` — Wave 1 & Wave 2)
- **Scripts**:
  - `janus_sprint_03/exp_x01_x04_repairability.py` — `X04` initial-kernel RKHS repairability audit across 6 bijective representations (`C_7^2`, `C_5^3`) & `X01` unified linear toy model (Theorems J1–J5).
  - `janus_sprint_03/exp_i03_r1_dynamic_ntk.py` — `I03-R1` 8-seed empirical dynamic NTK trajectory $K(t) = J_\theta(t) J_\theta(t)^\top$.
  - `janus_sprint_03/exp_game03a_normal_form.py` — `GAME-03A` 48,000-game finite normal-form sweep with 4-layer deterministic self-audit + separated Layer-5 QRE solver audit & full denominator accounting.
  - `janus_sprint_03/exp_sprint03_wave1_audit_addendum.py` — Wave 1 technical-inspection addendum (`s_K`, `D_shape`, `D_rescale`, $t=0$ per-class margins, $S_U$ projection residuals, explicit `X01` feature realization).
  - `janus_sprint_03/exp_game03s_stageA_exponent.py` — `GAME-03S Stage A` Theorems G8–G10 critical slowing exponent $b = q - 1$ verification on pairwise-additive manufactured QREs (with 60-digit `mpmath` cross-checks).
  - `janus_sprint_03/exp_game03s_stageB_population.py` — `GAME-03S Stage B` unfiltered 48,000-game population re-analysis removing $\rho < 0.98$ (4-regime partition via balanced relaxation operator $L_q$, raw 2×2 tables, uncorrected RR & RD).
  - `janus_sprint_03/exp_nac03r_matched_lazy_rich.py` — `NAC-03R` paired same-initialization Full MLP vs. Frozen Initial Linearization continuum ($\alpha \in \{0.1, 0.3, 1.0, 3.0, 10.0, 30.0\}$, full-batch GD $\eta_\alpha = \eta_0 / \alpha^2$, Theorems I8–I10 active transport & directional margin repair).
  - `janus_sprint_03/exp_game03v_solver_bias.py` — `GAME-03V` strong-solver closure (18-start LM-Newton + $\beta$-continuation) on the 288 failed games and 100 control games of `(independent_random, n=4, m=3, beta=18)` with Manski partial-identification bounds.
  - `janus_sprint_03/exp_game03v_branch_sensitivity.py` — `GAME-03V-BRANCH` equilibrium-branch sensitivity & multi-root population audit across the 100 control games (`372` distinct QRE roots, 6×6 branch-transition tables, exact `Fraction` DP branch-selection intervals).
  - `janus_sprint_03/run_janus_sprint03.py` / `janus_sprint_03/run_janus_sprint03_wave2.py` — Wave 1 & Wave 2 Colab GPU runners.
- **Raw Result JSONs (`janus_sprint_03/results/`)**:
  - `janus_sprint_03/results/x01_x04_repairability.json`
  - `janus_sprint_03/results/i03_r1_dynamic_ntk.json`
  - `janus_sprint_03/results/game03a_self_audit_report.json`
  - `janus_sprint_03/results/game03a_normal_form.json`
  - `janus_sprint_03/results/sprint03_wave1_audit_addendum.json`
  - `janus_sprint_03/results/janus_sprint03_summary.json`
  - `janus_sprint_03/results/game03s_stageA_exponent.json`
  - `janus_sprint_03/results/game03s_stageB_population.json`
  - `janus_sprint_03/results/nac03r_matched_lazy_rich.json`
  - `janus_sprint_03/results/nac03r_per_seed_trajectories.json`
  - `janus_sprint_03/results/game03v_solver_bias.json`
  - `janus_sprint_03/results/janus_sprint03_wave2_summary.json`
  - `janus_sprint_03/results/game03v_branch_sensitivity.json`
  - `janus_sprint_03/results/game03v_branch_root_records.json`
- **Preserved Pre-Redesign Diagnostic Snapshot (`janus_sprint_03/failed_searches/`)**:
  - `janus_sprint_03/failed_searches/GAME03A_SELF_AUDIT_FAILURE/error5_diagnosis.json`
  - `janus_sprint_03/failed_searches/GAME03A_SELF_AUDIT_FAILURE/source_after_patch5.py`

### 2. Earlier Sprints (`janus_sprint/`, `janus_sprint_02/`, `janus_sprint_02_5/`)
- `janus_sprint/` — Sprint 01 frontier exploration (`RIGID-01`, `RANK-01`, `GAME-01`, `NAC-01`) + `results/*.json`.
- `janus_sprint_02/` — Sprint 02 (`GAME-02` core & scale sweep, `NAC-02` 10,000-bijection sweep & swap curve) + `results/*.json`.
- `janus_sprint_02_5/` — Sprint 02.5 (`G03` mechanism counterfactuals & 5-method nonlinear control, `I03` exact counterexample & `Rep_D` transport repair) + `results/*.json`.

### 3. Publication Preparation Packages (`paper_janus_g/` & `paper_janus_i/`)
- **Paper JANUS-G (`paper_janus_g/`)**:
  - `paper_janus_g/latex/main_JANUS_G.tex` & `paper_janus_g/latex/references_G.bib` — arXiv-ready LaTeX preprint & BibTeX project generated deterministically via `scripts/build_latex_projects.py`.
  - `paper_janus_g/manuscript_JANUS_G.md` — Pre-LaTeX Audit Revised (v2 + Step 7A `G-6D01`–`G-6D05`) English manuscript draft (*Saturation-Induced Shear and Critical Slowing in Strategic Learning Dynamics: A Sensitivity-Power Framework for Non-Normal Equilibrium Accessibility*), incorporating all cross-audit resolutions `G-PL01`–`G-PL12` & `G-GEM-PL01`.
  - `paper_janus_g/claim_ledger_G_v2.md` — Revised Pre-LaTeX Cross-Audit Claim Ledger v2 (`G-PL01`–`G-PL12` delta register + updated `G-C01`–`G-C20`).
  - `paper_janus_g/claim_ledger_G.md` — Historical v1 Frozen Claim Ledger (preserved unmodified at commit `b59ed58`).
  - `paper_janus_g/scripts/generate_figures_G.py` — Deterministic figure & table generator reading directly from saved Sprint 01–03 JSONs (zero hardcoded experimental numbers, zero `assert` statements).
  - `paper_janus_g/figures/` — `Figures G2–G8` exported simultaneously in `.pdf`, `.svg`, and `300 dpi` `.png`.
  - `paper_janus_g/tables/` — Backing plot datasets (`figG2_data`–`figG8_data` in `.csv` + `.json`) and manuscript tables `Tables G1–G4` (`.csv` + `.json` + `.tex`).
- **Paper JANUS-I (`paper_janus_i/`)**:
  - `paper_janus_i/latex/main_JANUS_I.tex` & `paper_janus_i/latex/references_I.bib` — arXiv-ready LaTeX preprint & BibTeX project generated deterministically via `scripts/build_latex_projects.py`.
  - `paper_janus_i/manuscript_JANUS_I.md` — Pre-LaTeX Audit Revised (v2 + Step 7A `I-6D01`–`I-6D07`) English manuscript draft (*Directional Geometry of Feature Learning in Zero-Error Communication Channels: Generalization Transport, Selective Repair, and Lazy–Rich Accessibility Gaps*), incorporating all cross-audit resolutions `I-PL01`–`I-PL14` & `I-GEM-PL01` and Appendix C explicit proofs.
  - `paper_janus_i/claim_ledger_I_v2.md` — Revised Pre-LaTeX Cross-Audit Claim Ledger v2 (`I-PL01`–`I-PL14` delta register + updated `I-C01`–`I-C16`).
  - `paper_janus_i/audit_addendum_I1_I3.json` — Forensic code/JSON provenance verification and closed-form analytical proofs for Theorems I1 ($8\times 8$ SPD) and I3 ($4\times 4$ PSD).
  - `paper_janus_i/claim_ledger_I.md` — Historical v1 Frozen Claim Ledger (preserved unmodified at commit `b59ed58`).
  - `paper_janus_i/scripts/generate_figures_I.py` — Deterministic figure & table generator reading directly from saved Sprint 01–03 JSONs (zero hardcoded experimental numbers, zero `assert` statements).
  - `paper_janus_i/figures/` — `Figures I3–I7` exported simultaneously in `.pdf`, `.svg`, and `300 dpi` `.png`.
  - `paper_janus_i/tables/` — Backing plot datasets (`figI3_data`–`figI7_data` in `.csv` + `.json`) and manuscript tables `Tables I1–I3` (`.csv` + `.json` + `.tex`).
- **Automated LaTeX Build & arXiv Packaging (`scripts/` & `.github/workflows/`)**:
  - `.github/workflows/build_preprints.yml` — TeX Live CI workflow compiling `main_JANUS_G.pdf` and `main_JANUS_I.pdf` via `latexmk -pdf -bibtex`, enforcing zero LaTeX errors and zero undefined references/citations, and publishing compiled PDFs, `.log`/`.bbl` files, and flat arXiv `.tar.gz` bundles as GitHub Actions Artifacts.
  - `scripts/build_latex_projects.py` — Deterministic Markdown-to-LaTeX & BibTeX generator.
  - `scripts/package_arxiv_bundles.py` — Flat arXiv submission packager outputting `dist/JANUS_G_arxiv.tar.gz` and `dist/JANUS_I_arxiv.tar.gz`.
