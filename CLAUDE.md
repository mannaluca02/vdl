# vdl · Vertiefung Deep Learning (FHNW, HS26)

Module workspace for the VDL mini-challenge. Coach: Martin Melchior.

## Topic

DDPM (Ho et al. 2020): how important is the timestep information for the
noise prediction? Agreed with the coach. Full concept in `konzept_mc.md`.

## How the work is organised

- GitHub issues in `mannaluca02/vdl`, titled `[C.NN] …`. `C` is the checkpoint
  (1 baseline, 2 experiments, 3 final submission, 4 presentation and defence),
  `NN` the order. Issue #1 `[0.00]` is the roadmap and lists every placeholder
  that cannot be defined yet (label `needs-results`).
- One branch and one pull request per issue (`cp1/1.04-short-name`), the PR
  closes the issue. Issues are written in German, branches and commits in
  English.
- No test suite. Correctness is shown by four checks that are visible in the
  notebook (`src/vdl/checks.py`, `results/checks.json`).
- Python lives in `.venv` (Python 3.11). Install with
  `pip install -r requirements.txt && pip install -e . --no-deps`.
- Render the report with the `.venv` activated (or `QUARTO_PYTHON=.venv/bin/python`):
  `quarto render notebooks/vdl_mini_challenge.ipynb`. Without it Quarto picks
  the system Python 3.15, which has no Jupyter; `--execute` then fails.
- Result files and their format: `results/README.md` (contract defined in #3,
  loaders in `src/vdl/report.py`). The R-rules below are internal: never
  reference them (R1 to R9) in code, docstrings or the notebook.
- Tracking: Weights & Biases, project `vdl-mini-challenge`.

## Layout

- `konzept_mc.md`: agreed mini-challenge concept (question, data, experiment,
  evaluation, resources)
- `notebooks/vdl_mini_challenge.ipynb`: the single report notebook
- `src/vdl/`: importable package (data, diffusion, unet, train, evaluate,
  checks, report, config). The notebook imports from here, it does not
  duplicate code
- `configs/`: run configurations (`baseline.yaml`)
- `results/<run>/`: small result files that the notebook loads, tracked in git
- `data/`, `checkpoints/`, `wandb/`: gitignored. Large artefacts go to W&B
- `references/`: papers (`ddpm_ho2020.pdf`)
- `.idea/`: local, gitignored snapshot of the Spaces module (portrait, materials, tasks, posts,
  calendar), see `.idea/README.md` for the extraction log
- `.idea/assets/`: module PDFs and the shapes1d notebook
- `.idea/raw/`: raw Inertia payloads, reuse before pulling Spaces again

## Notebook conventions

The notebook follows the format of the earlier DEL mini-challenge: Quarto
front matter, German prose in Swiss spelling, English code (identifiers,
function and variable names), but German comments, docstrings, error and
warning messages and plot labels in `src/vdl/` and the notebook, `Schritt N` for
the first stage, and per hypothesis the labels `**Hypothesen:**`,
`**Begründung:**`, `**Kursreferenz:**`, then `### Experiment` and `### Fazit`.
Nine rules apply to every section and every pull request:

- **R1 Conclusion at the result.** Every section ends with `### Fazit`
  (`**Ergebnis**`, `**Einordnung**`, `**Unsicherheit**`) directly below its
  result, never only at the end of the notebook.
- **R2 Learning curves inline.** Curves are Matplotlib figures built from
  `results/*/history.csv`, with the discussion directly below. W&B is linked,
  not embedded as the only source.
- **R3 Uncertainty everywhere.** Every comparison reports mean ± spread over
  seeds and the spread within a run.
- **R4 No hand-typed numbers.** Tables and sentences that contain numbers are
  generated from the result files.
- **R5 Significant digits.** `fmt_pm()` rounds every number to its
  uncertainty by the PDG rule (details in its docstring, not in the
  notebook). Numbers without uncertainty use `fmt_sig()`, exact counts
  `fmt_count()`. The slides use the same functions.
- **R6 Metric justification.** The choice of metric is justified in the
  notebook, self-contained.
- **R7 No distortion.** Images are centre-cropped to a square, then resized,
  cached once. Augmentation is justified.
- **R8 Clean artefact.** Everything the notebook loads is tracked in git. No
  training logs in cell outputs, notebook size within budget.
- **R9 Justified decisions.** Every architecture and training decision has a
  `**Begründung:**`, with a source or an explicit deviation from the paper.

## Authoritative task description

`.idea/assets/SGDS_VDL_Mini_Challenge_HS26.pdf`. `SGDS_VDL_MC_engl.pdf` is the
older 2024 variant. Its grading weights (Baseline 10%, Experiments 20%,
Final 25%, Presentation 10%, Defence 35%) conflict with the Spaces portrait
(MC 50% + oral exam 50%); not yet clarified with the coach.
