# vdl · Vertiefung Deep Learning (FHNW, HS26)

Module workspace for the VDL mini-challenge. Coach: Martin Melchior.

## Topic

DDPM (Ho et al. 2020): how important is the timestep information for the
noise prediction? Agreed with the coach. Full concept in `konzept_mc.md`.

## Language

Everything a person reads is written in German. Only the code itself is
English. This rule overrides any general default that comments or docstrings
are written in English.

- **German:** notebook prose, findings and conclusions (`### Fazit`), code
  comments, docstrings, plot titles, axis labels and legends, printed output,
  error messages, issues and pull request descriptions.
- **English:** identifiers (variables, functions, classes, modules), file and
  folder names, config keys, W&B run names and metric keys, commit messages.
- German follows Swiss spelling: umlauts ä, ö, ü, always `ss` and never `ß`,
  no dash as a thought dash, quotation marks „…“.
- Established technical terms keep their usual form (Timestep Embedding, Loss,
  Sampling, U-Net, Checkpoint).
- `CLAUDE.md` itself stays English, because it is an instruction file for
  agents.

Example:

```python
def q_sample(schedule, x0, t, noise):
    """Vorwärtsprozess in geschlossener Form (Ho et al. 2020, Gl. 4)."""
    # Begründung: Die Konstanten werden pro Bild ausgewählt und auf
    # (B, 1, 1, 1) gebracht, damit sie mit dem Bildtensor multiplizierbar sind.
    sqrt_alpha_bar = _extract(schedule.sqrt_alpha_bars, t, x0.shape)
    ...
```

## How the work is organised

- GitHub issues in `mannaluca02/vdl`, titled `[C.NN] …`. `C` is the checkpoint
  (1 baseline, 2 experiments, 3 final submission, 4 presentation and defence),
  `NN` the order. Issue #1 `[0.00]` is the roadmap and lists every placeholder
  that cannot be defined yet (label `needs-results`).
- The issues are the plan, there is no separate planning document. Before
  planning an issue, read it with `gh issue view <n>`, then the issues listed
  under „Abhängigkeiten“ and the later issues of the same milestone that use
  its output (`gh issue list --milestone "CP1 Baseline and System Understanding"`).
  File names, formats and interfaces must match what those issues expect. If
  two issues contradict each other, raise it instead of choosing silently.
- Keep it small. This is a mini-challenge: no extra documentation folders, no
  abstractions or options that no issue asks for.
- One branch and one pull request per issue. The PR body contains
  `Closes #<n>` so that merging closes the issue. Issues are written in
  German, commits in English.
- Every pull request updates `AI_USAGE.md`: one row for the issue in the
  per-issue table, and every value or decision the AI proposed goes into the
  values table with who proposed it and how Luca checked it.
- No test suite. Correctness is shown by three checks that are visible in the
  notebook (`src/vdl/checks.py`, `results/checks.json`).
- Python lives in `.venv` (Python 3.11), one per checkout.
  `bash scripts/setup.sh` builds it from `requirements.txt`, installs the
  package in editable mode and checks that `import vdl` resolves to this
  checkout's `src/`. In a worktree it also links the gitignored local material
  from the main checkout (`.idea`, `data`, `checkpoints`, `wandb`, private
  files). The script is idempotent, `--dry-run` shows what it would do. Orca
  runs it as the repo setup hook for new worktrees.
- Never share or copy a `.venv` between worktrees: the editable install points
  at one checkout's `src/`, so a worktree would import main's code.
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
- `scripts/setup.sh`: environment and worktree setup
- `data/`, `checkpoints/`, `wandb/`: gitignored, in a worktree symlinks to the
  main checkout. Large artefacts go to W&B
- `references/`: papers (`ddpm_ho2020.pdf`)
- `.idea/`: local, gitignored snapshot of the Spaces module (portrait, materials, tasks, posts,
  calendar), see `.idea/README.md` for the extraction log
- `.idea/assets/`: module PDFs and the shapes1d notebook
- `.idea/raw/`: raw Inertia payloads, reuse before pulling Spaces again

## Notebook conventions

The notebook follows the format of the earlier DEL mini-challenge: Quarto
front matter, German prose in Swiss spelling, English code, `Schritt N` for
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
