# VDL Mini-Challenge: how important is the timestep information in diffusion models?

Mini-challenge for the module *Vertiefung Deep Learning* (FHNW, HS26).

A DDPM (Ho et al. 2020) is implemented from scratch in PyTorch and trained on
the Intel Image Classification dataset (six landscape classes, 64 × 64). The
baseline receives the correct diffusion timestep. A second model receives a
constant timestep embedding during training and sampling. Everything else
stays equal. The full concept is in [`konzept_mc.md`](konzept_mc.md).

## Status

Work is organised in GitHub issues, numbered `[C.NN]` by checkpoint. The
roadmap is [issue #1](https://github.com/mannaluca02/vdl/issues/1).

## Setup

Python 3.11 is required (`python3.11` on the `PATH`).

```bash
bash scripts/setup.sh
source .venv/bin/activate
```

The script creates `.venv`, installs the pinned versions from
`requirements.txt`, installs the package in editable mode and checks that
`import vdl` resolves to this checkout. It can be run again at any time and
only reinstalls when `requirements.txt` or `pyproject.toml` changed.
`bash scripts/setup.sh --dry-run` prints the steps without executing them.

In a git worktree the script additionally links the untracked local folders
(`data/`, `checkpoints/`, `wandb/`) from the main checkout, so downloads and
checkpoints are shared. Each worktree gets its own `.venv`.

The same steps by hand:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

`requirements.txt` pins the exact versions. `pyproject.toml` lists the direct
dependencies of the package.

## Layout

| Path | Content |
|---|---|
| `notebooks/vdl_mini_challenge.ipynb` | the report notebook (German) |
| `src/vdl/` | importable package: data, diffusion, U-Net, training, evaluation |
| `configs/` | run configurations |
| `scripts/setup.sh` | environment and worktree setup |
| `results/` | small result files that the notebook loads |
| `references/` | papers |
| `konzept_mc.md` | concept agreed with the coach |

`data/`, `checkpoints/` and `wandb/` are not tracked. Large artefacts are
stored in Weights & Biases.

## References

- Ho, Jain & Abbeel (2020). *Denoising Diffusion Probabilistic Models*.
  [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Sun, Jiang, Zhao & He (2025). *Is Noise Conditioning Necessary for Denoising
  Generative Models?* [arXiv:2502.13129](https://arxiv.org/abs/2502.13129)
