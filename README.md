# VDL Mini-Challenge: Wie wichtig ist die Zeitschritt-Information bei Diffusionsmodellen?

Mini-Challenge im Modul *Vertiefung Deep Learning* (FHNW, HS26).

Ein DDPM (Ho et al. 2020) wird von Grund auf in PyTorch implementiert und auf
dem Datensatz Intel Image Classification trainiert (sechs Landschaftsklassen,
64 × 64). Die Baseline erhält den korrekten Diffusions-Zeitschritt. Ein zweites
Modell erhält beim Training und beim Sampling ein konstantes Timestep
Embedding. Alles andere bleibt gleich. Das vollständige Konzept steht in
[`konzept_mc.md`](konzept_mc.md).

## Stand

Die Arbeit ist in GitHub-Issues organisiert, nummeriert als `[C.NN]` nach
Checkpoint. Die Roadmap ist
[Issue #1](https://github.com/mannaluca02/vdl/issues/1).

## Setup

Vorausgesetzt ist Python 3.11 (`python3.11` im `PATH`).

```bash
bash scripts/setup.sh
source .venv/bin/activate
```

Das Script legt `.venv` an, installiert die gepinnten Versionen aus
`requirements.txt`, installiert das Paket im Editable-Modus und prüft, dass
`import vdl` auf diesen Checkout zeigt. Es kann jederzeit erneut laufen und
installiert nur neu, wenn sich `requirements.txt` oder `pyproject.toml`
geändert haben. `bash scripts/setup.sh --dry-run` zeigt die Schritte, ohne sie
auszuführen.

In einem Git-Worktree verlinkt das Script zusätzlich die nicht versionierten
lokalen Ordner (`data/`, `checkpoints/`, `wandb/`) aus dem Hauptcheckout.
Downloads und Checkpoints werden so geteilt. Jeder Worktree bekommt eine eigene
`.venv`.

Dieselben Schritte von Hand:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

`requirements.txt` pinnt die exakten Versionen. `pyproject.toml` nennt die
direkten Abhängigkeiten des Pakets.

## Daten

```bash
python -m vdl.data
```

Lädt Intel Image Classification von HuggingFace in der fixierten Revision nach
`data/raw/` (eine vorhandene Kopie dort wird wiederverwendet), schneidet die
Bilder quadratisch zu, verkleinert sie auf 64 × 64, entfernt Duplikate und legt
die Splits fest. Der Bild-Cache landet in `data/`, die versionierten Dateien
(Manifest mit den Splits, Kandidatenpaare der Duplikatsuche, Abbildungen) in
`results/data/`. Der Aufruf dauert rund eine halbe Minute und liefert bei
gleicher Konfiguration dieselben Dateien.

## Aufbau

| Pfad | Inhalt |
|---|---|
| `notebooks/vdl_mini_challenge.ipynb` | das Bericht-Notebook |
| `src/vdl/` | importierbares Paket: Daten, Diffusion, U-Net, Training, Evaluation |
| `configs/` | Konfigurationen der Läufe |
| `scripts/setup.sh` | Setup der Umgebung und der Worktrees |
| `results/` | kleine Resultatdateien, die das Notebook lädt |
| `references/` | Paper |
| `konzept_mc.md` | mit dem Coach abgestimmtes Konzept |

`data/`, `checkpoints/` und `wandb/` sind nicht versioniert. Grosse Artefakte
liegen in Weights & Biases.

## Literatur

- Ho, Jain & Abbeel (2020). *Denoising Diffusion Probabilistic Models*.
  [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Sun, Jiang, Zhao & He (2025). *Is Noise Conditioning Necessary for Denoising
  Generative Models?* [arXiv:2502.13129](https://arxiv.org/abs/2502.13129)
