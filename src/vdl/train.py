"""Training des DDPM nach Ho, Jain & Abbeel (2020), Algorithmus 1, mit Logging nach W&B.

``python -m vdl.train --config baseline --seed 0`` trainiert ein Modell mit
``configs/baseline.yaml`` und schreibt:

- ``results/<run>/config.json``: die aufgelöste Konfiguration
- ``results/<run>/history.csv``: eine Zeile alle ``logging.log_every`` Schritte
- ``checkpoints/<run>/last.pt``: vollständiger Zustand für die Fortsetzung
- ``checkpoints/<run>/final.pt``: Gewichte und EMA-Gewichte am Ende (für die Evaluation),
  Schlüssel ``step, model, ema, cfg, wandb_id``
- einen W&B-Run im Projekt ``vdl-mini-challenge`` mit Kurven, Bildrastern und Durchsatz

``<run>`` ist ``<config>_s<seed>``, sofern ``--run-name`` nichts anderes angibt.

Abbruch mit Ctrl-C beendet den laufenden Schritt, speichert ``last.pt`` und
nennt den Befehl zur Fortsetzung (``--resume``). Die Fortsetzung stellt Netz,
EMA, Optimizer, Lernraten-Plan, Datenreihenfolge und alle Zufallsgeneratoren
wieder her und kürzt ``history.csv`` auf den Stand des Checkpoints. W&B
verwirft dabei Schritte, die es schon kennt. Massgebend für das Notebook ist
darum ``history.csv``. Auf MPS ist die Fortsetzung nicht bitgenau, weil die
Kernels nicht garantiert deterministisch sind.

Der W&B-Modus folgt der Umgebungsvariable ``WANDB_MODE`` (``offline`` oder
``disabled`` zum Testen ohne Konto).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import shlex
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import wandb
from torch import Tensor, nn
from torchvision.utils import make_grid
from tqdm import tqdm

from vdl.config import flatten, read_config
from vdl.data import ImageDataset, to_uint8
from vdl.diffusion import DiffusionSchedule, linear_schedule, loss_simple, per_sample_mse, predict_eps, q_sample, sample
from vdl.report import CONFIG_FILE, HISTORY_COLUMNS, HISTORY_FILE, fmt_count, repo_root, results_dir
from vdl.unet import build_model, count_parameters

__all__ = ["main", "train"]

# Begründung: Entity fest im Code, weil die Standard-Entity des Kontos das
# Team „fhnw-cds1“ ist. So landen lokale und AWS-Läufe im selben Projekt.
WANDB_ENTITY = "mannaluca02-fachhochschule-nordwestschweiz-fhnw"
WANDB_PROJECT = "vdl-mini-challenge"
HISTORY_EXTRA_COLUMNS: tuple[str, ...] = ("val_loss_ema", "lr", "grad_norm", "sec_per_step")
# Begründung: Zeitschritte und Rauschen der Validierung sowie das Rauschen der
# Bildraster hängen nicht vom Seed des Laufs ab. So sehen alle Läufe (Seeds und
# Vergleichsmodell) dieselben Paare aus Bild, Zeitschritt und Rauschen.
VAL_SEED = 2020
SAMPLE_SEED = 2021


# --------------------------------------------------------------------------
# Hilfsfunktionen
# --------------------------------------------------------------------------


def pick_device(name: str | None) -> torch.device:
    """Gewähltes Gerät, sonst MPS, dann CUDA, dann CPU."""
    if name:
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _sync(device: torch.device) -> None:
    """Wartet auf das Gerät, damit die Zeitmessung die echte Rechenzeit erfasst."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def set_seeds(seed: int) -> None:
    """Setzt die Seeds von Python, NumPy und PyTorch (CPU, MPS und CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _rng_state(device: torch.device) -> dict[str, Any]:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    elif device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    # Ein Checkpoint von einem anderen Gerät (z. B. CUDA auf AWS) hat keinen
    # Zustand für dieses Gerät. Dann läuft dessen Generator ab dem Seed weiter.
    if device.type == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"].cpu())
    elif device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def lr_factor(n: int, warmup_steps: int) -> float:
    """Linearer Warm-up wie im offiziellen DDPM-Code: ``min(n / warmup_steps, 1)`` nach ``n`` Schritten."""
    return min(n / warmup_steps, 1.0) if warmup_steps > 0 else 1.0


@torch.no_grad()
def ema_update(ema: nn.Module, model: nn.Module, n: int, decay: float) -> None:
    """EMA-Schritt mit Warm-up ``min(decay, (1 + n) / (10 + n))``, ``n`` = bisherige Updates.

    Formel wie ``ExponentialMovingAverage(num_updates=n)`` in TensorFlow.
    """
    d = min(decay, (1 + n) / (10 + n))
    for e, p in zip(ema.parameters(), model.parameters(), strict=True):
        e.lerp_(p, 1.0 - d)
    for e, b in zip(ema.buffers(), model.buffers(), strict=True):
        e.copy_(b)


def _save(path: Path, state: dict[str, Any]) -> None:
    """Schreibt atomar: erst in eine temporäre Datei, dann umbenennen."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# Daten
# --------------------------------------------------------------------------


class BatchStream:
    """Zieht Batches in einer zufälligen Reihenfolge pro Epoche, ohne DataLoader.

    Die Reihenfolge kommt aus einem eigenen Generator. Sein Zustand zu Beginn
    der Epoche und die Position darin genügen, um nach einer Fortsetzung mit
    denselben Batches weiterzumachen. Der unvollständige letzte Batch einer
    Epoche entfällt.
    """

    def __init__(self, ds: ImageDataset, batch_size: int, seed: int) -> None:
        if len(ds) < batch_size:
            raise ValueError(f"Trainingssplit ({len(ds)} Bilder) kleiner als die Batchgrösse {batch_size}")
        self.ds, self.batch_size = ds, batch_size
        self.n_batches = len(ds) // batch_size
        self.gen = torch.Generator().manual_seed(seed)
        self._new_epoch()

    def _new_epoch(self) -> None:
        self.epoch_state = self.gen.get_state()
        self.perm = torch.randperm(len(self.ds), generator=self.gen)
        self.pos = 0

    def next(self) -> Tensor:
        if self.pos == self.n_batches:
            self._new_epoch()
        idx = self.perm[self.pos * self.batch_size : (self.pos + 1) * self.batch_size]
        self.pos += 1
        return torch.stack([self.ds[int(i)] for i in idx])

    def state_dict(self) -> dict[str, Any]:
        return {"epoch_state": self.epoch_state, "pos": self.pos}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.gen.set_state(state["epoch_state"].cpu())
        self._new_epoch()
        self.pos = state["pos"]


class FixedValidation:
    """Val-Loss auf festen Zeitschritten und festem Rauschen.

    Pro Val-Bild werden einmal ein Zeitschritt und ein Rauschen gezogen und bei
    jeder Auswertung wiederverwendet. Sonst schwankt der Val-Loss allein durch
    die Ziehung und ist zwischen zwei Auswertungen nicht vergleichbar.
    """

    def __init__(self, cfg: dict[str, Any], schedule: DiffusionSchedule, device: torch.device) -> None:
        ds = ImageDataset("val", cfg)
        x0 = torch.stack([ds[i] for i in range(len(ds))])
        gen = torch.Generator().manual_seed(VAL_SEED)
        t = torch.randint(0, schedule.T, (len(ds),), generator=gen)
        noise = torch.randn(x0.shape, generator=gen)
        self.x_t = q_sample(schedule.to("cpu"), x0, t, noise).to(device)
        self.t, self.noise = t.to(device), noise.to(device)
        self.batch_size = int(cfg["train"]["batch_size"])
        self.time_conditioning = cfg["diffusion"]["time_conditioning"]

    def __len__(self) -> int:
        return self.t.shape[0]

    @torch.no_grad()
    def loss(self, model: nn.Module) -> float:
        """Mittlerer MSE der Rauschvorhersage über alle Val-Bilder, im Eval-Modus."""
        was_training = model.training
        model.eval()
        total = torch.zeros((), device=self.t.device)
        for s in range(0, len(self), self.batch_size):
            e = s + self.batch_size
            eps_hat = predict_eps(model, self.x_t[s:e], self.t[s:e], self.time_conditioning)
            total += per_sample_mse(self.noise[s:e], eps_hat).sum()
        model.train(was_training)
        return total.item() / len(self)


@torch.no_grad()
def sample_grid(ema: nn.Module, cfg: dict[str, Any], schedule: DiffusionSchedule, device: torch.device) -> np.ndarray:
    """Bildraster aus dem EMA-Modell als ``uint8`` (``HWC``), bei jedem Aufruf mit demselben Rauschen (``SAMPLE_SEED``)."""
    n, size = int(cfg["logging"]["n_sample"]), int(cfg["data"]["image_size"])
    mode = cfg["diffusion"]["time_conditioning"]
    gen = torch.Generator().manual_seed(SAMPLE_SEED)
    imgs = sample(schedule, lambda x, t: predict_eps(ema, x, t, mode), (n, 3, size, size), device, generator=gen)
    # Begründung: wandb.Image skaliert nicht, es wandelt Gleitkommawerte nur
    # in ganze Zahlen um. Werte in [0, 1] werden so zu 0 und 1, das Raster ist
    # schwarz. Darum dieselbe Umrechnung nach uint8 wie in der Evaluation.
    x = torch.from_numpy(to_uint8(imgs)).permute(0, 3, 1, 2)
    return make_grid(x, nrow=8, padding=2, pad_value=255).permute(1, 2, 0).numpy()


# --------------------------------------------------------------------------
# History
# --------------------------------------------------------------------------


class History:
    """Schreibt ``history.csv`` Zeile für Zeile, bei Fortsetzung gekürzt auf den Checkpoint."""

    columns: tuple[str, ...] = HISTORY_COLUMNS + HISTORY_EXTRA_COLUMNS

    def __init__(self, path: Path, resume_step: int | None) -> None:
        rows: list[dict[str, str]] = []
        if resume_step is not None:
            if not path.is_file():
                raise FileNotFoundError(f"{path} fehlt, der Lauf lässt sich nicht fortsetzen")
            with path.open(newline="", encoding="utf-8") as fh:
                rows = [r for r in csv.DictReader(fh) if int(r["step"]) <= resume_step]
        path.parent.mkdir(parents=True, exist_ok=True)
        # Begründung: Die gekürzte Datei zuerst vollständig daneben schreiben und
        # dann ersetzen. Ein Absturz dazwischen lässt die alte Datei intakt.
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.columns)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
        self.fh = path.open("a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.fh, fieldnames=self.columns)

    def write(self, row: dict[str, Any]) -> None:
        self.writer.writerow({c: row.get(c, "") for c in self.columns})
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


class _StopRequest:
    """Ctrl-C setzt ein Flag, der laufende Schritt wird noch fertig gerechnet.

    Ein zweites Ctrl-C bricht sofort ab.
    """

    def __init__(self) -> None:
        self.requested = False
        self._previous = signal.signal(signal.SIGINT, self._handle)

    def _handle(self, *_: Any) -> None:
        self.requested = True
        signal.signal(signal.SIGINT, self._previous)
        tqdm.write("Abbruch angefordert, speichere nach diesem Schritt. Nochmals Ctrl-C bricht sofort ab.")

    def restore(self) -> None:
        signal.signal(signal.SIGINT, self._previous)


def _check_intervals(cfg: dict[str, Any]) -> None:
    log = cfg["logging"]
    if any(int(log[k]) < 1 for k in ("log_every", "val_every", "ckpt_every", "sample_every", "n_sample")):
        raise ValueError(f"Alle Werte in „logging“ müssen mindestens 1 sein: {log}")
    for key in ("val_every", "ckpt_every", "sample_every"):
        if int(log[key]) % int(log["log_every"]):
            raise ValueError(
                f"logging.{key} ({log[key]}) muss ein Vielfaches von logging.log_every ({log['log_every']}) sein"
            )


def _resume_command() -> str:
    args = sys.argv[1:] + ([] if "--resume" in sys.argv else ["--resume"])
    return "python -m vdl.train " + shlex.join(args)


def train(
    config: str = "baseline",
    seed: int | None = None,
    steps: int | None = None,
    run_name: str | None = None,
    resume: bool = False,
    device_name: str | None = None,
) -> bool:
    """Trainiert einen Lauf. Gibt ``True`` zurück, wenn alle Schritte fertig sind, ``False`` nach Abbruch."""
    cfg = read_config(config)
    if seed is not None:
        cfg["seed"] = seed
    if steps is not None:
        cfg["train"]["steps"] = steps
    if "logging" not in cfg:
        raise ValueError(f"configs/{config}.yaml braucht den Abschnitt „logging“")
    _check_intervals(cfg)
    run = run_name or f"{config}_s{cfg['seed']}"
    device = pick_device(device_name)

    run_dir, ckpt_dir = results_dir() / run, repo_root() / "checkpoints" / run
    last_path = ckpt_dir / "last.pt"
    if resume and not last_path.is_file():
        raise FileNotFoundError(f"Kein Checkpoint zum Fortsetzen: {last_path}")
    if not resume and (last_path.is_file() or (run_dir / HISTORY_FILE).is_file()):
        raise FileExistsError(
            f"Lauf „{run}“ existiert schon ({run_dir} oder {ckpt_dir}). "
            "Mit --resume fortsetzen oder die Verzeichnisse löschen."
        )

    # Begründung: Erst den Checkpoint lesen und die Config vergleichen, damit
    # eine Fortsetzung nicht unbemerkt mit geänderten Werten weiterläuft.
    # weights_only=False, weil der Checkpoint auch Zufallszustände von Python
    # und NumPy enthält. Er stammt immer aus diesem Skript.
    ckpt = torch.load(last_path, map_location=device, weights_only=False) if resume else None
    if ckpt is not None:
        now = flatten(cfg)
        changed = {k: (v, now.get(k)) for k, v in flatten(ckpt["cfg"]).items() if now.get(k) != v}
        changed |= {k: (None, v) for k, v in now.items() if k not in flatten(ckpt["cfg"])}
        if changed:
            raise ValueError(f"Config weicht vom Checkpoint ab (Checkpoint, jetzt): {changed}")

    set_seeds(int(cfg["seed"]))
    tr, log = cfg["train"], cfg["logging"]
    total_steps, batch_size = int(tr["steps"]), int(tr["batch_size"])
    model = build_model(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(tr["lr"]))
    warmup = int(tr["lr_warmup_steps"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: lr_factor(n, warmup))
    d = cfg["diffusion"]
    schedule = linear_schedule(int(d["T"]), float(d["beta_start"]), float(d["beta_end"]), d["variance"]).to(device)
    time_conditioning = d["time_conditioning"]

    train_ds = ImageDataset("train", cfg)
    batches = BatchStream(train_ds, batch_size, int(cfg["seed"]))
    validation = FixedValidation(cfg, schedule, device)
    n_train, n_params = len(train_ds), count_parameters(model)

    step, wandb_id = 0, None
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        batches.load_state_dict(ckpt["batches"])
        _set_rng_state(ckpt["rng"], device)
        step, wandb_id = int(ckpt["step"]), ckpt["wandb_id"]
        del ckpt
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / CONFIG_FILE).write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    history = History(run_dir / HISTORY_FILE, step if resume else None)
    wb = wandb.init(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=run,
        group=config,
        tags=[config, f"tc-{time_conditioning}", device.type],
        config={**cfg, "config_name": config, "device": device.type, "n_train": n_train, "n_params": n_params},
        dir=str(repo_root()),
        id=wandb_id,
        resume="allow" if wandb_id else None,
    )

    def save_last() -> None:
        _save(
            last_path,
            {
                "step": step,
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "batches": batches.state_dict(),
                "rng": _rng_state(device),
                "wandb_id": wb.id,
                "cfg": cfg,
            },
        )

    def validate(row: dict[str, Any]) -> None:
        row["val_loss"], row["val_loss_ema"] = validation.loss(model), validation.loss(ema)
        tqdm.write(f"Schritt {step}: Val-Loss {row['val_loss']:.4f}, EMA {row['val_loss_ema']:.4f}")

    tqdm.write(
        f"Lauf „{run}“ auf {device.type}: {fmt_count(n_params)} Parameter, {fmt_count(n_train)} Trainingsbilder, "
        f"{fmt_count(len(validation))} Val-Bilder, Schritte {step} bis {total_steps}"
    )
    if step == 0:
        row: dict[str, Any] = {"step": 0, "epoch": 0.0}
        validate(row)
        history.write(row)
        wb.log({"val/loss": row["val_loss"], "val/loss_ema": row["val_loss_ema"]}, step=0)

    stop = _StopRequest()
    model.train()
    loss_sum = torch.zeros((), device=device)
    grad_norm_sum = torch.zeros((), device=device)
    n_acc = 0
    _sync(device)
    t_start = time.perf_counter()
    bar = tqdm(total=total_steps, initial=step, unit="Schritt", dynamic_ncols=True)
    try:
        while step < total_steps and not stop.requested:
            x0 = batches.next().to(device)
            loss = loss_simple(model, schedule, x0, time_conditioning)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), float(tr["grad_clip"]))
            lr_now = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            ema_update(ema, model, step, float(tr["ema_decay"]))
            step += 1
            bar.update(1)
            # Begründung: Die Summen bleiben auf dem Gerät. Ein .item() pro
            # Schritt würde jedes Mal auf die GPU warten.
            loss_sum += loss.detach()
            grad_norm_sum += grad_norm.detach()
            n_acc += 1

            if step % int(log["log_every"]) and step != total_steps:
                continue
            _sync(device)
            sec_per_step = (time.perf_counter() - t_start) / n_acc
            train_loss = loss_sum.item() / n_acc
            if not math.isfinite(train_loss):
                raise FloatingPointError(f"Trainings-Loss ist {train_loss} bei Schritt {step}, das Training divergiert")
            row = {
                "step": step,
                "epoch": step * batch_size / n_train,
                "train_loss": train_loss,
                "lr": lr_now,
                "grad_norm": grad_norm_sum.item() / n_acc,
                "sec_per_step": sec_per_step,
            }
            metrics: dict[str, Any] = {
                "train/loss": train_loss,
                "train/epoch": row["epoch"],
                "train/lr": lr_now,
                "train/grad_norm": row["grad_norm"],
                "perf/sec_per_step": sec_per_step,
            }
            if step % int(log["val_every"]) == 0 or step == total_steps:
                validate(row)
                metrics |= {"val/loss": row["val_loss"], "val/loss_ema": row["val_loss_ema"]}
            if step % int(log["sample_every"]) == 0 or step == total_steps:
                grid = sample_grid(ema, cfg, schedule, device)
                metrics["samples/grid"] = wandb.Image(grid, caption=f"EMA, Schritt {step}")
            history.write(row)
            wb.log(metrics, step=step)
            bar.set_postfix(loss=f"{train_loss:.4f}", s_pro_schritt=f"{sec_per_step:.2f}")
            if step % int(log["ckpt_every"]) == 0:
                save_last()
            loss_sum.zero_()
            grad_norm_sum.zero_()
            n_acc = 0
            # Validierung, Sampling und Speichern zählen nicht zum Durchsatz.
            _sync(device)
            t_start = time.perf_counter()
    except BaseException:
        history.close()
        raise
    finally:
        bar.close()
        stop.restore()

    # Begründung: Ein angefangenes Log-Intervall geht beim Abbruch verloren.
    # Die erste Zeile nach der Fortsetzung mittelt nur über die Schritte danach.
    # Ist der Loss seit dem letzten Log nicht endlich, bleibt der letzte gute
    # Checkpoint stehen, statt mit divergierten Gewichten überschrieben zu werden.
    history.close()
    if not torch.isfinite(loss_sum).item():
        wb.finish(exit_code=1)
        raise FloatingPointError(f"Trainings-Loss nicht endlich vor Schritt {step}, last.pt bleibt unverändert")
    save_last()
    if step < total_steps:
        wb.finish(exit_code=1)
        print(f"Abgebrochen bei Schritt {step}. Fortsetzen mit:\n  {_resume_command()}")
        return False
    # Die W&B-ID erlaubt der Evaluation, Modell und Samples an diesen Run zu hängen.
    _save(
        ckpt_dir / "final.pt",
        {"step": step, "model": model.state_dict(), "ema": ema.state_dict(), "cfg": cfg, "wandb_id": wb.id},
    )
    wb.finish()
    print(f"Fertig: {run_dir / HISTORY_FILE}, {ckpt_dir / 'final.pt'}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="DDPM trainieren, Logging nach W&B und results/<run>/.")
    parser.add_argument("--config", default="baseline", help="Name der Konfiguration in configs/")
    parser.add_argument("--seed", type=int, help="überschreibt „seed“ aus der Konfiguration")
    parser.add_argument("--steps", type=int, help="überschreibt „train.steps“, z. B. für einen Kurzlauf")
    parser.add_argument("--run-name", help="Name des Laufs, Standard <config>_s<seed>")
    parser.add_argument("--resume", action="store_true", help="aus checkpoints/<run>/last.pt fortsetzen")
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), help="Standard: mps, sonst cuda, sonst cpu")
    args = parser.parse_args()
    done = train(args.config, args.seed, args.steps, args.run_name, args.resume, args.device)
    sys.exit(0 if done else 1)


if __name__ == "__main__":
    main()
