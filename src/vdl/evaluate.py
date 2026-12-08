"""Evaluation eines trainierten Laufs: KID der erzeugten Bilder und MSE der Rauschvorhersage pro Zeitschritt.

``python -m vdl.evaluate --run baseline_s0`` liest ``checkpoints/<run>/final.pt``
(EMA-Gewichte) und schreibt:

- ``results/<run>/metrics.json``: KID gegen das Testset mit Streuung, die
  Bezugspunkte und die Sampling-Laufzeit
- ``results/<run>/mse_per_t.csv``: MSE der Rauschvorhersage pro Zeitschritt
  auf festen Val-Bildern mit festem Rauschen
- ``results/<run>/grid.png``: die ersten 64 erzeugten Bilder, nicht ausgewählt
- ``results/<run>/colors.csv``: mittlere Farbe pro erzeugtem Bild und Kanal

Danach hängt :func:`upload_wandb` Modell und erzeugte Bilder als Artefakte
und die KID als Summary an den W&B-Run des Trainings.

Entscheid aus #4: Die Bildqualität wird nur mit der Kernel Inception Distance
(KID, Bińkowski et al. 2018) gemessen, kein FID. Die Begründung steht im
Notebook, Schritt 1.

Zwischenergebnisse werden gecacht, damit sich die Metrik ohne neues Sampling
neu berechnen lässt (nicht versioniert):

- ``checkpoints/<run>/samples_n<N>.npz``: erzeugte Bilder (``uint8``), ihre
  Inception-Merkmale und die Sampling-Laufzeit
- ``data/inception_{test,train_ref,noise}.npy``: Merkmale der Bezugsmengen,
  unabhängig vom Lauf

Die Datei löschen, um eine Stufe neu zu berechnen.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import wandb
from PIL import Image
from torch import nn
from torchvision.utils import make_grid
from tqdm import tqdm

from vdl.data import load_split, to_model, to_uint8
from vdl.diffusion import DiffusionSchedule, linear_schedule, per_sample_mse, predict_eps, q_sample, sample
from vdl.report import COLOR_COLUMNS, COLORS_FILE, GRID_FILE, METRICS_FILE, MSE_FILE, fmt_count, repo_root, results_dir
from vdl.train import WANDB_ENTITY, WANDB_PROJECT, pick_device
from vdl.unet import build_model

__all__ = ["evaluate", "generate", "image_colors", "inception_features", "kid", "load_ema", "main", "mse_per_t", "upload_wandb"]

# Erzeugte Bilder pro Modell und Seed. Gleich gross sind die Stichprobe aus dem
# Train-Split für den Bezugspunkt Real gegen Real und die Rauschbilder.
N_GENERATED = 1000

# Streuung der KID innerhalb eines Laufs: KID auf KID_SUBSETS zufälligen
# Teilmengen mit je KID_SUBSET_SIZE erzeugten und echten Bildern. Die
# Teilmengen müssen kleiner als N_GENERATED sein, sonst bestünde jede
# Teilmenge aus denselben erzeugten Bildern.
KID_SUBSET_SIZE = 500
KID_SUBSETS = 100

# Zahl der Merkmale pro Bild: Ausgabe der letzten Pooling-Schicht von
# Inception-v3, auf der KID und FID üblicherweise berechnet werden.
INCEPTION_DIM = 2048
# Begründung: Gewichte „inception-v3-compat“ aus torch-fidelity, das sind die
# Inception-Gewichte, die auch die Referenzimplementierungen von FID und KID
# verwenden. Eingabe sind uint8-Bilder beliebiger Grösse, die Skalierung auf
# 299 × 299 Pixel macht torch-fidelity. Echte und erzeugte Bilder laufen so
# durch denselben Pfad.
INCEPTION_WEIGHTS = "inception-v3-compat"

# MSE pro Zeitschritt: jeder MSE_T_STEP-te Zeitschritt auf MSE_N_IMAGES festen
# Val-Bildern, pro Bild ein festes Rauschen für alle Zeitschritte.
MSE_T_STEP = 10
MSE_N_IMAGES = 512

# Begründung: Alle Seeds sind fest und hängen nicht vom Seed des Laufs ab.
# Jeder Lauf (Seeds und Vergleichsmodell) startet das Sampling mit demselben
# Rauschen und wird auf denselben Teilmengen, Val-Bildern und Rauschbildern
# ausgewertet. Unterschiede kommen so nur vom Modell.
EVAL_SEED = 2022
REF_SEED = 2023
KID_SEED = 2024
MSE_SEED = 2025

EVAL_BATCH = 125
FEATURE_BATCH = 100
GRID_N = 64

# Schlüssel der KID-Werte in metrics.json, je mit Streuung ``<schlüssel>_std``.
KID_KEYS = ("kid", "kid_train", "kid_real", "kid_noise")

if KID_SUBSET_SIZE >= N_GENERATED:
    raise ValueError("KID_SUBSET_SIZE muss kleiner als N_GENERATED sein")


# --------------------------------------------------------------------------
# Modell und Sampling
# --------------------------------------------------------------------------


def load_ema(run: str, device: torch.device) -> tuple[nn.Module, dict[str, Any], int]:
    """Lädt das EMA-Modell aus ``checkpoints/<run>/final.pt`` im Eval-Modus.

    Gibt Modell, Konfiguration des Laufs und Trainingsschritt zurück.

    Raises:
        FileNotFoundError: wenn der Lauf noch kein ``final.pt`` hat.
    """
    path = repo_root() / "checkpoints" / run / "final.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Kein fertiger Checkpoint: {path}. Erst `python -m vdl.train` zu Ende laufen lassen.")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["cfg"]
    # Begründung: Sampling mit den EMA-Gewichten wie bei Ho et al. (2020), Anhang B.
    model = build_model(cfg)
    model.load_state_dict(ckpt["ema"])
    return model.to(device).eval().requires_grad_(False), cfg, int(ckpt["step"])


def _schedule(cfg: dict[str, Any]) -> DiffusionSchedule:
    d = cfg["diffusion"]
    return linear_schedule(int(d["T"]), float(d["beta_start"]), float(d["beta_end"]), d["variance"])


@torch.no_grad()
def generate(model: nn.Module, cfg: dict[str, Any], n: int, device: torch.device) -> tuple[np.ndarray, float]:
    """Erzeugt ``n`` Bilder nach Algorithmus 2 als ``uint8`` (``NHWC``) und misst die Laufzeit in Sekunden.

    Das Startrauschen kommt aus einem CPU-Generator mit ``EVAL_SEED``. Bei
    gleicher Batchgrösse erhält Bild ``i`` darum in jedem Lauf dasselbe
    Rauschen.
    """
    size, mode = int(cfg["data"]["image_size"]), cfg["diffusion"]["time_conditioning"]
    schedule = _schedule(cfg).to(device)
    gen = torch.Generator().manual_seed(EVAL_SEED)
    batches = []
    start = time.perf_counter()
    for s in tqdm(range(0, n, EVAL_BATCH), desc="Sampling (Batches)"):
        b = min(EVAL_BATCH, n - s)
        x = sample(schedule, lambda x, t: predict_eps(model, x, t, mode), (b, 3, size, size), device, generator=gen)
        # to_uint8 kopiert auf die CPU und wartet damit auf das Gerät.
        batches.append(to_uint8(x))
    return np.concatenate(batches), time.perf_counter() - start


# --------------------------------------------------------------------------
# Inception-Merkmale und KID
# --------------------------------------------------------------------------


@cache
def _extractor() -> nn.Module:
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

    return FeatureExtractorInceptionV3(INCEPTION_WEIGHTS, [str(INCEPTION_DIM)]).eval()


@torch.no_grad()
def inception_features(images: np.ndarray) -> np.ndarray:
    """Inception-Merkmale ``(N, INCEPTION_DIM)`` in ``float64`` für ``uint8``-Bilder ``(N, H, W, 3)``.

    Einziger Vorverarbeitungspfad für echte, erzeugte und Rauschbilder.
    """
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"erwartet uint8 (N, H, W, 3), erhalten: {images.dtype} {images.shape}")
    # Begründung: Inception läuft auf der CPU in float32 wie in den
    # Referenzimplementierungen. MPS kennt kein float64, und float64 zählt erst
    # in den Kernel-Summen der KID, nicht im Netz.
    extractor = _extractor()
    out = []
    for s in tqdm(range(0, len(images), FEATURE_BATCH), desc="Inception-Merkmale", leave=False):
        x = torch.from_numpy(images[s : s + FEATURE_BATCH]).permute(0, 3, 1, 2).contiguous()
        out.append(extractor(x)[0].double().numpy())
    return np.concatenate(out)


def _mmd2_unbiased(x: np.ndarray, y: np.ndarray) -> float:
    """Erwartungstreue MMD² mit kubischem Polynomkernel ``k(x, y) = (xᵀy / d + 1)³`` (Bińkowski et al. 2018)."""
    m, n, d = len(x), len(y), x.shape[1]
    k_xx = (x @ x.T / d + 1.0) ** 3
    k_yy = (y @ y.T / d + 1.0) ** 3
    k_xy = (x @ y.T / d + 1.0) ** 3
    # Selbstvergleiche (Diagonale) fallen weg, deshalb m(m-1) und n(n-1).
    return float(
        (k_xx.sum() - np.trace(k_xx)) / (m * (m - 1))
        + (k_yy.sum() - np.trace(k_yy)) / (n * (n - 1))
        - 2.0 * k_xy.mean()
    )


def kid(
    x: np.ndarray,
    y: np.ndarray,
    subset_size: int = KID_SUBSET_SIZE,
    n_subsets: int = KID_SUBSETS,
    seed: int = KID_SEED,
) -> tuple[float, float]:
    """KID als Mittelwert und Standardabweichung über ``n_subsets`` zufällige Teilmengen, in ``float64``.

    Jede Teilmenge zieht ``subset_size`` Zeilen aus ``x`` und aus ``y`` ohne
    Zurücklegen (Bińkowski et al. 2018, Abschnitt 5).
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if subset_size > min(len(x), len(y)):
        raise ValueError(f"Teilmenge {subset_size} grösser als die Mengen ({len(x)}, {len(y)})")
    # Begründung: Ziehung und Standardabweichung wie in torch-fidelity
    # (RandomState, np.std). Mit gleichem Seed sind die Werte direkt
    # mit der Bibliothek vergleichbar.
    rng = np.random.RandomState(seed)
    values = np.empty(n_subsets)
    for i in range(n_subsets):
        a = x[rng.choice(len(x), subset_size, replace=False)]
        b = y[rng.choice(len(y), subset_size, replace=False)]
        values[i] = _mmd2_unbiased(a, b)
    return float(values.mean()), float(values.std())


def _cached_features(name: str, n: int, make_images: Callable[[], np.ndarray]) -> np.ndarray:
    """Merkmale einer Bezugsmenge aus ``data/inception_<name>.npy``, sonst berechnen und speichern."""
    path = repo_root() / "data" / f"inception_{name}.npy"
    if path.is_file():
        features = np.load(path)
        if features.shape == (n, INCEPTION_DIM):
            return features
    print(f"Berechne Inception-Merkmale „{name}“ ({fmt_count(n)} Bilder)")
    features = inception_features(make_images())
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, features)
    return features


def _train_reference(size: int) -> np.ndarray:
    images, _ = load_split("train", size)
    idx = np.random.default_rng(REF_SEED).choice(len(images), N_GENERATED, replace=False)
    return images[np.sort(idx)]


def _noise_reference(size: int) -> np.ndarray:
    # Reines Rauschen N(0, I) läuft durch dieselbe Umrechnung wie erzeugte Bilder.
    gen = torch.Generator().manual_seed(REF_SEED)
    return to_uint8(torch.randn((N_GENERATED, 3, size, size), generator=gen))


# --------------------------------------------------------------------------
# MSE pro Zeitschritt
# --------------------------------------------------------------------------


@torch.no_grad()
def mse_per_t(model: nn.Module, cfg: dict[str, Any], device: torch.device) -> pd.DataFrame:
    """MSE der Rauschvorhersage für ``t = 0, MSE_T_STEP, ...`` auf festen Val-Bildern.

    Spalten ``t, mse, mse_se``. ``t`` ist der 0-basierte Index wie in
    :mod:`vdl.diffusion`, ``mse_se`` der Standardfehler über die Bilder.
    """
    size, mode = int(cfg["data"]["image_size"]), cfg["diffusion"]["time_conditioning"]
    images, _ = load_split("val", size)
    idx = np.sort(np.random.default_rng(MSE_SEED).choice(len(images), MSE_N_IMAGES, replace=False))
    x0 = to_model(images[idx])
    noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(MSE_SEED))
    x0, noise = x0.to(device), noise.to(device)
    schedule = _schedule(cfg).to(device)

    rows = []
    for t_val in tqdm(range(0, schedule.T, MSE_T_STEP), desc="MSE pro Zeitschritt"):
        per_image = []
        for s in range(0, MSE_N_IMAGES, EVAL_BATCH):
            x0_b, noise_b = x0[s : s + EVAL_BATCH], noise[s : s + EVAL_BATCH]
            t = torch.full((x0_b.shape[0],), t_val, device=device, dtype=torch.long)
            eps_hat = predict_eps(model, q_sample(schedule, x0_b, t, noise_b), t, mode)
            per_image.append(per_sample_mse(noise_b, eps_hat).cpu())
        # MPS kennt kein float64, darum erst auf der CPU umwandeln.
        mse = torch.cat(per_image).double().numpy()
        rows.append({"t": t_val, "mse": mse.mean(), "mse_se": mse.std(ddof=1) / np.sqrt(len(mse))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Ablauf
# --------------------------------------------------------------------------


def image_colors(images: np.ndarray) -> pd.DataFrame:
    """Mittlere Farbe pro Bild und Kanal (0 bis 255), wie ``mean_*`` im Manifest.

    Raises:
        ValueError: wenn ``images`` nicht ``uint8`` mit Form ``(N, H, W, 3)`` ist.
    """
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"erwartet uint8 (N, H, W, 3), erhalten: {images.dtype} {images.shape}")
    means = images.reshape(len(images), -1, 3).mean(axis=1)
    return pd.DataFrame(means, columns=list(COLOR_COLUMNS)).round(2)


def _save_grid(images: np.ndarray, path: Path) -> None:
    """Speichert die ersten ``GRID_N`` Bilder als Raster mit 8 Spalten, ohne Auswahl."""
    x = torch.from_numpy(images[:GRID_N]).permute(0, 3, 1, 2)
    grid = make_grid(x, nrow=8, padding=2, pad_value=255)
    Image.fromarray(grid.permute(1, 2, 0).numpy()).save(path)


def _samples(run: str, model: nn.Module, cfg: dict[str, Any], step: int, n: int, device: torch.device) -> dict[str, Any]:
    """Erzeugte Bilder mit Merkmalen aus dem Cache, sonst neu erzeugen und speichern."""
    path = repo_root() / "checkpoints" / run / f"samples_n{n}.npz"
    cached: dict[str, Any] = {}
    if path.is_file():
        with np.load(path) as f:
            cached = {k: f[k] for k in f.files}
        if int(cached["ckpt_step"]) != step:
            print(f"{path.name} stammt von Schritt {int(cached['ckpt_step'])}, Checkpoint ist bei {step}: neu erzeugen")
            cached = {}
    if not cached:
        print(f"Erzeuge {fmt_count(n)} Bilder auf {device.type}")
        images, seconds = generate(model, cfg, n, device)
        cached = {"images": images, "sampling_seconds": seconds, "sampling_device": device.type, "ckpt_step": step}
        np.savez(path, **cached)
    if "features" not in cached:
        cached["features"] = inception_features(cached["images"])
        np.savez(path, **cached)
    return cached


def evaluate(
    run: str,
    device_name: str | None = None,
    n_generated: int = N_GENERATED,
    subset_size: int = KID_SUBSET_SIZE,
) -> dict[str, Any]:
    """Wertet einen Lauf aus und schreibt ``metrics.json``, ``mse_per_t.csv``, ``grid.png`` und ``colors.csv``.

    ``n_generated`` und ``subset_size`` weichen nur für einen schnellen
    Probelauf von den Standardwerten ab. Die verwendeten Werte stehen in
    ``metrics.json``. Gibt die Metriken zurück.
    """
    if subset_size >= n_generated:
        raise ValueError(f"subset_size ({subset_size}) muss kleiner als n_generated ({n_generated}) sein")
    device = pick_device(device_name)
    model, cfg, step = load_ema(run, device)
    size = int(cfg["data"]["image_size"])

    gen = _samples(run, model, cfg, step, n_generated, device)
    test_images, _ = load_split("test", size)
    test = _cached_features("test", len(test_images), lambda: test_images)
    train_ref = _cached_features("train_ref", N_GENERATED, lambda: _train_reference(size))
    noise = _cached_features("noise", N_GENERATED, lambda: _noise_reference(size))

    metrics: dict[str, Any] = {}
    for key, (x, y) in {
        "kid": (gen["features"], test),
        "kid_train": (gen["features"], train_ref),
        "kid_real": (train_ref, test),
        "kid_noise": (noise, test),
    }.items():
        metrics[key], metrics[f"{key}_std"] = kid(x, y, subset_size)
    metrics |= {
        "n_generated": n_generated,
        "n_test": len(test),
        "n_train_ref": len(train_ref),
        "kid_subset_size": subset_size,
        "kid_subsets": KID_SUBSETS,
        "sampling_seconds": float(gen["sampling_seconds"]),
        "sampling_device": str(gen["sampling_device"]),
        "ckpt_step": step,
        "inception": INCEPTION_WEIGHTS,
    }

    run_dir = results_dir() / run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    mse_per_t(model, cfg, device).to_csv(run_dir / MSE_FILE, index=False)
    _save_grid(gen["images"], run_dir / GRID_FILE)
    image_colors(gen["images"]).to_csv(run_dir / COLORS_FILE, index=False)
    # Erst nach dem Schreiben der Dateien: Ein Fehler beim Upload verliert keine Resultate.
    upload_wandb(run, metrics)
    return metrics


def upload_wandb(run: str, metrics: dict[str, Any]) -> None:
    """Hängt Modell, erzeugte Bilder und KID an den W&B-Run des Trainings.

    Artefakte ``model-<run>`` (``final.pt``) und ``samples-<run>``
    (``samples_n<N>.npz`` und ``grid.png``), die Metriken als Summary
    ``eval/<schlüssel>``. Auch ein Probelauf mit ``--n-generated`` lädt hoch
    und überschreibt dann die Summary. Mit ``WANDB_MODE=disabled`` entfällt
    der Upload.

    Raises:
        ValueError: wenn ``final.pt`` keine W&B-ID enthält.
    """
    ckpt_path = repo_root() / "checkpoints" / run / "final.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    wandb_id = ckpt.get("wandb_id")
    if not wandb_id:
        raise ValueError(f"{ckpt_path} enthält keine W&B-ID, Upload nicht möglich. Resultatdateien sind geschrieben.")
    n_params = sum(t.numel() for t in ckpt["ema"].values())
    step, n = int(metrics["ckpt_step"]), int(metrics["n_generated"])

    # Begründung: resume="must" statt eines neuen Runs. So liegen Kurven,
    # Modell, Bilder und Metrik eines Laufs an einer Stelle in W&B.
    # Der Kontextmanager schliesst den Run auch bei einem Fehler, dann mit Fehlerstatus.
    with wandb.init(
        entity=WANDB_ENTITY, project=WANDB_PROJECT, id=wandb_id, resume="must", dir=str(repo_root())
    ) as wb:
        model_art = wandb.Artifact(f"model-{run}", type="model", metadata={"ckpt_step": step, "n_params": n_params})
        model_art.add_file(str(ckpt_path))
        wb.log_artifact(model_art)
        samples_art = wandb.Artifact(
            f"samples-{run}",
            type="samples",
            metadata={"n_generated": n, "ckpt_step": step, "sampling_device": metrics["sampling_device"]},
        )
        samples_art.add_file(str(repo_root() / "checkpoints" / run / f"samples_n{n}.npz"))
        samples_art.add_file(str(results_dir() / run / GRID_FILE))
        wb.log_artifact(samples_art)
        keys = [*KID_KEYS, *(f"{k}_std" for k in KID_KEYS), "sampling_seconds"]
        wb.summary.update({f"eval/{k}": metrics[k] for k in keys})


def main() -> None:
    parser = argparse.ArgumentParser(description="Lauf auswerten: KID, MSE pro Zeitschritt und Bildraster.")
    parser.add_argument("--run", required=True, help="Name des Laufs, z. B. baseline_s0")
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), help="Gerät für Sampling und MSE")
    parser.add_argument("--n-generated", type=int, default=N_GENERATED, help="nur für einen Probelauf ändern")
    parser.add_argument("--subset-size", type=int, default=KID_SUBSET_SIZE, help="nur für einen Probelauf ändern")
    args = parser.parse_args()
    m = evaluate(args.run, args.device, args.n_generated, args.subset_size)
    for key in KID_KEYS:
        print(f"{key}: {m[key]:.3e} ± {m[f'{key}_std']:.3e}")
    print(f"Sampling: {m['sampling_seconds']:.0f} s auf {m['sampling_device']}")
    print(f"Dateien: {results_dir() / args.run}")


if __name__ == "__main__":
    main()
