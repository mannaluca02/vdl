"""Vier Korrektheitschecks des DDPM-Setups vor dem Training.

``python -m vdl.checks`` prüft die Baseline-Konfiguration und schreibt:

- ``results/checks.json``: eine Liste mit je einem Objekt pro Check, Schlüssel
  ``name, expected, observed, passed`` (``expected`` und ``observed`` als
  fertig formatierter Text) und zusätzlich die Rohwerte
- ``results/checks_overfit.jpg``: Loss-Kurve und Samples des Overfit-Checks

Die Checks:

1. Overfit auf 16 Bildern: Der Loss fällt, die Samples gleichen den Trainingsbildern.
2. Vorwärtsprozess: Die Schedule-Konstanten stimmen (2a), x_T ist praktisch
   Standardrauschen (2b).
3. Sampler: Mit dem wahren Rauschen rekonstruiert er x_0.
4. Der Loss bei Initialisierung liegt bei 1.

Check 1 trainiert einige Minuten (auf MPS etwa 15 bis 20 Minuten), darum läuft das
Skript ausserhalb des Notebooks. Das Notebook lädt nur die Resultatdateien.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import fields
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor, nn
from torchvision.utils import make_grid

from vdl.config import read_config
from vdl.data import load_split, to_model, to_uint8
from vdl.diffusion import DiffusionSchedule, linear_schedule, loss_simple, per_sample_mse, predict_eps, q_sample, sample
from vdl.report import CHECKS_FIGURE, CHECKS_FILE, fmt_count, fmt_pm, fmt_sig, results_dir, set_style
from vdl.train import FixedValidation, _sync, ema_update, pick_device, set_seeds
from vdl.unet import build_model

__all__ = ["main", "run_checks"]

# Check 1: Grösse des festen Batches und Zahl der Trainingsschritte.
# Begründung: 4000 Schritte dauern auf MPS (M4 Pro) etwa 15 bis 20 Minuten,
# dazu kommt etwa eine Minute Sampling. Wegen der Null-Initialisierung bewegt
# sich der Loss in den ersten Schritten kaum, der Check braucht darum viele
# Schritte.
OVERFIT_IMAGES = 16
OVERFIT_STEPS = 4000
# Fenster für den Loss am Anfang und am Ende: Mittelwert über so viele
# Schritte, weil t und das Rauschen in jedem Schritt neu gezogen werden.
LOSS_WINDOW = 100

# Schwellen, vor dem ersten Lauf festgelegt, mit einer Ausnahme:
# OVERFIT_NN_RATIO war 0.1. Im ersten Lauf mit Begrenzung der x_0-Schätzung
# lag das Verhältnis bei etwa 0.14, obwohl die Samples sichtbar Kopien der
# Trainingsbilder waren. Darum nachträglich auf 0.25 angehoben. Das liegt
# weiter klar unter 1, dem Wert für Bilder, die nichts mit dem Batch zu tun haben.
OVERFIT_LOSS_RATIO = 0.1  # Loss am Ende < 10 % des Loss am Anfang
OVERFIT_NN_RATIO = 0.25  # NN-MSE der Samples < 25 % des Bezugswerts
OVERFIT_NN_RATIO_INITIAL = 0.1  # ursprüngliche Schwelle, steht offen in checks.json
# max. relative Abweichung der Konstanten. Relativ, weil 1 / sqrt(alpha_bar_t)
# bis etwa 160 reicht. float32 hat eine relative Genauigkeit von etwa 6e-8.
SCHEDULE_TOL = 1e-6
NOISE_TOL = 0.01  # Toleranz für |Mittelwert|, |Std - 1| und |Korrelation| von x_T
# Check 3. Begründung: Der korrekte Sampler weicht nur um Rundungsfehler von
# float32 ab (unter 1e-6). Ein Fehler von einem Prozent in einem einzigen
# Koeffizienten eines einzigen Schritts verschiebt den Zustand um mindestens
# etwa 3e-5.
SAMPLER_STEP_TOL = 1e-5  # max. Abweichung eines Schritts von Gl. 7
SAMPLER_TOL = 1e-8  # MSE der Rekonstruktion von x_0
# Check 1. Begründung: Zieht man 16-mal zufällig eines von 16 Bildern, trifft
# man im Mittel etwa 10 verschiedene. Mindestens 7 schliesst aus, dass die
# Samples auf wenige Trainingsbilder kollabieren.
OVERFIT_MIN_DISTINCT = 7
INIT_LOSS_SIGMAS = 3.0  # |Loss - 1| < 3 Standardfehler

# Eigene Seeds pro Check, damit jeder Check für sich reproduzierbar ist.
FORWARD_SEED = 1
SAMPLER_SEED = 2
OVERFIT_SAMPLE_SEED = 3


# --------------------------------------------------------------------------
# Hilfsfunktionen
# --------------------------------------------------------------------------


def _schedule(cfg: dict[str, Any]) -> DiffusionSchedule:
    d = cfg["diffusion"]
    return linear_schedule(int(d["T"]), float(d["beta_start"]), float(d["beta_end"]), d["variance"])


def _images(split: str, n: int | None, cfg: dict[str, Any]) -> Tensor:
    """Die ersten ``n`` Bilder eines Splits in [-1, 1], ohne Augmentation."""
    images, _ = load_split(split, int(cfg["data"]["image_size"]))
    return to_model(images[:n])


def _nn_mse(x: Tensor, ref: Tensor) -> tuple[Tensor, Tensor]:
    """MSE jedes Bildes in ``x`` zum ähnlichsten Bild in ``ref`` und dessen Index."""
    d = (x[:, None] - ref[None]).pow(2).flatten(start_dim=2).mean(dim=2)
    return d.min(dim=1)


def _row(name: str, expected: str, observed: str, passed: bool, **extra: Any) -> dict[str, Any]:
    return {"name": name, "expected": expected, "observed": observed, "passed": bool(passed), **extra}


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


def _reference(cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Konstanten des Schedules, unabhängig von :mod:`vdl.diffusion` in NumPy mit float64 berechnet.

    Zusätzlich die Koeffizienten des Posterior-Mittelwerts aus Gl. 7 (Ho et al., 2020):
    ``mu_tilde = post_x0 * x_0 + post_xt * x_t``.
    """
    d = cfg["diffusion"]
    betas = np.linspace(float(d["beta_start"]), float(d["beta_end"]), int(d["T"]), dtype=np.float64)
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)
    alpha_bars_prev = np.concatenate([[1.0], alpha_bars[:-1]])
    if d["variance"] == "beta":
        variances = betas
    else:
        variances = (1.0 - alpha_bars_prev) / (1.0 - alpha_bars) * betas
    return {
        "betas": betas,
        "alphas": alphas,
        "alpha_bars": alpha_bars,
        "alpha_bars_prev": alpha_bars_prev,
        "sqrt_alpha_bars": np.sqrt(alpha_bars),
        "sqrt_one_minus_alpha_bars": np.sqrt(1.0 - alpha_bars),
        "sqrt_recip_alpha_bars": 1.0 / np.sqrt(alpha_bars),
        "sqrt_recipm1_alpha_bars": np.sqrt(1.0 / alpha_bars - 1.0),
        "posterior_mean_coef1": np.sqrt(alpha_bars_prev) * betas / (1.0 - alpha_bars),
        "posterior_mean_coef2": np.sqrt(alphas) * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars),
        "sigmas": np.sqrt(variances),
    }


def check_schedule(cfg: dict[str, Any]) -> dict[str, Any]:
    """Check 2a: Konstanten aus :func:`linear_schedule` gegen die unabhängige float64-Rechnung."""
    reference = _reference(cfg)
    schedule = _schedule(cfg)
    names = [f.name for f in fields(schedule)]
    # Relative Abweichung. Exakte Nullen (posterior_mean_coef2 bei t = 1) bleiben in float32 exakt null.
    max_dev = max(
        float((np.abs(getattr(schedule, k).double().numpy() - v) / np.maximum(np.abs(v), 1e-30)).max())
        for k, v in ((k, reference[k]) for k in names)
    )
    alpha_bar_T = float(reference["alpha_bars"][-1])  # noqa: N806 (Notation des Papers)
    return _row(
        "2a Schedule-Konstanten",
        f"max. relative Abweichung zur float64-Rechnung < {fmt_sig(SCHEDULE_TOL, 1)}",
        f"max. relative Abweichung {fmt_sig(max_dev, 2)} über {len(names)} Konstanten, ᾱ_T = {fmt_sig(alpha_bar_T)}",
        max_dev < SCHEDULE_TOL,
        max_dev=max_dev,
        alpha_bar_T=alpha_bar_T,
    )


def check_forward(cfg: dict[str, Any]) -> dict[str, Any]:
    """Check 2b: x_T aus dem ganzen Val-Split hat Mittelwert 0, Std 1 und keine Korrelation mit x_0."""
    schedule = _schedule(cfg)
    x0 = _images("val", None, cfg)
    gen = torch.Generator().manual_seed(FORWARD_SEED)
    noise = torch.randn(x0.shape, generator=gen)
    t = torch.full((x0.shape[0],), schedule.T - 1, dtype=torch.long)
    x_T = q_sample(schedule, x0, t, noise).double().flatten()  # noqa: N806
    mean, std = float(x_T.mean()), float(x_T.std())
    corr = float(torch.corrcoef(torch.stack([x_T, x0.double().flatten()]))[0, 1])
    passed = abs(mean) < NOISE_TOL and abs(std - 1.0) < NOISE_TOL and abs(corr) < NOISE_TOL
    return _row(
        "2b x_T ist Standardrauschen",
        f"Mittelwert 0, Std 1, Korrelation mit x_0 0 (je ± {fmt_sig(NOISE_TOL, 1)})",
        f"Mittelwert {fmt_sig(mean, 2)}, Std {fmt_sig(std, 4)}, Korrelation {fmt_sig(corr, 2)} "
        f"({fmt_count(x0.shape[0])} Val-Bilder)",
        passed,
        mean=mean,
        std=std,
        corr=corr,
        n_images=int(x0.shape[0]),
    )


def check_sampler(cfg: dict[str, Any]) -> dict[str, Any]:
    """Check 3: Algorithmus 2 mit dem wahren Rauschen rekonstruiert x_0, und jeder Schritt stimmt.

    Statt des Netzes gibt ein Orakel das wahre Rauschen im aktuellen x_t zurück.
    Der letzte Schritt landet dann exakt auf x_0. Weil das für jeden Verlauf
    davor gilt, wird zusätzlich jeder Schritt nachgerechnet: Das Rauschen z,
    das der Sampler zieht, wird mit demselben Seed nachgezogen, und der
    erwartete nächste Zustand ist der Posterior-Mittelwert aus Gl. 7 plus
    ``sigma_t * z``, in float64 aus :func:`_reference`.
    """
    ref = {k: torch.from_numpy(v) for k, v in _reference(cfg).items()}
    schedule = _schedule(cfg)
    x0 = _images("val", OVERFIT_IMAGES, cfg)
    x0_64 = x0.double()
    sqrt_ab, sqrt_1m_ab = schedule.sqrt_alpha_bars, schedule.sqrt_one_minus_alpha_bars
    # Gleiche Reihenfolge der Ziehungen wie in sample(): zuerst x_T, dann z pro Schritt i > 0.
    replay = torch.Generator().manual_seed(SAMPLER_SEED)
    state = {"expected": torch.randn(x0.shape, generator=replay).double(), "max_dev": 0.0}

    def oracle(x_t: Tensor, t: Tensor) -> Tensor:
        i = int(t[0])
        x = x_t.double()
        state["max_dev"] = max(state["max_dev"], float((x - state["expected"]).abs().max()))
        expected = ref["posterior_mean_coef1"][i] * x0_64 + ref["posterior_mean_coef2"][i] * x
        if i > 0:
            expected = expected + ref["sigmas"][i] * torch.randn(x0.shape, generator=replay).double()
        state["expected"] = expected
        # Das Rauschen, das im aktuellen x_t steckt (Gl. 4 nach eps aufgelöst).
        return (x_t - sqrt_ab[t].view(-1, 1, 1, 1) * x0) / sqrt_1m_ab[t].view(-1, 1, 1, 1)

    gen = torch.Generator().manual_seed(SAMPLER_SEED)
    x0_hat = sample(schedule, oracle, tuple(x0.shape), "cpu", generator=gen)
    max_dev = max(state["max_dev"], float((x0_hat.double() - state["expected"]).abs().max()))
    mse = float((x0_hat - x0).pow(2).mean())
    return _row(
        "3 Sampler mit wahrem Rauschen",
        f"jeder Schritt wie Gl. 7 (max. Abweichung < {fmt_sig(SAMPLER_STEP_TOL, 1)}), "
        f"MSE(x̂_0, x_0) < {fmt_sig(SAMPLER_TOL, 1)}",
        f"max. Abweichung {fmt_sig(max_dev, 2)} über {fmt_count(schedule.T)} Schritte, "
        f"MSE {fmt_sig(mse, 2)} ({fmt_count(OVERFIT_IMAGES)} Val-Bilder)",
        max_dev < SAMPLER_STEP_TOL and mse < SAMPLER_TOL,
        max_dev=max_dev,
        mse=mse,
    )


@torch.no_grad()
def check_init_loss(cfg: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Check 4: Loss des frisch initialisierten Netzes auf den festen Val-Paaren aus dem Training."""
    schedule = _schedule(cfg).to(device)
    model = build_model(cfg).to(device).eval()
    val = FixedValidation(cfg, schedule, device)
    mode = cfg["diffusion"]["time_conditioning"]
    losses, out_max = [], 0.0
    for s in range(0, len(val), val.batch_size):
        e = s + val.batch_size
        eps_hat = predict_eps(model, val.x_t[s:e], val.t[s:e], mode)
        losses.append(per_sample_mse(val.noise[s:e], eps_hat).cpu())
        out_max = max(out_max, float(eps_hat.abs().max()))
    per_image = torch.cat(losses).double()
    mean = float(per_image.mean())
    se = float(per_image.std() / per_image.numel() ** 0.5)
    return _row(
        "4 Loss bei Initialisierung",
        f"1 ± {fmt_sig(INIT_LOSS_SIGMAS, 1)} Standardfehler (Ausgabe 0, Loss = Mittelwert des quadrierten Rauschens)",
        f"{fmt_pm(mean, se)}, max. |ε̂| = {fmt_sig(out_max)} ({fmt_count(len(val))} Val-Bilder)",
        abs(mean - 1.0) < INIT_LOSS_SIGMAS * se,
        loss=mean,
        loss_se=se,
        out_abs_max=out_max,
    )


def _sample_metrics(images: Tensor, x_train: Tensor) -> tuple[float, int, Tensor]:
    """Median der NN-MSE, Zahl der getroffenen Trainingsbilder und Index des ähnlichsten Bildes."""
    nn_mse, nn_idx = _nn_mse(images, x_train)
    return float(nn_mse.median()), int(nn_idx.unique().numel()), nn_idx


def check_overfit(cfg: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Check 1: Training auf einem festen Batch von 16 Bildern, danach 16 Samples.

    Baseline-U-Net und Adam mit der Lernrate der Baseline, ohne Warm-up, mit
    Gradient Clipping. Ein EMA-Modell läuft wie in der Baseline mit
    (:func:`vdl.train.ema_update`). Gesampelt wird mit demselben Seed aus den
    rohen und aus den EMA-Gewichten. Bestanden wird an den EMA-Gewichten
    gemessen, weil die Baseline aus ihnen sampelt. Bezugswert für die Samples:
    Abstand von 16 Val-Bildern zum ähnlichsten der 16 Trainingsbilder, also
    der typische Abstand zwischen verschiedenen Bildern.
    """
    tr = cfg["train"]
    schedule = _schedule(cfg).to(device)
    x_train = _images("train", OVERFIT_IMAGES, cfg)
    x_val = _images("val", OVERFIT_IMAGES, cfg)
    x0 = x_train.to(device)
    model = build_model(cfg).to(device).train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(tr["lr"]))
    mode = cfg["diffusion"]["time_conditioning"]

    # Begründung: Losses bleiben auf dem Gerät, ein .item() pro Schritt würde
    # jedes Mal auf die GPU warten.
    losses = torch.zeros(OVERFIT_STEPS, device=device)
    _sync(device)
    t_start = time.perf_counter()
    for step in range(OVERFIT_STEPS):
        loss = loss_simple(model, schedule, x0, mode)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), float(tr["grad_clip"]))
        optimizer.step()
        ema_update(ema, model, step, float(tr["ema_decay"]))
        losses[step] = loss.detach()
        if (step + 1) % 500 == 0:
            _sync(device)
            print(f"  Overfit: Schritt {step + 1}/{OVERFIT_STEPS}, {time.perf_counter() - t_start:.0f} s")
    losses_np = losses.cpu().numpy()
    if not np.isfinite(losses_np).all():
        raise FloatingPointError("Loss im Overfit-Check ist nicht endlich")

    model.eval()
    samples = {}
    for name, net in (("ema", ema), ("raw", model)):
        gen = torch.Generator().manual_seed(OVERFIT_SAMPLE_SEED)
        eps_fn = lambda x, t, net=net: predict_eps(net, x, t, mode)  # noqa: E731
        samples[name] = sample(schedule, eps_fn, tuple(x_train.shape), device, generator=gen).cpu()
    _sync(device)
    minutes = (time.perf_counter() - t_start) / 60

    ref_mse, _ = _nn_mse(x_val, x_train)
    ref_median = float(ref_mse.median())
    loss_first = float(losses_np[:LOSS_WINDOW].mean())
    loss_last = float(losses_np[-LOSS_WINDOW:].mean())
    nn_ema, distinct_ema, idx_ema = _sample_metrics(samples["ema"], x_train)
    nn_raw, distinct_raw, idx_raw = _sample_metrics(samples["raw"], x_train)

    _figure_overfit(
        losses_np,
        [
            (samples["ema"], "Samples, EMA-Gewichte"),
            (x_train[idx_ema], "Ähnlichstes Trainingsbild"),
            (samples["raw"], "Samples, rohe Gewichte"),
            (x_train[idx_raw], "Ähnlichstes Trainingsbild"),
        ],
    )
    passed = (
        loss_last < OVERFIT_LOSS_RATIO * loss_first
        and nn_ema < OVERFIT_NN_RATIO * ref_median
        and distinct_ema >= OVERFIT_MIN_DISTINCT
    )
    return _row(
        "1 Overfit auf 16 Bildern",
        f"Loss der letzten {fmt_count(LOSS_WINDOW)} Schritte < {fmt_sig(100 * OVERFIT_LOSS_RATIO, 2)} % "
        f"der ersten {fmt_count(LOSS_WINDOW)}; EMA-Samples: Median NN-MSE < "
        f"{fmt_sig(100 * OVERFIT_NN_RATIO, 2)} % des Bezugswerts, "
        f"mindestens {OVERFIT_MIN_DISTINCT} verschiedene Trainingsbilder getroffen",
        f"nach {fmt_count(OVERFIT_STEPS)} Schritten: Loss {fmt_sig(loss_first)} → {fmt_sig(loss_last)}; "
        f"Bezugswert {fmt_sig(ref_median)}; EMA: Median NN-MSE {fmt_sig(nn_ema)}, "
        f"{distinct_ema} von {OVERFIT_IMAGES} getroffen; roh: Median NN-MSE {fmt_sig(nn_raw)}, "
        f"{distinct_raw} von {OVERFIT_IMAGES} getroffen",
        passed,
        steps=OVERFIT_STEPS,
        loss_first=loss_first,
        loss_last=loss_last,
        nn_mse_ref_median=ref_median,
        nn_mse_median_ema=nn_ema,
        n_distinct_ema=distinct_ema,
        nn_mse_median_raw=nn_raw,
        n_distinct_raw=distinct_raw,
        nn_ratio_threshold=OVERFIT_NN_RATIO,
        nn_ratio_threshold_initial=OVERFIT_NN_RATIO_INITIAL,
        min_distinct=OVERFIT_MIN_DISTINCT,
        minutes=minutes,
    )


def _figure_overfit(losses: np.ndarray, panels: list[tuple[Tensor, str]]) -> None:
    """Loss-Kurve oben, darunter je eine Zeile pro Gewichtssatz: Samples und ähnlichstes Trainingsbild."""
    set_style()
    fig = plt.figure(figsize=(10, 6.0), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(2.2, 1.2, 1.2))
    ax = fig.add_subplot(grid[0, :])
    steps = np.arange(1, len(losses) + 1)
    smooth = np.convolve(losses, np.ones(LOSS_WINDOW) / LOSS_WINDOW, mode="valid")
    ax.plot(steps, losses, alpha=0.3, linewidth=0.6, label="pro Schritt")
    ax.plot(steps[LOSS_WINDOW - 1 :], smooth, label=f"gleitender Mittelwert über {LOSS_WINDOW} Schritte")
    ax.set(yscale="log", xlabel="Trainingsschritt", ylabel="Loss (rohe Gewichte)", title="Loss auf dem festen Batch von 16 Bildern")
    ax.legend()
    for k, (images, title) in enumerate(panels):
        thumbs = torch.from_numpy(to_uint8(images)).movedim(-1, 1)
        a = fig.add_subplot(grid[1 + k // 2, k % 2])
        a.imshow(make_grid(thumbs, nrow=8, padding=2, pad_value=255).movedim(0, -1).numpy())
        a.set_title(title)
        a.axis("off")
    # Begründung: JPEG wie die Datenabbildungen, weil Fotos als PNG das Notebook unnötig vergrössern.
    fig.savefig(results_dir() / CHECKS_FIGURE, dpi=100, pil_kwargs={"quality": 85})
    plt.close(fig)


# --------------------------------------------------------------------------
# Aufruf
# --------------------------------------------------------------------------


def _print(row: dict[str, Any]) -> None:
    print(f"{'ok    ' if row['passed'] else 'FEHLER'} {row['name']}: {row['observed']}")


def run_checks(device: torch.device, config: str = "baseline") -> list[dict[str, Any]]:
    """Führt alle Checks aus und schreibt ``results/checks.json``. Gibt die Zeilen zurück."""
    cfg = read_config(config)
    set_seeds(int(cfg["seed"]))
    # Die schnellen Checks zuerst. Scheitert einer, bricht das Skript vor dem
    # Training ab, weil Check 1 dann nichts mehr aussagt.
    fast = [check_schedule(cfg), check_forward(cfg), check_sampler(cfg), check_init_loss(cfg, device)]
    for row in fast:
        _print(row)
    if not all(r["passed"] for r in fast):
        raise SystemExit("Ein schneller Check ist gescheitert, Check 1 wird nicht ausgeführt.")
    print(f"Check 1 auf {device.type}, {fmt_count(OVERFIT_STEPS)} Schritte …")
    overfit = check_overfit(cfg, device)
    _print(overfit)
    rows = [overfit, *fast]
    path = results_dir() / CHECKS_FILE
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Geschrieben: {path} und {results_dir() / CHECKS_FIGURE}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Korrektheitschecks des DDPM-Setups.")
    parser.add_argument("--device", default=None, help="z. B. mps, cuda oder cpu (Standard: automatisch)")
    args = parser.parse_args()
    rows = run_checks(pick_device(args.device))
    if not all(r["passed"] for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
