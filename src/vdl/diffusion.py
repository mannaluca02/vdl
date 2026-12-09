"""Diffusions-Kern des DDPM nach Ho, Jain & Abbeel (2020).

Inhalt: linearer Beta-Schedule mit abgeleiteten Konstanten, Vorwärtsprozess in
geschlossener Form (Gl. 4), vereinfachter Loss L_simple (Gl. 14, Algorithmus 1)
und Sampler (Algorithmus 2).

Index-Konvention: Zeitschritte sind 0-basiert, ``t in {0, ..., T-1}``. Index
``i`` entspricht im Paper dem Schritt ``t = i + 1``. Das Netz erhält den
0-basierten Index.

``predict_eps`` ist die einzige Stelle, an der das Netz ``t`` sieht. Das
Vergleichsmodell aus Checkpoint 2 (konstantes Timestep Embedding) ändert nur
diese Funktion. Rauschprozess und Sampling-Zeitplan bleiben identisch.

``python -m vdl.diffusion`` schreibt die Abbildung des Vorwärtsprozesses für
das Notebook (``results/diffusion_forward.jpg``). Braucht den Bild-Cache aus
``python -m vdl.data``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Literal

import torch
from torch import Tensor, nn

__all__ = [
    "CONSTANT_T",
    "TIME_CONDITIONING_MODES",
    "DiffusionSchedule",
    "EpsFn",
    "linear_schedule",
    "loss_simple",
    "per_sample_mse",
    "predict_eps",
    "q_sample",
    "sample",
]

Variance = Literal["beta", "beta_tilde"]
EpsFn = Callable[[Tensor, Tensor], Tensor]
"""Rauschvorhersage ``eps_fn(x_t, t) -> eps_hat`` mit ``t`` der Form ``(B,)``."""

TIME_CONDITIONING_MODES: tuple[str, ...] = ("true", "constant")

# Begründung: Im Modus „constant“ erhält das Netz für jedes Bild den Index 0
# statt des korrekten Zeitschritts. Nach dem sinusoidalen Embedding und den
# zwei Dense-Schichten wird daraus ein einziger gelernter Vektor. Jeder feste
# Wert ist darum gleich ausdrucksstark, 0 ist die einfachste Wahl. Rauschprozess
# und Sampling-Zeitplan bleiben unverändert, nur die Eingabe des Netzes ändert
# sich (Sun et al. 2025, https://arxiv.org/abs/2502.13129). Das U-Net ist
# dasselbe, die Parameterzahl darum identisch mit der Baseline.
CONSTANT_T = 0


@dataclass(frozen=True, eq=False)
class DiffusionSchedule:
    """Feste Konstanten des Vorwärtsprozesses, ein Eintrag pro Zeitschritt (Form ``(T,)``).

    Einmal mit ``schedule.to(device)`` auf das Gerät der Daten verschieben. Ein
    Schedule auf einem anderen Gerät funktioniert auch, wird dann aber bei
    jedem Aufruf kopiert.
    """

    betas: Tensor
    alphas: Tensor
    alpha_bars: Tensor
    alpha_bars_prev: Tensor
    sqrt_alpha_bars: Tensor
    sqrt_one_minus_alpha_bars: Tensor
    sqrt_recip_alpha_bars: Tensor
    """1 / sqrt(alpha_bar_t), Faktor vor x_t in der Schätzung von x_0."""
    sqrt_recipm1_alpha_bars: Tensor
    """sqrt(1 / alpha_bar_t - 1), Faktor vor eps in der Schätzung von x_0."""
    posterior_mean_coef1: Tensor
    """Faktor vor x_0 im Posterior-Mittelwert (Gl. 7)."""
    posterior_mean_coef2: Tensor
    """Faktor vor x_t im Posterior-Mittelwert (Gl. 7)."""
    sigmas: Tensor
    """Standardabweichung sigma_t des Rückwärtsschritts (Algorithmus 2, Zeile 4)."""

    @property
    def T(self) -> int:  # noqa: N802 (Notation des Papers)
        return self.betas.shape[0]

    @property
    def device(self) -> torch.device:
        return self.betas.device

    def to(self, device: torch.device | str) -> DiffusionSchedule:
        return DiffusionSchedule(
            **{f.name: getattr(self, f.name).to(device) for f in fields(self)}
        )


def linear_schedule(
    T: int = 1000,  # noqa: N803 (Notation des Papers)
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
    variance: Variance = "beta",
) -> DiffusionSchedule:
    """Linearer Beta-Schedule von ``beta_start`` bis ``beta_end`` (Ho et al., Abschnitt 4).

    Die Standardwerte sind die Werte des Papers (T = 1000, Beta von 1e-4 bis
    0.02). ``variance`` wählt sigma_t^2 des Rückwärtsprozesses (Abschnitt 3.2).
    """
    if T < 1:
        raise ValueError(f"T muss mindestens 1 sein, erhalten: {T}")
    if not 0.0 < beta_start <= beta_end < 1.0:
        raise ValueError(
            "Erwartet 0 < beta_start <= beta_end < 1, "
            f"erhalten: {beta_start}, {beta_end}"
        )

    # Begründung: Konstanten in float64 berechnen, erst danach nach float32
    # wandeln. Das kumulierte Produkt über 1000 Faktoren sammelt sonst
    # Rundungsfehler an (gleiches Vorgehen wie im offiziellen DDPM-Code).
    # Explizit auf der CPU, weil MPS kein float64 kennt.
    betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64, device="cpu")
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    alpha_bars_prev = torch.cat([alpha_bars.new_ones(1), alpha_bars[:-1]])

    # Begründung: sigma_t^2 = beta_t. Ho et al. (Abschnitt 3.2) berichten für
    # beta_t und beta_tilde_t ähnliche Resultate. beta_t ist die einfachere Wahl
    # und optimal für x_0 ~ N(0, I). beta_tilde_t bleibt als Option verfügbar.
    if variance == "beta":
        variances = betas
    elif variance == "beta_tilde":
        variances = (1.0 - alpha_bars_prev) / (1.0 - alpha_bars) * betas
    else:
        raise ValueError(
            f"Unbekannte variance {variance!r}, erlaubt sind 'beta' und 'beta_tilde'"
        )

    constants = {
        "betas": betas,
        "alphas": alphas,
        "alpha_bars": alpha_bars,
        "alpha_bars_prev": alpha_bars_prev,
        "sqrt_alpha_bars": alpha_bars.sqrt(),
        "sqrt_one_minus_alpha_bars": (1.0 - alpha_bars).sqrt(),
        "sqrt_recip_alpha_bars": alpha_bars.rsqrt(),
        "sqrt_recipm1_alpha_bars": (1.0 / alpha_bars - 1.0).sqrt(),
        "posterior_mean_coef1": alpha_bars_prev.sqrt() * betas / (1.0 - alpha_bars),
        "posterior_mean_coef2": alphas.sqrt() * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars),
        "sigmas": variances.sqrt(),
    }
    return DiffusionSchedule(**{k: v.to(torch.float32) for k, v in constants.items()})


def _extract(values: Tensor, t: Tensor, x_shape: torch.Size) -> Tensor:
    """Wählt ``values[t]`` pro Bild und formt auf ``(B, 1, ..., 1)`` für Broadcasting um."""
    out = values.to(t.device)[t]
    return out.reshape(t.shape[0], *([1] * (len(x_shape) - 1)))


def _randn(
    shape: tuple[int, ...] | torch.Size,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Standardnormalverteiltes Rauschen, auf dem Gerät des Generators gezogen, dann nach ``device`` verschoben."""
    draw_device = generator.device if generator is not None else device
    return torch.randn(shape, generator=generator, device=draw_device, dtype=dtype).to(device)


def _randint(
    high: int,
    shape: tuple[int, ...],
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Gleichverteilte ganze Zahlen in ``[0, high)``, auf dem Gerät des Generators gezogen."""
    draw_device = generator.device if generator is not None else device
    return torch.randint(0, high, shape, generator=generator, device=draw_device).to(device)


def q_sample(schedule: DiffusionSchedule, x0: Tensor, t: Tensor, noise: Tensor) -> Tensor:
    """Vorwärtsprozess in geschlossener Form (Gl. 4).

    ``x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise``
    """
    return (
        _extract(schedule.sqrt_alpha_bars, t, x0.shape) * x0
        + _extract(schedule.sqrt_one_minus_alpha_bars, t, x0.shape) * noise
    )


def predict_eps(
    model: nn.Module,
    x_t: Tensor,
    t: Tensor,
    time_conditioning: str = "true",
) -> Tensor:
    """Rauschvorhersage ``eps_theta(x_t, t)``. Die einzige Stelle, an der das Netz ``t`` sieht.

    ``time_conditioning="true"`` übergibt den korrekten Zeitschritt
    (Baseline). ``time_conditioning="constant"`` übergibt für jedes Bild
    ``CONSTANT_T`` (Vergleichsmodell), die Ausgabe hängt dann nicht von ``t`` ab.
    """
    if time_conditioning == "true":
        return model(x_t, t)
    if time_conditioning == "constant":
        return model(x_t, torch.full_like(t, CONSTANT_T))
    raise ValueError(
        f"Unbekanntes time_conditioning {time_conditioning!r}, "
        f"unterstützt: {TIME_CONDITIONING_MODES}"
    )


def per_sample_mse(eps: Tensor, eps_hat: Tensor) -> Tensor:
    """Mittlerer quadratischer Fehler pro Bild, gemittelt über alle Dimensionen ausser Batch. Form ``(B,)``."""
    return (eps - eps_hat).pow(2).flatten(start_dim=1).mean(dim=1)


def loss_simple(
    model: nn.Module,
    schedule: DiffusionSchedule,
    x0: Tensor,
    time_conditioning: str = "true",
    generator: torch.Generator | None = None,
) -> Tensor:
    """L_simple (Gl. 14), eine stochastische Schätzung wie in Algorithmus 1, Zeilen 3 bis 5.

    Zieht pro Bild ``t ~ Uniform{0, ..., T-1}`` und ``eps ~ N(0, I)`` und gibt
    den Batch-Mittelwert von ``||eps - eps_theta(x_t, t)||^2`` zurück,
    normiert auf die Anzahl Pixel und Kanäle.
    """
    # Begründung: Mittelwert statt Summe über Pixel und Kanäle (Algorithmus 1
    # schreibt die quadrierte L2-Norm). Das ändert nur die Skala um einen
    # konstanten Faktor, entspricht dem offiziellen Code und ergibt bei
    # Initialisierung einen Loss von etwa 1 (Check 3 in #11).
    t = _randint(schedule.T, (x0.shape[0],), x0.device, generator)
    noise = _randn(x0.shape, x0.device, x0.dtype, generator)
    x_t = q_sample(schedule, x0, t, noise)
    eps_hat = predict_eps(model, x_t, t, time_conditioning)
    return per_sample_mse(noise, eps_hat).mean()


@torch.no_grad()
def sample(
    schedule: DiffusionSchedule,
    eps_fn: EpsFn,
    shape: tuple[int, ...],
    device: torch.device | str,
    generator: torch.Generator | None = None,
    x_T: Tensor | None = None,  # noqa: N803 (Notation des Papers)
) -> Tensor:
    """Sampling nach Algorithmus 2, mit Begrenzung der x_0-Vorhersage wie im offiziellen Code.

    Pro Schritt: x_0 aus der Rauschvorhersage schätzen, auf [-1, 1] begrenzen,
    dann ``x_{t-1} = mu_tilde(x_0, x_t) + sigma_t * z`` mit dem
    Posterior-Mittelwert aus Gl. 7. Ohne die Begrenzung ist das genau
    Algorithmus 2 (Gl. 11 ist Gl. 7 mit eingesetzter x_0-Schätzung).

    ``eps_fn(x_t, t)`` sagt das Rauschen vorher, typischerweise
    ``lambda x, t: predict_eps(model, x, t, mode)``. Der Aufrufer muss das
    Modell in den Eval-Modus setzen (``model.eval()``), sonst bleibt Dropout
    aktiv. Mit ``x_T`` wird das Startrauschen festgelegt, etwa für gepaarte
    Seeds. Gibt x_0 begrenzt auf [-1, 1] zurück.
    """
    schedule = schedule.to(device)
    if x_T is None:
        x = _randn(shape, device, generator=generator)
    else:
        if tuple(x_T.shape) != tuple(shape):
            raise ValueError(
                f"x_T hat die Form {tuple(x_T.shape)}, erwartet: {tuple(shape)}"
            )
        x = x_T.to(device=device, dtype=torch.float32)

    # Begründung: Die x_0-Schätzung wird in jedem Schritt auf [-1, 1] begrenzt,
    # wie im offiziellen Code (p_sample mit clip_denoised=True). Bei grossem t
    # verstärkt 1 / sqrt(alpha_bar_t) (bis etwa 160) kleine Fehler der
    # Rauschvorhersage. Ohne Begrenzung driften die Bilder in die Sättigung,
    # das zeigte der Overfit-Check in Schritt 5. Baseline und Vergleichsmodell
    # verwenden denselben Sampler, der Vergleich bleibt fair.
    # Python-Floats sparen pro Schritt mehrere Indexzugriffe auf dem Gerät.
    recip = schedule.sqrt_recip_alpha_bars.tolist()
    recipm1 = schedule.sqrt_recipm1_alpha_bars.tolist()
    coef1 = schedule.posterior_mean_coef1.tolist()
    coef2 = schedule.posterior_mean_coef2.tolist()
    sigmas = schedule.sigmas.tolist()
    for i in reversed(range(schedule.T)):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        eps_hat = eps_fn(x, t)
        x0_hat = (recip[i] * x - recipm1[i] * eps_hat).clamp(-1.0, 1.0)
        mean = coef1[i] * x0_hat + coef2[i] * x
        if i > 0:
            x = mean + sigmas[i] * _randn(shape, device, generator=generator)
        else:
            x = mean  # z = 0 im letzten Schritt (Algorithmus 2, Zeile 3)
    return x.clamp(-1.0, 1.0)


FORWARD_CLASSES: tuple[str, ...] = ("forest", "glacier", "street")
"""Klassen der Bilder in der Abbildung des Vorwärtsprozesses, je das erste Val-Bild."""
FORWARD_STEPS: tuple[int, ...] = (50, 100, 250, 500, 999)
"""Zeitschritte der Abbildung als 0-basierter Index wie im Code, der letzte Schritt ist ``T - 1``."""
FORWARD_FIGURE_SEED = 2026


def _figure_forward() -> None:
    """Schreibt ``results/<FORWARD_FIGURE>``: pro Zeile ein Val-Bild und seine Verrauschung nach Gl. 4."""
    import matplotlib.pyplot as plt
    import numpy as np

    from vdl.config import read_config
    from vdl.data import CLASSES, load_split, to_model, to_uint8
    from vdl.report import FORWARD_FIGURE, fmt_sig, results_dir, set_style

    cfg = read_config("baseline")
    d = cfg["diffusion"]
    schedule = linear_schedule(d["T"], d["beta_start"], d["beta_end"], d["variance"])
    images, labels = load_split("val", cfg["data"]["image_size"])
    # Begründung: Feste Auswahl (erstes Val-Bild je Klasse in Manifest-Reihenfolge)
    # und fester Seed, damit die Abbildung bei jedem Lauf gleich ist und nicht
    # nach Bildqualität ausgesucht wurde. Die Klassen decken Textur (forest),
    # glatte Flächen (glacier) und Kanten (street) ab.
    idx = [int(np.flatnonzero(labels == CLASSES.index(c))[0]) for c in FORWARD_CLASSES]
    x0 = to_model(images[idx])
    noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(FORWARD_FIGURE_SEED))

    # Pro Bild dasselbe Rauschen in allen Spalten: Jede Spalte ist die Randverteilung
    # q(x_t | x_0) aus Gl. 4, kein Pfad der Markov-Kette.
    columns = [("$x_0$", x0)]
    for step in FORWARD_STEPS:
        t = torch.full((x0.shape[0],), step, dtype=torch.long)
        signal = fmt_sig(schedule.sqrt_alpha_bars[step].item(), 2)
        columns.append((f"$t = {step}$\n" + r"$\sqrt{\bar\alpha_t}$ = " + signal, q_sample(schedule, x0, t, noise)))

    set_style()
    fig, axes = plt.subplots(len(idx), len(columns), figsize=(1.45 * len(columns), 1.55 * len(idx)), layout="constrained")
    for col, (title, batch) in enumerate(columns):
        thumbs = to_uint8(batch)
        for row in range(len(idx)):
            ax = axes[row, col]
            ax.imshow(thumbs[row])
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=9)
            if col == 0:
                ax.set_ylabel(FORWARD_CLASSES[row], fontsize=9)
    path = results_dir() / FORWARD_FIGURE
    # Begründung: JPEG wie die übrigen Fotoabbildungen, damit das Notebook klein bleibt.
    fig.savefig(path, dpi=90, pil_kwargs={"quality": 85})
    plt.close(fig)
    print(f"Geschrieben: {path}")


if __name__ == "__main__":
    _figure_forward()
