"""U-Net zur Rauschvorhersage eps_theta(x_t, t) nach Ho, Jain & Abbeel (2020).

Übertragung des offiziellen Codes (``diffusion_tf/models/unet.py`` und
``diffusion_tf/nn.py``, Commit ``1e0dceb``) nach PyTorch. Topologie, Breite und
Begründung der Werte: ``configs/baseline.yaml`` und
``configs/baseline_provenance.yaml``. Die Kommentare mit „Begründung“ betreffen
Details, die dort keine eigene Zeile haben.

Aufbau: Eingangsfaltung, Abwärtspfad mit ``len(channel_mult)`` Stufen zu je
``num_res_blocks`` ResBlocks (Self-Attention bei den Kantenlängen in
``attn_resolutions``), Mittelblock (ResBlock, Attention, ResBlock), Aufwärtspfad
mit je ``num_res_blocks + 1`` ResBlocks auf den Skip-Verbindungen,
Ausgabefaltung. Der Zeitschritt ``t`` geht als sinusoidales Embedding mit zwei
Dense-Schichten in jeden ResBlock ein, und nur dort.

Das Netz wird mit :func:`build_model` aus der Config gebaut. ``python -m vdl.unet``
gibt die Parameterzahl aus und prüft Ausgabeform und Abhängigkeit von ``t``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any, TypeVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "AttnBlock",
    "Downsample",
    "ResBlock",
    "UNet",
    "Upsample",
    "build_model",
    "count_parameters",
    "timestep_embedding",
]

NORM_GROUPS = 32
NORM_EPS = 1e-6

_Layer = TypeVar("_Layer", nn.Conv2d, nn.Linear)


def timestep_embedding(t: Tensor, dim: int) -> Tensor:
    """Sinusoidales Embedding der Zeitschritte, Form ``(B,)`` nach ``(B, dim)``.

    Wie ``get_timestep_embedding`` im Original: ``dim / 2`` Frequenzen
    ``exp(-log(10000) * i / (dim/2 - 1))``, zuerst alle Sinus-, dann alle
    Kosinuswerte.
    """
    # Begründung: Reihenfolge [sin, cos] und Nenner dim/2 - 1 wie im Original
    # (nn.py, Z. 90 bis 104). Sie weicht leicht von Vaswani et al. ab, die
    # Sinus und Kosinus abwechseln. Für das Netz ist nur wichtig, dass die
    # Abbildung fest und injektiv ist.
    if dim % 2 or dim < 4:
        raise ValueError(f"Embedding-Dimension muss gerade und mindestens 4 sein, erhalten: {dim}")
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / (half - 1))
    args = t.to(torch.float32)[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


def _init(module: _Layer, *, zero: bool = False) -> _Layer:
    """Initialisierung wie ``default_init`` im Original: Xavier-uniform, Bias 0.

    ``zero=True`` setzt auch die Gewichte auf 0.
    """
    # Begründung: Das Original verwendet variance_scaling(fan_avg, uniform) mit
    # Skala 1, das ist Xavier-uniform. Die Schichten mit init_scale=0 erhalten
    # dort Skala 1e-10 statt 0, weil TensorFlow Skala 0 nicht zulässt. Exakt 0
    # ist hier gleichwertig und macht die Ausgabe bei Initialisierung genau 0.
    if zero:
        nn.init.zeros_(module.weight)
    else:
        nn.init.xavier_uniform_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return module


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(NORM_GROUPS, channels, eps=NORM_EPS)


def _conv3x3(in_ch: int, out_ch: int, *, zero: bool = False) -> nn.Conv2d:
    # Mit Schrittweite 1 entspricht padding=1 dem „SAME“-Padding von TensorFlow.
    return _init(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), zero=zero)


def _conv1x1(in_ch: int, out_ch: int, *, zero: bool = False) -> nn.Conv2d:
    # Entspricht ``nin`` im Original, einer Dense-Schicht pro Pixel.
    return _init(nn.Conv2d(in_ch, out_ch, kernel_size=1), zero=zero)


class Downsample(nn.Module):
    """Halbiert die Auflösung mit einer 3×3-Faltung der Schrittweite 2."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = _init(nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=0))

    def forward(self, x: Tensor) -> Tensor:
        # Begründung: TensorFlow polstert bei „SAME“ mit Schrittweite 2 und
        # gerader Kantenlänge nur rechts und unten um 1 Pixel. Das symmetrische
        # padding=1 von PyTorch würde das Abtastraster um einen Pixel verschieben.
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Upsample(nn.Module):
    """Verdoppelt die Auflösung (Nearest Neighbor), danach eine 3×3-Faltung."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = _conv3x3(channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        # Begründung: Das Original ruft tf.image.resize mit align_corners=True
        # auf. PyTorch kennt align_corners für Nearest Neighbor nicht, hier wird
        # jeder Pixel exakt verdoppelt. Mit align_corners ordnet TensorFlow die
        # Pixel etwas anders zu (einzelne Zeilen und Spalten einfach oder
        # dreifach statt doppelt). Die Wirkung dieser Abweichung ist nicht gemessen.
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class ResBlock(nn.Module):
    """Residualblock mit Zeit-Embedding (``resnet_block`` im Original).

    GroupNorm, Swish, 3×3-Faltung, plus projiziertes Zeit-Embedding, GroupNorm,
    Swish, Dropout, 3×3-Faltung (mit 0 initialisiert), plus Shortcut.
    """

    def __init__(self, in_ch: int, out_ch: int, temb_ch: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = _norm(in_ch)
        self.conv1 = _conv3x3(in_ch, out_ch)
        self.temb_proj = _init(nn.Linear(temb_ch, out_ch))
        self.norm2 = _norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = _conv3x3(out_ch, out_ch, zero=True)
        # Begründung: Bei wechselnder Kanalzahl eine 1×1-Faltung als Shortcut,
        # wie im Original (conv_shortcut=False, also nin_shortcut). Sonst Identität.
        self.shortcut = _conv1x1(in_ch, out_ch) if in_ch != out_ch else nn.Identity()

    def forward(self, x: Tensor, temb: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        # Hier und nur hier geht der Zeitschritt in das Netz ein: ein Wert pro
        # Kanal, gleich für alle Pixel.
        h = h + self.temb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return self.shortcut(x) + h


class AttnBlock(nn.Module):
    """Self-Attention über alle Pixel mit einem Kopf (``attn_block`` im Original)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = _norm(channels)
        self.q = _conv1x1(channels, channels)
        self.k = _conv1x1(channels, channels)
        self.v = _conv1x1(channels, channels)
        self.proj_out = _conv1x1(channels, channels, zero=True)

    def forward(self, x: Tensor) -> Tensor:
        b, c, height, width = x.shape
        h = self.norm(x)
        # (B, C, H, W) nach (B, 1, H·W, C): ein Kopf, jeder Pixel ist ein Token.
        q, k, v = (proj(h).flatten(2).transpose(1, 2).unsqueeze(1) for proj in (self.q, self.k, self.v))
        # softmax(q kᵀ / sqrt(C)) v, Skalierung wie im Original (Standardwert von PyTorch).
        h = F.scaled_dot_product_attention(q, k, v)
        h = h.squeeze(1).transpose(1, 2).reshape(b, c, height, width)
        return x + self.proj_out(h)


class _Stage(nn.Module):
    """Ein ResBlock, optional gefolgt von Self-Attention."""

    def __init__(self, res: ResBlock, attn: AttnBlock | None) -> None:
        super().__init__()
        self.res = res
        self.attn = attn

    def forward(self, x: Tensor, temb: Tensor) -> Tensor:
        h = self.res(x, temb)
        return self.attn(h) if self.attn is not None else h


class UNet(nn.Module):
    """Rauschvorhersage-Netz ``eps_theta(x_t, t)`` der Baseline.

    Args:
        image_size: Kantenlänge der quadratischen Eingabe.
        base_channels: Kanäle der ersten Stufe (``ch`` im Original).
        channel_mult: Kanal-Multiplikator pro Stufe, eine Stufe pro Eintrag.
        num_res_blocks: ResBlocks pro Stufe im Abwärtspfad.
        attn_resolutions: Kantenlängen der Feature Maps mit Self-Attention.
        dropout: Dropout-Rate in jedem ResBlock.
        in_channels: Farbkanäle von Ein- und Ausgabe.
    """

    def __init__(
        self,
        image_size: int,
        base_channels: int,
        channel_mult: Sequence[int],
        num_res_blocks: int,
        attn_resolutions: Sequence[int],
        dropout: float,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        levels = len(channel_mult)
        resolutions = [image_size // 2**i for i in range(levels)]
        if image_size % 2 ** (levels - 1):
            raise ValueError(f"Bildgrösse {image_size} ist nicht durch 2^{levels - 1} teilbar")
        if unknown := sorted(set(attn_resolutions) - set(resolutions)):
            raise ValueError(f"Attention-Auflösungen {unknown} kommen nicht vor, vorhanden: {resolutions}")
        if base_channels % NORM_GROUPS:
            raise ValueError(f"Basiskanäle {base_channels} sind nicht durch {NORM_GROUPS} (GroupNorm) teilbar")

        self.image_size = image_size
        self.base_channels = base_channels
        temb_ch = 4 * base_channels

        self.temb_dense0 = _init(nn.Linear(base_channels, temb_ch))
        self.temb_dense1 = _init(nn.Linear(temb_ch, temb_ch))
        self.conv_in = _conv3x3(in_channels, base_channels)

        def stage(in_ch: int, out_ch: int, res: int) -> _Stage:
            attn = AttnBlock(out_ch) if res in attn_resolutions else None
            return _Stage(ResBlock(in_ch, out_ch, temb_ch, dropout), attn)

        # Abwärtspfad: Jeder Block legt seine Ausgabe als Skip-Verbindung ab,
        # auch die Eingangsfaltung und jedes Downsampling.
        self.down = nn.ModuleList()
        skip_channels = [base_channels]
        ch = base_channels
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                self.down.append(stage(ch, base_channels * mult, resolutions[level]))
                ch = base_channels * mult
                skip_channels.append(ch)
            if level != levels - 1:
                self.down.append(Downsample(ch))
                skip_channels.append(ch)

        self.mid = _Stage(ResBlock(ch, ch, temb_ch, dropout), AttnBlock(ch))
        self.mid_res2 = ResBlock(ch, ch, temb_ch, dropout)

        # Aufwärtspfad: Jeder ResBlock erhält eine Skip-Verbindung, angehängt
        # entlang der Kanäle. Darum ein Block mehr pro Stufe als im Abwärtspfad.
        # Begründung: Konkatenation statt Addition wie im Original (unet.py, Z. 132).
        self.up = nn.ModuleList()
        for level in reversed(range(levels)):
            for _ in range(num_res_blocks + 1):
                out_ch = base_channels * channel_mult[level]
                self.up.append(stage(ch + skip_channels.pop(), out_ch, resolutions[level]))
                ch = out_ch
            if level != 0:
                self.up.append(Upsample(ch))
        assert not skip_channels

        self.norm_out = _norm(ch)
        self.conv_out = _conv3x3(ch, in_channels, zero=True)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        """Sagt das Rauschen in ``x`` (Form ``(B, C, H, W)``) zum Zeitschritt ``t`` (Form ``(B,)``) vorher."""
        if t.ndim != 1 or t.shape[0] != x.shape[0]:
            raise ValueError(f"t muss die Form ({x.shape[0]},) haben, erhalten: {tuple(t.shape)}")
        temb = timestep_embedding(t, self.base_channels)
        temb = self.temb_dense1(F.silu(self.temb_dense0(temb)))

        hs = [self.conv_in(x)]
        for block in self.down:
            hs.append(block(hs[-1], temb) if isinstance(block, _Stage) else block(hs[-1]))

        h = self.mid_res2(self.mid(hs[-1], temb), temb)

        for block in self.up:
            h = block(torch.cat([h, hs.pop()], dim=1), temb) if isinstance(block, _Stage) else block(h)

        return self.conv_out(F.silu(self.norm_out(h)))


def build_model(cfg: dict[str, Any]) -> UNet:
    """Baut das U-Net aus einer Config von :func:`vdl.config.read_config`."""
    m = cfg["model"]
    return UNet(
        image_size=cfg["data"]["image_size"],
        base_channels=m["base_channels"],
        channel_mult=tuple(m["channel_mult"]),
        num_res_blocks=m["num_res_blocks"],
        attn_resolutions=tuple(m["attn_resolutions"]),
        dropout=m["dropout"],
    )


def count_parameters(model: nn.Module) -> int:
    """Anzahl trainierbarer Parameter."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _smoke_check() -> None:
    """Prüft Ausgabeform, Ausgabe bei Initialisierung und Abhängigkeit von ``t``.

    Dazu die beiden Modi von :func:`vdl.diffusion.predict_eps`: „true“ liefert
    genau ``model(x, t)`` (Baseline), bei „constant“ hängt die Ausgabe nicht
    von ``t`` ab (Vergleichsmodell).
    """
    from vdl.config import read_config
    from vdl.diffusion import predict_eps
    from vdl.report import fmt_count, fmt_sig

    cfg = read_config("baseline")
    torch.manual_seed(cfg["seed"])
    model = build_model(cfg).eval()
    print(f"U-Net der Baseline: {fmt_count(count_parameters(model))} trainierbare Parameter")

    # Die Null-Initialisierung macht die Ausgabe für jedes t genau 0. Die
    # Abhängigkeit von t lässt sich darum nur an einer Kopie mit leicht
    # gestörten Gewichten zeigen.
    perturbed = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in perturbed.parameters():
            p.add_(0.01 * torch.randn(p.shape, generator=gen))

    size, T = cfg["data"]["image_size"], cfg["diffusion"]["T"]
    x = torch.randn(2, 3, size, size, generator=gen)
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    failures = []
    for device in devices:
        xd = x.to(device)
        t_first = torch.zeros(2, dtype=torch.long, device=device)
        t_last = torch.full((2,), T - 1, dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.to(device)(xd, t_first)
            a = perturbed.to(device)(xd, t_first)
            b = perturbed(xd, t_last)
            true_last = predict_eps(perturbed, xd, t_last, "true")
            const_first = predict_eps(perturbed, xd, t_first, "constant")
            const_last = predict_eps(perturbed, xd, t_last, "constant")
        diff = (a - b).abs().max().item()
        checks = {
            "Form der Ausgabe gleich wie Eingabe": out.shape == xd.shape,
            "Ausgabe bei Initialisierung genau 0": bool((out == 0).all()),
            f"Ausgabe ändert sich mit t (max. Differenz {fmt_sig(diff)})": diff > 0,
            "predict_eps „true“ identisch mit model(x, t)": torch.equal(true_last, b),
            "predict_eps „constant“ hängt nicht von t ab": torch.equal(const_first, const_last),
        }
        for name, ok in checks.items():
            print(f"[{device}] {'ok    ' if ok else 'FEHLER'} {name}")
            if not ok:
                failures.append(f"{device}: {name}")
    if failures:
        raise SystemExit("Prüfung fehlgeschlagen: " + "; ".join(failures))


if __name__ == "__main__":
    _smoke_check()
