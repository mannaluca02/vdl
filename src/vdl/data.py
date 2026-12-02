"""Daten: Intel Image Classification laden, zuschneiden, Duplikate entfernen, aufteilen.

``python -m vdl.data`` baut den Bild-Cache in ``data/`` und schreibt die
versionierten Dateien nach ``results/data/``. Der Aufruf ist wiederholbar und
liefert bei gleicher Konfiguration dieselben Dateien.

Ablauf:

1. Rohdaten mit fixierter Revision laden. Eine lokale Kopie in ``data/raw/``
   wird wiederverwendet.
2. Jedes Bild quadratisch in der Mitte zuschneiden, dann mit Antialiasing auf
   ``data.image_size`` verkleinern (:func:`center_crop_resize`). Das
   Seitenverhältnis bleibt erhalten.
3. Duplikate suchen (:func:`find_duplicate_pairs`). Trainingsbilder, die einem
   Testbild gleichen, werden entfernt. Innerhalb der Trainingsdaten bleibt pro
   Gruppe ein Bild.
4. Die verbleibenden Trainingsbilder stratifiziert in Train und Val aufteilen.
   Das Testset bleibt unverändert.

Im Training liegen die Bilder als ``float32`` in [-1, 1] vor (:func:`to_model`),
wie bei Ho et al. (2020). Die Umkehrung :func:`to_uint8` bringt echte und
erzeugte Bilder auf denselben Weg zur Evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import Tensor
from torch.utils.data import Dataset

from vdl.config import read_config
from vdl.report import (
    DATA_EDA_FILE,
    DATA_FIGURES,
    DUP_PAIR_COLUMNS,
    DUP_PAIRS_FILE,
    MANIFEST_FILE,
    data_results_dir,
    load_manifest,
    repo_root,
)

__all__ = [
    "CLASSES",
    "DATASET_ID",
    "DATASET_REVISION",
    "ImageDataset",
    "center_crop_resize",
    "load_split",
    "prepare",
    "to_model",
    "to_uint8",
]

DATASET_ID = "sfarrukhm/intel-image-classification"
DATASET_REVISION = "9746c77ca1603c13fa75a2cbed309a09874d6e47"
CLASSES: tuple[str, ...] = ("buildings", "forest", "glacier", "mountain", "sea", "street")
ORIG_SPLITS: tuple[str, ...] = ("train", "test")

# Nahe Duplikate. Zwei Merkmale auf dem Zuschnitt in Graustufen:
# - Gradientenkorrelation: Korrelation der Helligkeitsdifferenzen zwischen
#   Nachbarpixeln, ohne einen Rand von GRAD_MARGIN Pixeln. Unabhängig von
#   Helligkeit und Kontrast, flache Flächen wie Himmel tragen nichts bei. Ohne
#   den Rand gleichen sich Bilder mit Fotorahmen nicht mehr allein wegen des Rahmens.
# - dHash-Abstand: Hamming-Abstand der 64-Bit-Differenz-Hashes (9 × 8 Pixel),
#   misst die grobe Bildstruktur.
# Ein Paar gilt als Duplikat bei hoher Korrelation allein oder bei mittlerer
# Korrelation zusammen mit kleinem dHash-Abstand. Die Schwellen sind an den
# Paaren nahe der Grenze visuell geprüft (Notebook, Preprocessing).
GRAD_MARGIN = 6
DUP_MIN_CORR = 0.85
DUP_MIN_CORR_WITH_HASH = 0.45
DUP_MAX_DHASH = 10
# Paare ab dieser Korrelation landen in pairs.csv, damit die Wahl der
# Schwellen im Notebook nachvollziehbar ist.
CANDIDATE_MIN_CORR = 0.4

# Graustufenbild: Kein Pixel des Zuschnitts weicht zwischen den Farbkanälen um
# mehr als diesen Wert ab. Die Verteilung hat bei 0 eine Spitze und danach eine Lücke.
GRAYSCALE_MAX_CHANNEL_DIFF = 2


def raw_dir() -> Path:
    """Lokale Kopie der Rohdaten (``save_to_disk``-Format)."""
    return repo_root() / "data" / "raw" / "intel-image-classification"


def cache_path(image_size: int) -> Path:
    """Bild-Cache nach Zuschnitt und Verkleinerung."""
    return repo_root() / "data" / f"intel{image_size}_{DATASET_REVISION[:7]}.npz"


# --------------------------------------------------------------------------
# Rohdaten
# --------------------------------------------------------------------------


def _check_revision(ds: Any) -> None:
    """Prüft, dass jede Datei der Rohdaten aus :data:`DATASET_REVISION` stammt."""
    for split in ORIG_SPLITS:
        files = ds[split].info.download_checksums or {}
        if not files:
            raise ValueError(f"Rohdaten, Split „{split}“: keine Quelldateien vermerkt, Revision nicht prüfbar")
        if wrong := [f for f in files if f"@{DATASET_REVISION}/" not in f]:
            raise ValueError(
                f"Rohdaten, Split „{split}“: {len(wrong)} Dateien stammen nicht aus Revision "
                f"{DATASET_REVISION}, z. B. {wrong[0]}"
            )
        names = tuple(ds[split].features["label"].names)
        if names != CLASSES:
            raise ValueError(f"Rohdaten, Split „{split}“: unerwartete Klassen {names}")


def load_raw() -> dict[str, Any]:
    """Lädt die Rohdaten (Splits „train“ und „test“) mit fixierter Revision.

    Eine vorhandene Kopie in :func:`raw_dir` wird wiederverwendet, sonst wird
    von HuggingFace geladen und die Kopie angelegt. Die Bilder bleiben
    undekodiert (Bytes und Dateiname).
    """
    from datasets import Image as HFImage
    from datasets import load_dataset, load_from_disk

    path = raw_dir()
    if path.is_dir():
        ds = load_from_disk(str(path))
    else:
        ds = load_dataset(DATASET_ID, revision=DATASET_REVISION)
        # Erst in ein Nachbarverzeichnis schreiben, dann umbenennen: Ein
        # abgebrochener Download hinterlässt so keine halbe Kopie, die als fertig gälte.
        partial = path.with_name(path.name + ".partial")
        ds.save_to_disk(str(partial))
        partial.rename(path)
    if missing := [s for s in ORIG_SPLITS if s not in ds]:
        raise ValueError(f"Rohdaten: Splits fehlen: {missing}")
    _check_revision(ds)
    return {s: ds[s].cast_column("image", HFImage(decode=False)) for s in ORIG_SPLITS}


# --------------------------------------------------------------------------
# Zuschnitt und Wertebereich
# --------------------------------------------------------------------------


def center_crop_box(width: int, height: int) -> tuple[int, int, int, int]:
    """Quadrat ``(links, oben, rechts, unten)`` mit Kante ``min(width, height)`` in der Bildmitte."""
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return left, top, left + side, top + side


def center_crop_resize(img: Image.Image, size: int) -> np.ndarray:
    """Schneidet ein Quadrat aus der Bildmitte und verkleinert es auf ``size`` × ``size``.

    Erst wird halbiert (``BOX``), solange die Kante mindestens ``2 * size``
    misst, dann mit ``BICUBIC`` auf die Zielgrösse gebracht. Das ist die
    Verkleinerung mit Antialiasing aus ``center_crop_arr`` in guided-diffusion
    (Dhariwal & Nichol 2021). Dort wird erst verkleinert und dann
    zugeschnitten, hier umgekehrt, damit nur ein Quadrat skaliert wird.

    Returns:
        ``uint8``-Array der Form ``(size, size, 3)``.
    """
    img = img.convert("RGB").crop(center_crop_box(*img.size))
    if img.size[0] != img.size[1]:
        raise RuntimeError(f"Zuschnitt ist nicht quadratisch: {img.size}")
    while img.size[0] >= 2 * size:
        img = img.resize((img.size[0] // 2,) * 2, resample=Image.Resampling.BOX)
    img = img.resize((size, size), resample=Image.Resampling.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def to_model(images: np.ndarray | Tensor) -> Tensor:
    """``uint8`` (``HWC`` oder ``NHWC``) nach ``float32`` (``CHW`` oder ``NCHW``) in [-1, 1]."""
    x = torch.as_tensor(images)
    if x.dtype != torch.uint8:
        raise TypeError(f"erwartet uint8, erhalten: {x.dtype}")
    return (x.movedim(-1, -3).float() / 127.5 - 1.0).contiguous()


def to_uint8(x: Tensor) -> np.ndarray:
    """Umkehrung von :func:`to_model`: [-1, 1] (``CHW``/``NCHW``) nach ``uint8`` (``HWC``/``NHWC``).

    Werte ausserhalb von [-1, 1] werden abgeschnitten, dann wird gerundet.
    Echte und erzeugte Bilder laufen so durch dieselbe Umrechnung.

    Raises:
        ValueError: bei NaN oder inf, damit ein divergierter Sampler nicht als
            schwarzes Bild in die Evaluation gelangt.
    """
    x = x.detach().float().cpu()
    if not torch.isfinite(x).all():
        raise ValueError("Bilder enthalten NaN oder inf, der Sampler ist vermutlich divergiert")
    x = ((x.clamp(-1.0, 1.0) + 1.0) * 127.5).round()
    return x.to(torch.uint8).movedim(-3, -1).numpy()


# --------------------------------------------------------------------------
# Duplikate
# --------------------------------------------------------------------------


def _grey(images: np.ndarray) -> np.ndarray:
    return images.astype(np.float32).mean(axis=-1)


def dhash(images: np.ndarray) -> np.ndarray:
    """64-Bit-Differenz-Hash pro Bild: Helligkeitsgefälle zwischen Nachbarn auf 9 × 8 Pixeln."""
    out = np.empty(len(images), dtype=np.uint64)
    for k, img in enumerate(images):
        grey = Image.fromarray(img).convert("L").resize((9, 8), resample=Image.Resampling.BOX)
        px = np.asarray(grey, dtype=np.int16)
        out[k] = np.packbits((px[:, 1:] > px[:, :-1]).ravel()).view(">u8")[0]
    return out


def gradient_features(images: np.ndarray) -> Tensor:
    """Normierte Helligkeitsdifferenzen zwischen Nachbarpixeln, eine Zeile pro Bild.

    Das Skalarprodukt zweier Zeilen ist die Gradientenkorrelation.
    """
    g = _grey(images[:, GRAD_MARGIN:-GRAD_MARGIN, GRAD_MARGIN:-GRAD_MARGIN])
    f = np.concatenate([np.diff(g, axis=1).reshape(len(g), -1), np.diff(g, axis=2).reshape(len(g), -1)], axis=1)
    f -= f.mean(axis=1, keepdims=True)
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)
    return torch.from_numpy(f)


def find_duplicate_pairs(images: np.ndarray, md5: list[str], chunk: int = 1024) -> pd.DataFrame:
    """Alle Bildpaare ``i < j`` mit Gradientenkorrelation ab :data:`CANDIDATE_MIN_CORR` oder gleichen Pixeln.

    Returns:
        Tabelle mit ``i, j, grad_corr, dhash_dist, exact, duplicate``.
        ``duplicate`` wendet die Schwellen dieses Moduls an, ``exact`` heisst
        gleiche dekodierte Pixel.
    """
    feats = gradient_features(images)
    hashes = dhash(images)
    pairs = []
    for start in range(0, len(feats), chunk):
        corr = feats[start : start + chunk] @ feats.T
        i, j = torch.nonzero(corr >= CANDIDATE_MIN_CORR, as_tuple=True)
        keep = i + start < j
        pairs.append(np.stack([(i[keep] + start).numpy(), j[keep].numpy()], axis=1))
    by_md5: dict[str, list[int]] = {}
    for k, h in enumerate(md5):
        by_md5.setdefault(h, []).append(k)
    exact = {(a, b) for ks in by_md5.values() for n, a in enumerate(ks) for b in ks[n + 1 :]}
    ij = np.unique(np.concatenate([*pairs, np.array(sorted(exact), dtype=np.int64).reshape(-1, 2)]), axis=0)

    df = pd.DataFrame({"i": ij[:, 0], "j": ij[:, 1]})
    f = feats.numpy()
    corr = (f[df["i"]] * f[df["j"]]).sum(axis=1)
    df["dhash_dist"] = np.bitwise_count(hashes[df["i"]] ^ hashes[df["j"]]).astype(int)
    df["exact"] = [(a, b) in exact for a, b in zip(df["i"], df["j"], strict=True)]
    # Entschieden wird auf der ungerundeten Korrelation, gerundet wird nur für die Datei.
    df["duplicate"] = (
        df["exact"] | (corr >= DUP_MIN_CORR) | ((corr >= DUP_MIN_CORR_WITH_HASH) & (df["dhash_dist"] <= DUP_MAX_DHASH))
    )
    df.insert(2, "grad_corr", corr.round(4))
    return df


def _groups(n: int, pairs: pd.DataFrame) -> np.ndarray:
    """Verbindet Duplikatpaare zu Gruppen (Union-Find). Gibt pro Bild den kleinsten Index der Gruppe zurück."""
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return int(a)

    for a, b in pairs.loc[pairs["duplicate"], ["i", "j"]].itertuples(index=False):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(a) for a in range(n)])


# --------------------------------------------------------------------------
# Aufbereitung
# --------------------------------------------------------------------------


def _decode_all(raw: dict[str, Any], size: int) -> tuple[pd.DataFrame, np.ndarray, list[str], dict[str, bytes]]:
    """Dekodiert alle Bilder, sortiert nach Split, Klasse und Dateinummer.

    Gibt auch die JPEG-Bytes pro Bild zurück, für die Abbildungen der Originale.
    """
    rows, crops, md5, originals = [], [], [], {}
    for split in ORIG_SPLITS:
        for rec in raw[split]:
            img = Image.open(io.BytesIO(rec["image"]["bytes"]))
            image_id = f"{split}/{CLASSES[rec['label']]}/{rec['image']['path']}"
            rows.append(
                {"id": image_id, "label": rec["label"], "orig_split": split, "width": img.width, "height": img.height}
            )
            md5.append(hashlib.md5(np.asarray(img.convert("RGB")).tobytes()).hexdigest())
            crops.append(center_crop_resize(img, size))
            originals[image_id] = rec["image"]["bytes"]
    df = pd.DataFrame(rows)
    def sort_key(k: int) -> tuple[int, int, int]:
        return ORIG_SPLITS.index(df.at[k, "orig_split"]), int(df.at[k, "label"]), int(Path(df.at[k, "id"]).stem)

    order = sorted(range(len(df)), key=sort_key)
    df = df.iloc[order].reset_index(drop=True)
    return df, np.stack(crops)[order], [md5[k] for k in order], originals


def _assign_splits(df: pd.DataFrame, groups: np.ndarray, val_fraction: float, seed: int) -> pd.Series:
    """Test bleibt Test. Train-Bilder mit einem Testbild in der Gruppe und alle bis auf das erste
    Train-Bild jeder Gruppe werden „duplicate“. Der Rest wird stratifiziert in Train und Val geteilt."""
    split = pd.Series("train", index=df.index)
    split[df["orig_split"] == "test"] = "test"
    is_train = df["orig_split"] == "train"
    groups_with_test = set(groups[(~is_train).to_numpy()])
    first_train = pd.Series(df.index[is_train]).groupby(groups[is_train.to_numpy()]).min()
    for k in df.index[is_train]:
        if groups[k] in groups_with_test or first_train[groups[k]] != k:
            split[k] = "duplicate"
    kept = df.index[split == "train"]
    _, val = train_test_split(kept, test_size=val_fraction, random_state=seed, stratify=df.loc[kept, "label"])
    split[val] = "val"
    return split


def _original(originals: dict[str, bytes], image_id: str) -> Image.Image:
    return Image.open(io.BytesIO(originals[image_id])).convert("RGB")


def _figure_examples(df: pd.DataFrame, originals: dict[str, bytes], per_class: int = 2) -> Figure:
    """Die ersten ``per_class`` Trainingsbilder pro Klasse (kleinste Dateinummer), im Original."""
    fig = Figure(figsize=(1.6 * len(CLASSES), 1.7 * per_class))
    axes = fig.subplots(per_class, len(CLASSES), squeeze=False)
    for c, name in enumerate(CLASSES):
        ids = df.loc[(df["orig_split"] == "train") & (df["label"] == c), "id"].head(per_class)
        for r, image_id in enumerate(ids):
            ax = axes[r, c]
            ax.imshow(_original(originals, image_id))
            ax.set_axis_off()
            if r == 0:
                ax.set_title(name)
    fig.tight_layout()
    return fig


def _figure_crop(df: pd.DataFrame, originals: dict[str, bytes], size: int, n: int = 4) -> Figure:
    """Die am stärksten nicht quadratischen Bilder: Original mit Zuschnitt, Resultat, und zum
    Vergleich die verzerrende Verkleinerung ohne Zuschnitt."""
    ratio = df["height"] / df["width"]
    ids = df.loc[ratio.sort_values().index, "id"].head(n).tolist()
    fig = Figure(figsize=(7.5, 2.0 * n))
    axes = fig.subplots(n, 3, squeeze=False)
    titles = ("Original mit Zuschnitt", f"Zuschnitt, {size} × {size}", f"ohne Zuschnitt (verzerrt), {size} × {size}")
    for r, image_id in enumerate(ids):
        img = _original(originals, image_id)
        box = center_crop_box(*img.size)
        axes[r, 0].imshow(img)
        axes[r, 0].add_patch(Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False, ec="#D55E00", lw=2))
        axes[r, 0].set_ylabel(f"{img.width} × {img.height}")
        axes[r, 1].imshow(center_crop_resize(img, size))
        axes[r, 2].imshow(np.asarray(img.resize((size, size), resample=Image.Resampling.BICUBIC)))
        for c, ax in enumerate(axes[r]):
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=9)
    fig.tight_layout()
    return fig


def _figure_border_pairs(pairs: pd.DataFrame, images: np.ndarray, n: int = 8, per_row: int = 4) -> Figure:
    """Paare nahe der Entscheidungsgrenze, jedes Paar nebeneinander.

    Oben die am knappsten erkannten Duplikate, unten die am knappsten
    verworfenen Paare, beide mit dHash-Abstand bis :data:`DUP_MAX_DHASH`.
    """
    near = pairs[~pairs["exact"]]
    blocks = (
        ("Knapp als Duplikat erkannt (Trainingsbild wird entfernt)", near[near["duplicate"]].nsmallest(n, "grad_corr")),
        (
            "Knapp verworfen (beide Bilder bleiben)",
            near[~near["duplicate"] & (near["dhash_dist"] <= DUP_MAX_DHASH)].nlargest(n, "grad_corr"),
        ),
    )
    rows = -(-n // per_row)
    # Pro Paar zwei Bildspalten, dazwischen eine schmale Lücke als Trenner.
    ratios = [r for k in range(per_row) for r in ((1, 1, 0.25) if k < per_row - 1 else (1, 1))]
    # Breite und Höhe so, dass die quadratischen Bilder die Fläche füllen (Bildkante etwa 1.15 Zoll).
    edge = 1.15
    fig = Figure(figsize=(edge * sum(ratios) + 0.1, 2 * (edge * 1.3 * rows + 0.45)))
    for subfig, (label, block) in zip(fig.subfigures(2, 1, hspace=0.04), blocks, strict=True):
        subfig.suptitle(label, x=0.01, ha="left", fontsize=11, fontweight="bold")
        grid = subfig.add_gridspec(
            rows, len(ratios), width_ratios=ratios, wspace=0.04, hspace=0.25,
            left=0.005, right=0.995, top=0.86, bottom=0.0,
        )
        for k in range(rows * per_row):
            r, q = divmod(k, per_row)
            left, right = subfig.add_subplot(grid[r, 3 * q]), subfig.add_subplot(grid[r, 3 * q + 1])
            for ax in (left, right):
                ax.set_axis_off()
            if k >= len(block):
                continue
            row = block.iloc[k]
            left.imshow(images[int(row["i"])])
            right.imshow(images[int(row["j"])])
            # Titel mittig über dem Paar: rechter Rand der linken Achse plus halbe Lücke
            left.set_title(f"r = {row['grad_corr']:.2f},  d = {int(row['dhash_dist'])}", x=1.02, fontsize=9)
    return fig


def prepare(config: str = "baseline") -> pd.DataFrame:
    """Baut Bild-Cache und versionierte Dateien. Gibt das Manifest zurück."""
    cfg = read_config(config)["data"]
    size = int(cfg["image_size"])
    raw = load_raw()
    df, images, md5, originals = _decode_all(raw, size)

    gray_diff = np.abs(np.diff(images.astype(np.int16), axis=-1)).max(axis=(1, 2, 3))
    df["grayscale"] = gray_diff <= GRAYSCALE_MAX_CHANNEL_DIFF
    channel_means = images.reshape(len(images), -1, 3).mean(axis=1).round(1)
    for c, name in enumerate(("mean_r", "mean_g", "mean_b")):
        df[name] = channel_means[:, c]
    pairs = find_duplicate_pairs(images, md5)
    groups = _groups(len(df), pairs)
    sizes = pd.Series(groups).value_counts()
    df["dup_group"] = [df.at[g, "id"] if sizes[g] > 1 else "" for g in groups]
    df["split"] = _assign_splits(df, groups, float(cfg["val_fraction"]), int(cfg["split_seed"]))

    cache = cache_path(size)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, images=images, ids=df["id"].to_numpy(dtype=str))

    out = data_results_dir()
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / MANIFEST_FILE, index=False)
    pair_table = pairs.assign(id_a=df["id"].to_numpy()[pairs["i"]], id_b=df["id"].to_numpy()[pairs["j"]])
    pair_table[list(DUP_PAIR_COLUMNS)].to_csv(out / DUP_PAIRS_FILE, index=False)

    train_images = images[(df["split"] == "train").to_numpy()]
    train = to_model(train_images)
    eda = {
        "dataset_id": DATASET_ID,
        "revision": DATASET_REVISION,
        "image_size": size,
        "train_value_min": float(train.min()),
        "train_value_max": float(train.max()),
        # Häufigkeit jedes Pixelwerts 0 bis 255 pro Kanal im Train-Split
        "train_pixel_hist": {
            name: np.bincount(train_images[..., c].ravel(), minlength=256).tolist()
            for c, name in enumerate(("r", "g", "b"))
        },
    }
    (out / DATA_EDA_FILE).write_text(json.dumps(eda) + "\n", encoding="utf-8")

    figures = {
        "examples": _figure_examples(df, originals),
        "crop": _figure_crop(df, originals, size),
        "border_pairs": _figure_border_pairs(pairs, images),
    }
    for name, fig in figures.items():
        dpi = 130 if name == "border_pairs" else 96  # kleine 64-Pixel-Bilder brauchen mehr Auflösung
        fig.savefig(out / DATA_FIGURES[name], dpi=dpi, bbox_inches="tight", pil_kwargs={"quality": 85})
    return df


# --------------------------------------------------------------------------
# Laden für Training und Evaluation
# --------------------------------------------------------------------------


def load_split(split: str, image_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Bilder (``uint8``, ``NHWC``) und Klassen eines Splits aus dem Cache.

    ``split`` ist „train“, „val“ oder „test“.

    Raises:
        FileNotFoundError: wenn der Cache fehlt (dann ``python -m vdl.data``).
        ValueError: bei unbekanntem Split oder wenn Cache und Manifest nicht zusammenpassen.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"unbekannter Split „{split}“, erlaubt: train, val, test")
    path = cache_path(image_size)
    if not path.is_file():
        raise FileNotFoundError(f"Bild-Cache fehlt: {path}. Erst `python -m vdl.data` ausführen.")
    manifest = load_manifest()
    with np.load(path) as cache:
        if not np.array_equal(cache["ids"], manifest["id"].to_numpy()):
            raise ValueError(f"{path} passt nicht zu {MANIFEST_FILE}. `python -m vdl.data` erneut ausführen.")
        mask = (manifest["split"] == split).to_numpy()
        return cache["images"][mask], manifest.loc[mask, "label"].to_numpy()


class ImageDataset(Dataset):
    """Bilder eines Splits als ``float32``-Tensor ``(3, H, W)`` in [-1, 1].

    Horizontaler Flip mit Wahrscheinlichkeit 0.5 nur für „train“ und nur bei
    ``data.hflip``. Der Zufall kommt aus dem globalen Torch-Generator, der Seed
    des Laufs macht ihn reproduzierbar.
    """

    def __init__(self, split: str, cfg: dict[str, Any]) -> None:
        self.images, self.labels = load_split(split, int(cfg["data"]["image_size"]))
        self.hflip = split == "train" and bool(cfg["data"]["hflip"])

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tensor:
        x = to_model(self.images[idx])
        if self.hflip and torch.rand(()) < 0.5:
            x = x.flip(-1)
        return x


def main() -> None:
    parser = argparse.ArgumentParser(description="Bild-Cache und Datensplits erzeugen.")
    parser.add_argument("--config", default="baseline", help="Name der Konfiguration in configs/")
    args = parser.parse_args()
    df = prepare(args.config)
    counts = df["split"].value_counts()
    print("Splits: " + ", ".join(f"{s} {counts.get(s, 0)}" for s in ("train", "val", "test", "duplicate")))
    print(f"Cache: {cache_path(read_config(args.config)['data']['image_size'])}")
    print(f"Dateien: {data_results_dir()}")


if __name__ == "__main__":
    main()
