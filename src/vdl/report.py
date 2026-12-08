"""Report-Helfer: Zahlenformatierung, Laden der Resultate und Abbildungen.

Jede Zahl im Bericht-Notebook stammt aus einer Resultatdatei und wird mit
:func:`fmt_pm`, :func:`fmt_sig` oder :func:`fmt_count` formatiert. Die Folien
verwenden dieselben Funktionen.

Format der Resultatdateien
--------------------------
Ein Verzeichnis pro Lauf, ``results/<run>/``, benannt als ``<config>_s<seed>``
(z. B. ``baseline_s0``). Alle Dateien sind klein und in git versioniert.

===================  =========================================================  ======
Datei                Inhalt                                                     Issue
===================  =========================================================  ======
<run>/config.json    die aufgelöste Konfiguration, mit der der Lauf trainiert   #9
                     wurde
<run>/history.csv    eine Zeile pro geloggtem Schritt, Spalten ``step, epoch,   #9
                     train_loss, val_loss``, weitere Spalten erlaubt.
                     ``step`` und ``epoch`` sind immer gefüllt, Loss-Spalten
                     dürfen leer sein (Validierung nur alle paar hundert
                     Schritte)
<run>/metrics.json   flaches Dict der skalaren Metriken (KID mit Streuung,      #10
                     Bezugspunkte, Sampling-Laufzeit), Schlüssel siehe
                     ``results/README.md``
<run>/mse_per_t.csv  MSE der Rauschvorhersage pro Zeitschritt, Spalten ``t,     #10
                     mse, mse_se`` (``mse_se``: Standardfehler über die
                     ausgewerteten Bilder)
<run>/grid.png       festes, nicht ausgewähltes Raster erzeugter Bilder         #10
<run>/colors.csv     mittlere Farbe pro erzeugtem Bild, Spalten ``mean_r,       #15
                     mean_g, mean_b`` (0 bis 255, wie im Manifest)
checks.json          Liste der Korrektheitschecks, je ein Objekt mit ``name,    #11
                     expected, observed, passed``, weitere Schlüssel erlaubt
checks_overfit.jpg   Loss-Kurve und Samples des Overfit-Checks                  #11
diffusion_forward    drei Val-Bilder, nach Gl. 4 verrauscht bei festen          #14
.jpg                 Zeitschritten
data/manifest.csv    eine Zeile pro Rohbild, Spalten ``id, label,               #6
                     orig_split, width, height, grayscale, mean_r, mean_g,
                     mean_b, dup_group, split`` (Mittelwerte pro Kanal im
                     Zuschnitt, 0 bis 255).
                     ``split`` ist train, val, test oder duplicate
data/pairs.csv       Kandidatenpaare der Duplikatsuche, Spalten ``id_a, id_b,   #6
                     grad_corr, dhash_dist, exact, duplicate``
data/eda.json        Datensatz, Revision, Bildgrösse, Wertebereich der          #6
                     Trainingsdaten nach der Umrechnung, Histogramm der
                     Pixelwerte pro Kanal im Train-Split
data/*.jpg           Beispielbilder, Zuschnitt, Duplikatpaare an der Grenze     #6
===================  =========================================================  ======

``data/`` ist kein Lauf und erscheint nicht in :func:`list_runs`.

Die Ladefunktionen werfen :class:`FileNotFoundError`, wenn ein Lauf oder eine
Datei fehlt. Das Notebook prüft zuerst :func:`run_exists` bzw.
:func:`checks_exist` und ruft sonst :func:`pending` auf. Ein fehlendes Resultat
bleibt so sichtbar und wird nie durch einen Ersatzwert verdeckt.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

CONFIG_FILE = "config.json"
HISTORY_FILE = "history.csv"
METRICS_FILE = "metrics.json"
MSE_FILE = "mse_per_t.csv"
GRID_FILE = "grid.png"
COLORS_FILE = "colors.csv"
CHECKS_FILE = "checks.json"
CHECKS_FIGURE = "checks_overfit.jpg"
FORWARD_FIGURE = "diffusion_forward.jpg"
DATA_RESULTS = "data"
MANIFEST_FILE = "manifest.csv"
DUP_PAIRS_FILE = "pairs.csv"
DATA_EDA_FILE = "eda.json"
DATA_FIGURES: dict[str, str] = {
    "examples": "examples.jpg",
    "crop": "crop.jpg",
    "border_pairs": "border_pairs.jpg",
}

HISTORY_COLUMNS: tuple[str, ...] = ("step", "epoch", "train_loss", "val_loss")
HISTORY_COMPLETE_COLUMNS: tuple[str, ...] = ("step", "epoch")
MSE_COLUMNS: tuple[str, ...] = ("t", "mse", "mse_se")
COLOR_COLUMNS: tuple[str, ...] = ("mean_r", "mean_g", "mean_b")
CHECK_KEYS: tuple[str, ...] = ("name", "expected", "observed", "passed")
MANIFEST_COLUMNS: tuple[str, ...] = (
    "id",
    "label",
    "orig_split",
    "width",
    "height",
    "grayscale",
    "mean_r",
    "mean_g",
    "mean_b",
    "dup_group",
    "split",
)
DUP_PAIR_COLUMNS: tuple[str, ...] = ("id_a", "id_b", "grad_corr", "dhash_dist", "exact", "duplicate")
SPLITS: tuple[str, ...] = ("train", "val", "test", "duplicate")

# Anzeigenamen der Spalten für Achsen und Legenden. Spalten ohne Eintrag
# erscheinen unter ihrem Spaltennamen.
COLUMN_LABELS: dict[str, str] = {
    "step": "Trainingsschritt",
    "epoch": "Epoche",
    "train_loss": "Trainings-Loss",
    "val_loss": "Validierungs-Loss",
    "t": "Zeitschritt t",
    "mse": "MSE der Rauschvorhersage",
}

# Liegt die führende Ziffer bei 10**4 oder darüber oder bei 10**-4 oder
# darunter, wird mit Zehnerpotenz geschrieben.
SCI_EXPONENT_LIMIT = 4

# Okabe-Ito-Palette: auch bei Farbsehschwäche unterscheidbar.
PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#F0E442",
    "#000000",
)

_SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


# --------------------------------------------------------------------------
# Zahlenformatierung
# --------------------------------------------------------------------------


def _to_float(x: Any, what: str) -> float:
    try:
        f = float(x)
    except (OverflowError, TypeError, ValueError) as err:
        raise ValueError(f"{what} muss eine reelle Zahl sein: {err}") from err
    if not math.isfinite(f):
        raise ValueError(f"{what} muss endlich sein, erhalten: {x!r}")
    return f


def _to_decimal(x: float) -> Decimal:
    # repr() liefert die kürzeste Zeichenkette, die exakt zurückkonvertiert.
    # Damit bleibt 35.5 auch 35.5 und wird nicht zu 35.4999…
    return Decimal(repr(float(x)))


def _quantize(x: Decimal, place: int) -> Decimal:
    """Rundet ``x`` kaufmännisch auf ein Vielfaches von ``10**place``."""
    q = x.quantize(Decimal(1).scaleb(place), rounding=ROUND_HALF_UP)
    return abs(q) if q == 0 else q  # verhindert „-0.000“


def _plain(x: Decimal, place: int) -> str:
    """Schreibt ``x`` (bereits auf ``10**place`` gerundet) ohne Exponent."""
    return f"{x:.{max(0, -place)}f}"


def _join(rounded: Sequence[Decimal], place: int, unit: str) -> str:
    """Setzt gerundete Zahlen mit „±“ zusammen, bei Bedarf mit Zehnerpotenz."""
    exponents = [d.adjusted() for d in rounded if d != 0]
    shared = max(exponents) if exponents else 0
    pair = len(rounded) > 1
    if abs(shared) >= SCI_EXPONENT_LIMIT:
        m_place = place - shared
        body = " ± ".join(_plain(_quantize(d.scaleb(-shared), m_place), m_place) for d in rounded)
        text = f"({body})" if pair else body
        text = f"{text} × 10{str(shared).translate(_SUPERSCRIPT)}"
        return f"{text} {unit}" if unit else text
    body = " ± ".join(_plain(d, place) for d in rounded)
    if unit:
        return f"({body}) {unit}" if pair else f"{body} {unit}"
    return body


def _last_digit_place(unc: Decimal) -> int:
    """Zehnerpotenz der letzten signifikanten Stelle von ``unc`` (PDG-Regel).

    Massgebend sind die ersten drei Ziffern der Unsicherheit, abgeschnitten und
    nicht gerundet (0.3546 zählt als 354): 100 bis 354 behält zwei
    signifikante Stellen, 355 bis 949 eine, 950 bis 999 wird auf 1000
    aufgerundet und behält zwei (aus 0.96 wird 1.0).

    Quelle: Particle Data Group, Navas et al. (2024), *Review of Particle
    Physics*, Introduction, Abschnitt „Rounding“, Phys. Rev. D 110, 030001.
    """
    exponent = unc.adjusted()
    lead3 = int(unc.scaleb(2 - exponent))  # int() schneidet die Nachkommastellen ab
    n_sig = 2 if lead3 <= 354 else 1
    # Bei 950 bis 999 rundet eine signifikante Stelle beim alten Exponenten
    # auf „10“ auf. Das ist die zweistellige Form beim nächsten Exponenten.
    return exponent - n_sig + 1


def fmt_pm(value: float, unc: float, *, unit: str = "") -> str:
    """Formatiert ``value ± unc``, die Unsicherheit gerundet nach der PDG-Regel.

    Die Unsicherheit behält eine oder zwei signifikante Stellen (Regel siehe
    :func:`_last_digit_place`), der Wert wird auf dieselbe Dezimalstelle
    gerundet. Gerundet wird kaufmännisch mit ``Decimal``, nicht mit ``round()``,
    das halbe Einheiten zur geraden Zahl rundet. Sehr grosse oder kleine Zahlen
    teilen eine Zehnerpotenz.

    >>> fmt_pm(0.031274, 0.00043)
    '0.0313 ± 0.0004'
    >>> fmt_pm(0.031274, 0.00013)
    '0.03127 ± 0.00013'
    >>> fmt_pm(12.345, 0.96)
    '12.3 ± 1.0'
    >>> fmt_pm(1234.5, 35.5)
    '1230 ± 40'
    >>> fmt_pm(0.5, 0.3546)
    '0.50 ± 0.35'
    >>> fmt_pm(3.1e-5, 4e-7)
    '(3.10 ± 0.04) × 10⁻⁵'
    >>> fmt_pm(1.82, 0.05, unit="s")
    '(1.82 ± 0.05) s'

    Raises:
        ValueError: wenn ``value`` nicht endlich ist oder ``unc`` nicht endlich
            oder nicht positiv ist. Eine Zahl ohne Unsicherheit darf nicht so
            dargestellt werden, als hätte sie eine. Dafür gibt es
            :func:`fmt_sig`.
    """
    value_f = _to_float(value, "Wert")
    unc_f = _to_float(unc, "Unsicherheit")
    if unc_f <= 0:
        raise ValueError(f"Unsicherheit muss > 0 sein, erhalten: {unc!r}")

    # Lokaler Kontext mit grosser Genauigkeit: quantize() würde sonst
    # scheitern, wenn Wert und Unsicherheit mehr als 28 Grössenordnungen
    # auseinanderliegen.
    with localcontext() as ctx:
        ctx.prec = 700
        v, u = _to_decimal(value_f), _to_decimal(unc_f)
        place = _last_digit_place(u)
        return _join([_quantize(v, place), _quantize(u, place)], place, unit)


def fmt_sig(value: float, sig: int = 3, *, unit: str = "") -> str:
    """Formatiert eine Zahl ohne Unsicherheit auf ``sig`` signifikante Stellen.

    Für Grössen, die keine Unsicherheit haben oder für die keine vorliegt.
    Gleiche Rundung und Zehnerpotenz-Schwelle wie :func:`fmt_pm`. Für exakte
    Ganzzahlen wie eine Parameterzahl gibt es :func:`fmt_count`.

    >>> fmt_sig(0.0123456)
    '0.0123'
    >>> fmt_sig(9.996)
    '10.0'
    >>> fmt_sig(12.5, sig=2, unit="s")
    '13 s'
    >>> fmt_sig(35714115)
    '3.57 × 10⁷'

    Raises:
        ValueError: wenn ``value`` nicht endlich ist oder ``sig < 1``.
    """
    value_f = _to_float(value, "Wert")
    if not isinstance(sig, int) or sig < 1:
        raise ValueError(f"sig muss eine ganze Zahl >= 1 sein, erhalten: {sig!r}")
    if value_f == 0:
        return f"0 {unit}" if unit else "0"
    with localcontext() as ctx:
        ctx.prec = 700
        v = _to_decimal(value_f)
        place = v.adjusted() - sig + 1
        v_r = _quantize(v, place)
        if v_r.adjusted() > v.adjusted():  # 9.996 wird zu 10.0, nicht 10.00
            place += 1
            v_r = _quantize(v, place)
        return _join([v_r], place, unit)


def fmt_count(n: int) -> str:
    """Formatiert eine exakte Ganzzahl mit Apostroph als Tausendertrennzeichen.

    >>> fmt_count(35714115)
    "35'714'115"

    Raises:
        ValueError: wenn ``n`` keine ganze Zahl ist.
    """
    if isinstance(n, bool) or not float(n).is_integer():
        raise ValueError(f"erwartet eine ganze Zahl, erhalten: {n!r}")
    return f"{int(n):,}".replace(",", "'")


def fmt_mean_pm(values: Sequence[float] | np.ndarray, *, unit: str = "") -> str:
    """Formatiert Mittelwert ± Stichproben-Standardabweichung (Nenner n − 1).

    Gedacht für die Streuung über Seeds. Bei nur einem Seed gibt es keine
    Streuung über Seeds; dann :func:`fmt_pm` mit der Streuung innerhalb des
    Laufs oder :func:`fmt_sig` verwenden.

    Raises:
        ValueError: bei weniger als zwei Werten oder wenn alle Werte gleich sind.
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"brauche eine 1-D-Folge mit mindestens zwei Werten, erhalten: Form {arr.shape}")
    std = float(arr.std(ddof=1))
    if std == 0:
        raise ValueError(f"alle {arr.size} Werte sind gleich, die Streuung ist null")
    return fmt_pm(float(arr.mean()), std, unit=unit)


# --------------------------------------------------------------------------
# Resultatdateien
# --------------------------------------------------------------------------


def repo_root() -> Path:
    """Gibt das Wurzelverzeichnis des Repos zurück (enthält ``pyproject.toml``).

    Sucht zuerst vom Arbeitsverzeichnis aufwärts, dann von dieser Datei aus
    (editierbare Installation).
    """
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for candidate in (start, *start.parents):
            if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "vdl").is_dir():
                return candidate
    raise FileNotFoundError("Repo-Wurzel mit pyproject.toml und src/vdl nicht gefunden")


def results_dir() -> Path:
    """Gibt ``<repo>/results`` zurück."""
    return repo_root() / "results"


def list_runs() -> list[str]:
    """Namen aller Laufverzeichnisse in ``results/``, sortiert."""
    root = results_dir()
    if not root.is_dir():
        return []
    return sorted(
        p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name != DATA_RESULTS
    )


def run_exists(run: str, *files: str) -> bool:
    """True, wenn ``results/<run>/`` existiert und jede Datei aus ``files`` enthält.

    >>> run_exists("no_such_run")
    False
    """
    run_dir = results_dir() / run
    return run_dir.is_dir() and all((run_dir / f).is_file() for f in files)


def checks_exist() -> bool:
    """True, wenn ``results/checks.json`` existiert."""
    return (results_dir() / CHECKS_FILE).is_file()


def _run_file(run: str, name: str) -> Path:
    path = results_dir() / run / name
    if not path.is_file():
        raise FileNotFoundError(f"Resultatdatei fehlt: {path}")
    return path


def _check_columns(df: pd.DataFrame, required: Sequence[str], path: Path) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: Pflichtspalten fehlen: {missing}")


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def load_config(run: str) -> dict[str, Any]:
    """Lädt ``results/<run>/config.json``."""
    path = _run_file(run, CONFIG_FILE)
    config = _read_json(path)
    if not isinstance(config, dict):
        raise ValueError(f"{path} muss ein JSON-Objekt enthalten, erhalten: {type(config).__name__}")
    return config


def load_history(run: str) -> pd.DataFrame:
    """Lädt ``results/<run>/history.csv`` und prüft die Spalten.

    Leere Loss-Werte bleiben als NaN erhalten. ``step`` und ``epoch`` müssen
    in jeder Zeile gefüllt sein.
    """
    path = _run_file(run, HISTORY_FILE)
    df = pd.read_csv(path)
    _check_columns(df, HISTORY_COLUMNS, path)
    incomplete = [c for c in HISTORY_COMPLETE_COLUMNS if df[c].isna().any()]
    if incomplete:
        raise ValueError(f"{path}: leere Werte in {incomplete}")
    return df


def load_metrics(run: str) -> dict[str, Any]:
    """Lädt ``results/<run>/metrics.json``."""
    path = _run_file(run, METRICS_FILE)
    metrics = _read_json(path)
    if not isinstance(metrics, dict):
        raise ValueError(f"{path} muss ein JSON-Objekt enthalten, erhalten: {type(metrics).__name__}")
    return metrics


def load_mse_per_t(run: str) -> pd.DataFrame:
    """Lädt ``results/<run>/mse_per_t.csv``, sortiert nach ``t``."""
    path = _run_file(run, MSE_FILE)
    df = pd.read_csv(path)
    _check_columns(df, MSE_COLUMNS, path)
    if df[list(MSE_COLUMNS)].isna().any().any():
        raise ValueError(f"{path}: leere Werte in {list(MSE_COLUMNS)}")
    if not df["t"].is_unique:
        raise ValueError(f"{path}: doppelte Zeitschritte in „t“")
    return df.sort_values("t", ignore_index=True)


def load_colors(run: str) -> pd.DataFrame:
    """Lädt ``results/<run>/colors.csv``, die mittlere Farbe pro erzeugtem Bild."""
    path = _run_file(run, COLORS_FILE)
    df = pd.read_csv(path)
    _check_columns(df, COLOR_COLUMNS, path)
    if df[list(COLOR_COLUMNS)].isna().any().any():
        raise ValueError(f"{path}: leere Werte in {list(COLOR_COLUMNS)}")
    return df


def grid_path(run: str) -> Path:
    """Pfad von ``results/<run>/grid.png``."""
    return _run_file(run, GRID_FILE)


def load_checks() -> pd.DataFrame:
    """Lädt ``results/checks.json`` als Tabelle, eine Zeile pro Check."""
    path = results_dir() / CHECKS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Resultatdatei fehlt: {path}")
    checks = _read_json(path)
    if not isinstance(checks, list) or not all(isinstance(c, dict) for c in checks):
        raise ValueError(f"{path} muss eine Liste von JSON-Objekten enthalten")
    df = pd.DataFrame(checks)
    _check_columns(df, CHECK_KEYS, path)
    return df


def data_results_dir() -> Path:
    """Gibt ``<repo>/results/data`` zurück (Dateien der Datenaufbereitung)."""
    return results_dir() / DATA_RESULTS


def data_exists() -> bool:
    """True, wenn Manifest, Kandidatenpaare, ``eda.json`` und alle Abbildungen vorliegen."""
    names = (MANIFEST_FILE, DUP_PAIRS_FILE, DATA_EDA_FILE, *DATA_FIGURES.values())
    return all((data_results_dir() / n).is_file() for n in names)


def _data_file(name: str) -> Path:
    path = data_results_dir() / name
    if not path.is_file():
        raise FileNotFoundError(f"Datei fehlt: {path}. Erst `python -m vdl.data` ausführen.")
    return path


def load_manifest() -> pd.DataFrame:
    """Lädt ``results/data/manifest.csv`` und prüft Spalten, ``id`` und ``split``.

    ``dup_group`` ist leer (``""``) für Bilder ohne Duplikat.
    """
    path = _data_file(MANIFEST_FILE)
    df = pd.read_csv(path, dtype={"dup_group": str})
    _check_columns(df, MANIFEST_COLUMNS, path)
    df["dup_group"] = df["dup_group"].fillna("")
    if not df["id"].is_unique:
        raise ValueError(f"{path}: doppelte Werte in „id“")
    if unknown := sorted(set(df["split"]) - set(SPLITS)):
        raise ValueError(f"{path}: unbekannte Splits {unknown}")
    return df


def load_dup_pairs() -> pd.DataFrame:
    """Lädt ``results/data/pairs.csv`` (Kandidatenpaare der Duplikatsuche)."""
    path = _data_file(DUP_PAIRS_FILE)
    df = pd.read_csv(path)
    _check_columns(df, DUP_PAIR_COLUMNS, path)
    return df


def load_data_eda() -> dict[str, Any]:
    """Lädt ``results/data/eda.json``."""
    path = _data_file(DATA_EDA_FILE)
    eda = _read_json(path)
    if not isinstance(eda, dict):
        raise ValueError(f"{path} muss ein JSON-Objekt enthalten, erhalten: {type(eda).__name__}")
    return eda


def data_figure_path(name: str) -> Path:
    """Pfad einer Abbildung der Datenaufbereitung, ``name`` aus :data:`DATA_FIGURES`."""
    if name not in DATA_FIGURES:
        raise ValueError(f"unbekannte Abbildung „{name}“, erlaubt: {sorted(DATA_FIGURES)}")
    return _data_file(DATA_FIGURES[name])


# --------------------------------------------------------------------------
# Abbildungen
# --------------------------------------------------------------------------


def set_style() -> None:
    """Setzt einen einheitlichen Matplotlib-Stil für Notebook und Folien."""
    plt.rcParams.update(
        {
            "figure.figsize": (7.0, 4.0),
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
            "legend.frameon": False,
        }
    )


def _new_axes(ax: plt.Axes | None, **subplot_kw: Any) -> tuple[Figure, plt.Axes]:
    if ax is not None:
        return ax.figure, ax
    fig, ax = plt.subplots(**subplot_kw)
    return fig, ax


def _display_name(column: str) -> str:
    return COLUMN_LABELS.get(column, column)


def _band(ax: plt.Axes, x: Any, mean: pd.Series, spread: pd.Series, color: str, logy: bool) -> None:
    """Zeichnet ein Band mean ± spread; auf Log-Achsen offen, wo es ≤ 0 reicht."""
    lower = mean - spread
    if logy:
        lower = lower.where(lower > 0)
    ax.fill_between(x, lower, mean + spread, color=color, alpha=0.2, lw=0)


def plot_learning_curves(
    histories: Mapping[str, pd.DataFrame | Sequence[pd.DataFrame]],
    *,
    x: str = "step",
    y: Sequence[str] = ("train_loss", "val_loss"),
    logy: bool = True,
    ylabel: str = "Loss",
    ax: plt.Axes | None = None,
) -> Figure:
    """Zeichnet Lernkurven, eine Farbe pro Label und eine Linienart pro Spalte.

    ``histories`` ordnet einem Label (z. B. ``"Baseline"``) eine History oder
    eine Liste von Histories über Seeds zu. Leere Werte (z. B. ``val_loss``
    zwischen zwei Validierungen) werden pro Spalte übersprungen. Bei mehreren
    Seeds wird der Mittelwert mit einem Band von ±1 Standardabweichung
    (Nenner n − 1) über die gemeinsamen Schritte gezeichnet. Schritte, die
    nicht alle Seeds haben, werden mit einer Warnung verworfen.

    Raises:
        ValueError: bei leerer History-Liste, doppelten oder leeren Schritten,
            einer Spalte ganz ohne Werte oder Seeds ohne gemeinsamen Schritt.
    """
    fig, ax = _new_axes(ax)
    styles = ("--", "-", ":", "-.")
    for i, (label, hist) in enumerate(histories.items()):
        runs = [hist] if isinstance(hist, pd.DataFrame) else list(hist)
        if not runs:
            raise ValueError(f"keine History für „{label}“ übergeben")
        color = PALETTE[i % len(PALETTE)]
        for j, col in enumerate(y):
            stacked = _stack_seeds(runs, x, col, label)
            mean = stacked.mean(axis=1)
            name = f"{label}, {_display_name(col)}" + (f" (n = {len(runs)})" if len(runs) > 1 else "")
            ax.plot(mean.index, mean.to_numpy(), styles[j % len(styles)], color=color, label=name)
            if len(runs) > 1:
                _band(ax, mean.index, mean, stacked.std(axis=1, ddof=1), color, logy)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(_display_name(x))
    ax.set_ylabel(ylabel)
    ax.legend()
    return fig


def _stack_seeds(runs: Sequence[pd.DataFrame], x: str, col: str, label: str) -> pd.DataFrame:
    """Eine Spalte pro Seed, indiziert mit ``x``, beschränkt auf gemeinsame Schritte."""
    series = []
    for k, run in enumerate(runs):
        s = run.set_index(x)[col]
        where = f"„{label}“, Seed {k}, Spalte „{col}“"
        if s.index.isna().any():
            raise ValueError(f"leere Werte in „{x}“ bei {where}")
        if not s.index.is_unique:
            raise ValueError(f"doppelte Werte in „{x}“ bei {where} (fortgesetzter Lauf?)")
        s = s.dropna()
        if s.empty:
            raise ValueError(f"keine Werte bei {where}")
        series.append(s)
    stacked = pd.concat(series, axis=1, join="inner")
    if stacked.empty:
        raise ValueError(f"die Seeds von „{label}“ haben keinen gemeinsamen Wert in „{x}“ für „{col}“")
    dropped = max(len(s) for s in series) - len(stacked)
    if dropped:
        warnings.warn(
            f"„{label}“, „{col}“: {dropped} Werte in „{x}“ verworfen, die nicht alle Seeds haben",
            stacklevel=3,
        )
    return stacked


def plot_mse_per_t(
    curves: Mapping[str, pd.DataFrame | Sequence[pd.DataFrame]],
    *,
    logy: bool = True,
    ax: plt.Axes | None = None,
) -> Figure:
    """Zeichnet den MSE der Rauschvorhersage pro Zeitschritt, eine Farbe pro Label.

    ``curves`` ordnet einem Label eine Tabelle aus :func:`load_mse_per_t` oder
    eine Liste solcher Tabellen über Seeds zu. Eine einzelne Tabelle wird mit
    einem Band von ±1 Standardfehler über die Bilder gezeichnet. Bei mehreren
    Seeds zeigt das Band ±1 Standardabweichung (Nenner n − 1) über die Seeds
    um ihren Mittelwert, beschränkt auf die gemeinsamen Zeitschritte.

    Raises:
        ValueError: bei leerer Liste, fehlenden Spalten oder Seeds ohne
            gemeinsamen Zeitschritt.
    """
    fig, ax = _new_axes(ax)
    for i, (label, curve) in enumerate(curves.items()):
        runs = [curve] if isinstance(curve, pd.DataFrame) else list(curve)
        if not runs:
            raise ValueError(f"keine MSE-Tabelle für „{label}“ übergeben")
        for k, df in enumerate(runs):
            _check_columns(df, MSE_COLUMNS, Path(f"<{label}, Seed {k}>"))
        color = PALETTE[i % len(PALETTE)]
        if len(runs) == 1:
            df = runs[0]
            ax.plot(df["t"], df["mse"], color=color, label=label)
            _band(ax, df["t"], df["mse"], df["mse_se"], color, logy)
            continue
        stacked = _stack_seeds(runs, "t", "mse", label)
        mean = stacked.mean(axis=1)
        ax.plot(mean.index, mean.to_numpy(), color=color, label=f"{label} (n = {len(runs)})")
        _band(ax, mean.index, mean, stacked.std(axis=1, ddof=1), color, logy)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(_display_name("t"))
    ax.set_ylabel(_display_name("mse"))
    ax.legend()
    return fig


def plot_image_grid(
    images: Any,
    *,
    nrow: int = 8,
    title: str | None = None,
    ax: plt.Axes | None = None,
) -> Figure:
    """Zeigt einen Batch ``[N, C, H, W]`` mit Werten in [-1, 1] als Bildraster.

    Akzeptiert ein NumPy-Array oder einen Torch-Tensor (wird auf die CPU
    verschoben). Werte ausserhalb von [-1, 1] werden abgeschnitten. Eine
    Warnung nennt ihren Anteil, weil nicht begrenzte Samples auf einen Fehler
    im Sampler hinweisen können.

    Raises:
        ValueError: bei falscher Form, leerem Batch, ``nrow < 1`` oder NaN.
    """
    if hasattr(images, "detach"):
        images = images.detach().cpu().numpy()
    arr = np.asarray(images, dtype=float)
    if arr.ndim != 4 or arr.shape[1] not in (1, 3):
        raise ValueError(f"erwartete Form [N, 1|3, H, W], erhalten: {arr.shape}")
    if arr.shape[0] == 0 or nrow < 1:
        raise ValueError(f"brauche mindestens ein Bild und nrow >= 1, erhalten: N={arr.shape[0]}, nrow={nrow}")
    if not np.isfinite(arr).all():
        raise ValueError("Bilder enthalten NaN oder inf")
    outside = float(np.mean(np.abs(arr) > 1.0))
    if outside > 0.01:
        warnings.warn(
            f"{outside:.1%} der Pixelwerte liegen ausserhalb von [-1, 1] und werden abgeschnitten",
            stacklevel=2,
        )
    n, c, h, w = arr.shape
    ncol = min(nrow, n)
    nrows = math.ceil(n / ncol)
    pad = 2
    grid = np.ones((nrows * (h + pad) + pad, ncol * (w + pad) + pad, c))
    imgs = np.clip((arr + 1.0) / 2.0, 0.0, 1.0).transpose(0, 2, 3, 1)
    for k, img in enumerate(imgs):
        r, q = divmod(k, ncol)
        top, left = pad + r * (h + pad), pad + q * (w + pad)
        grid[top : top + h, left : left + w] = img

    fig, ax = _new_axes(ax, figsize=(ncol * 0.9, nrows * 0.9 + (0.3 if title else 0)))
    ax.imshow(
        grid[..., 0] if c == 1 else grid,
        cmap="gray" if c == 1 else None,
        interpolation="nearest",
    )
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    return fig


def show_image(path: str | Path, *, title: str | None = None, ax: plt.Axes | None = None) -> Figure:
    """Zeigt ein gespeichertes Bild wie ``grid.png`` ohne Neuabtastung."""
    img = plt.imread(Path(path))
    fig, ax = _new_axes(ax)
    ax.imshow(img, interpolation="nearest")
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    return fig


def show_file(path: str | Path) -> None:
    """Bettet eine gespeicherte Abbildung unverändert ins Notebook ein.

    Anders als :func:`show_image` wird nicht neu gerendert. Fotos bleiben so
    als JPEG klein und das Notebook im Umfang.
    """
    from IPython.display import Image as IPImage
    from IPython.display import display

    display(IPImage(filename=str(Path(path))))


# --------------------------------------------------------------------------
# Erzeugter Text
# --------------------------------------------------------------------------


def md(text: str) -> None:
    """Gibt ``text`` als Markdown im Notebook (und im Quarto-HTML) aus."""
    from IPython.display import Markdown, display

    display(Markdown(text))


def md_table(df: pd.DataFrame) -> None:
    """Gibt eine Tabelle als Markdown aus, damit Links und Hervorhebungen in Zellen wirken.

    Senkrechte Striche in Zellen werden maskiert, Zeilenumbrüche durch Leerzeichen ersetzt.
    """

    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(cell(c) for c in df.columns) + " |",
        "|" + "---|" * len(df.columns),
        *("| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)),
    ]
    md("\n".join(lines))


def pending(what: str) -> None:
    """Gibt einen sichtbaren Hinweis aus, dass ein Resultat noch fehlt."""
    md(f"> *{what}: Resultate folgen.*")
