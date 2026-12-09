"""Konfiguration der Läufe und ihre Herleitung aus der Literatur (#5).

``configs/<name>.yaml`` enthält nur Werte, die der Code liest. Die Datei
``configs/<name>_provenance.yaml`` nennt für jeden dieser Werte und für jeden
festen Entscheid die Quelle oder die begründete Abweichung (Aufbau siehe dort).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from vdl.report import fmt_count, repo_root

SECTIONS = ("data", "diffusion", "model", "train")
# Betriebswerte wie Log- und Checkpoint-Intervalle haben keine Literaturquelle
# und brauchen darum keine Zeile in der Provenance-Datei.
EXEMPT_SECTIONS = ("logging",)
ROW_FIELDS = ("item", "group", "value", "sources", "deviation", "reason", "limitation")
GROUPS = ("core", "standard")
_PLACEHOLDER = re.compile(r"\{([\w.]+)\}")
# PyYAML liest „1e-4“ als Text und schneidet ungequoteten Text bei „ #“ ab.
# Die Prüfung auf „ #“ deckt nur „schluessel: text“ ab, nicht Block-Scalars
# oder ungequotete Werte in {…}. Die Konfigurationsdateien verwenden beides nicht.
_NUMERIC_TEXT = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_UNQUOTED_HASH = re.compile(r"^\s*-?\s*\w+: [^\"'\s{\[].* #")


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Konfigurationsdatei fehlt: {path}")
    text = path.read_text(encoding="utf-8")
    if cut := [n for n, line in enumerate(text.splitlines(), 1) if _UNQUOTED_HASH.match(line)]:
        raise ValueError(f"{path}: Text mit „ #“ in Anführungszeichen setzen, Zeilen {cut}")
    content = yaml.safe_load(text)
    if not isinstance(content, dict):
        raise ValueError(f"{path} muss ein YAML-Mapping enthalten")
    return content


def read_config(name: str = "baseline") -> dict[str, Any]:
    """Lädt ``configs/<name>.yaml`` und prüft Abschnitte und Zahlentypen."""
    path = repo_root() / "configs" / f"{name}.yaml"
    cfg = _read_yaml(path)
    if missing := [s for s in SECTIONS if not isinstance(cfg.get(s), dict)]:
        raise ValueError(f"{path}: Abschnitte fehlen: {missing}")
    if as_text := [k for k, v in flatten(cfg).items() if isinstance(v, str) and _NUMERIC_TEXT.match(v)]:
        raise ValueError(f"{path}: Zahl als Text gelesen, Exponent als 1.0e-4 schreiben: {as_text}")
    return cfg


def read_provenance(name: str = "baseline") -> dict[str, Any]:
    """Lädt ``configs/<name>_provenance.yaml``."""
    path = repo_root() / "configs" / f"{name}_provenance.yaml"
    prov = _read_yaml(path)
    if not isinstance(prov.get("reference_values"), dict) or not isinstance(prov.get("rows"), list):
        raise ValueError(f"{path}: braucht „reference_values“ (Mapping) und „rows“ (Liste)")
    return prov


def flatten(cfg: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Macht aus verschachtelten Abschnitten Schlüssel mit Punkt, z. B. ``train.lr``."""
    flat: dict[str, Any] = {}
    for key, value in cfg.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def check_provenance(cfg: dict[str, Any], prov: dict[str, Any]) -> None:
    """Prüft, dass jeder Config-Wert in genau einer Zeile mit Quelle steht.

    Ausgenommen sind die Abschnitte in ``EXEMPT_SECTIONS`` (Betriebswerte ohne
    Literaturquelle). Ein Platzhalter auf einen ihrer Schlüssel bleibt ein Fehler.

    Raises:
        ValueError: mit allen gefundenen Fehlern (fehlende Felder, Gruppe,
            Quelle, unbekannter Platzhalter, Schlüssel in keiner oder mehreren Zeilen).
    """
    errors: list[str] = []
    seen: dict[str, list[str]] = {
        key: [] for key in flatten(cfg) if key.split(".", 1)[0] not in EXEMPT_SECTIONS
    }
    for row in prov["rows"]:
        item = row.get("item", "?")
        if missing := [f for f in ROW_FIELDS if f not in row]:
            errors.append(f"„{item}“: Felder fehlen: {missing}")
            continue
        if not all(isinstance(row[f] or "", str) for f in ("value", "deviation", "reason")):
            errors.append(f"„{item}“: value, deviation und reason müssen Text sein")
            continue
        # Nach dem Entfernen gültiger Platzhalter darf keine Klammer übrig bleiben,
        # sonst stünde sie wörtlich in der Tabelle („{ diffusion.T }“, „{train.lr:g}“).
        texts = (_PLACEHOLDER.sub("", row["value"]), row["deviation"] or "", row["reason"] or "")
        if any(c in text for text in texts for c in "{}"):
            errors.append(f"„{item}“: ungültiger Platzhalter (nur {{abschnitt.schluessel}} in value erlaubt)")
        if row["group"] not in GROUPS:
            errors.append(f"„{item}“: unbekannte Gruppe {row['group']!r}, erlaubt: {GROUPS}")
        if not row["sources"] or not all(s.get("text") and s.get("url") for s in row["sources"]):
            errors.append(f"„{item}“: braucht mindestens eine Quelle mit Text und URL")
        # Gezählt werden Zeilen, nicht Vorkommen: „{a} × {a}“ ist eine Zeile.
        for key in dict.fromkeys(_PLACEHOLDER.findall(row["value"])):
            if key in seen:
                seen[key].append(item)
            else:
                errors.append(f"„{item}“: Platzhalter {{{key}}} ist kein Config-Schlüssel")
    errors += [f"Config-Schlüssel {k} steht in keiner Zeile" for k, rows in seen.items() if not rows]
    errors += [f"Config-Schlüssel {k} steht in mehreren Zeilen: {rows}" for k, rows in seen.items() if len(rows) > 1]
    if errors:
        raise ValueError("Herleitung unvollständig:\n- " + "\n- ".join(errors))


def format_value(value: Any) -> str:
    """Schreibt einen Config-Wert für Tabelle und Text."""
    if isinstance(value, bool):
        return "ja" if value else "nein"
    if isinstance(value, int):
        return fmt_count(value)
    if isinstance(value, float):
        return repr(value)  # kürzeste exakte Darstellung, „:g“ würde auf 6 Stellen runden
    if isinstance(value, list):
        return "(" + ", ".join(format_value(v) for v in value) + ")"
    return str(value)


def provenance_table(cfg: dict[str, Any], prov: dict[str, Any]) -> pd.DataFrame:
    """Tabelle der Zeilen, die vom Paper abweichen oder als Limitation markiert sind.

    Quellen als Markdown-Links, für :func:`vdl.report.md_table`. Alle übrigen
    Zeilen stehen nur in der Provenance-Datei.
    """
    flat = flatten(cfg)
    return pd.DataFrame(
        {
            "Punkt": row["item"],
            "Wert": _PLACEHOLDER.sub(lambda m: format_value(flat[m.group(1)]), row["value"]),
            "Quelle": "; ".join(f"[{s['text']}]({s['url']})" for s in row["sources"]),
            "Abweichung": (row["deviation"] or "keine") + (" **(Limitation)**" if row["limitation"] else ""),
            "Begründung": row["reason"],
        }
        for row in prov["rows"]
        if row["deviation"] or row["limitation"]
    )


def derived_quantities(cfg: dict[str, Any], prov: dict[str, Any], n_train: int | None = None) -> dict[str, Any]:
    """Zahlen, auf die die Herleitung in Schritt 4 verweist, aus Config und Referenzwerten.

    ``epochs`` braucht die Grösse des Trainingssplits aus #6 und ist sonst ``None``.
    """
    ref = {k: v["value"] for k, v in prov["reference_values"].items()}
    train = cfg["train"]
    decay, steps = train["ema_decay"], train["steps"]
    return {
        # Ohne Warm-up: Gewicht des Zustands nach dem ersten Schritt am Ende des Trainings.
        "ema_residual": decay**steps,
        # Mit Warm-up min(decay, (1 + n) / (10 + n)): Zerfall im letzten Schritt.
        "ema_decay_end": min(decay, (1 + steps) / (10 + steps)),
        "warmup_share": train["lr_warmup_steps"] / steps,
        "warmup_share_ref": ref["ho2020_lr_warmup_steps"] / ref["ho2020_cifar_steps"],
        "epochs_ref": ref["ho2020_cifar_steps"] * ref["ho2020_cifar_batch"] / ref["cifar10_train_images"],
        "epochs": steps * train["batch_size"] / n_train if n_train else None,
    }
