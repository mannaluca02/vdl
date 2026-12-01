# Resultatdateien

Kleine Resultatdateien, die das Bericht-Notebook lädt. Alles hier ist in git
versioniert. Grosse Artefakte (Checkpoints, vollständige Sample-Sätze) liegen
in W&B.

Ein Verzeichnis pro Lauf, `results/<run>/`, benannt als `<config>_s<seed>`
(z. B. `baseline_s0`). Dazu eine Datei für die Korrektheitschecks direkt in
`results/`.

| Datei | Inhalt | Geschrieben von |
|---|---|---|
| `<run>/config.json` | die aufgelöste Konfiguration, mit der der Lauf trainiert wurde | #9 |
| `<run>/history.csv` | eine Zeile pro geloggtem Schritt, Spalten `step, epoch, train_loss, val_loss`, weitere Spalten erlaubt. `step` und `epoch` sind immer gefüllt, Loss-Spalten dürfen leer sein (Validierung nur alle paar hundert Schritte) | #9 |
| `<run>/metrics.json` | flaches Dict der skalaren Metriken (z. B. FID/KID, Sampling-Laufzeit) | #10 |
| `<run>/mse_per_t.csv` | MSE der Rauschvorhersage pro Zeitschritt, Spalten `t, mse, mse_se` (`mse_se`: Standardfehler über die ausgewerteten Bilder) | #10 |
| `<run>/grid.png` | festes, nicht ausgewähltes Raster erzeugter Bilder | #10 |
| `checks.json` | Liste der Korrektheitschecks, je ein Objekt mit `name, expected, observed, passed`, weitere Schlüssel erlaubt | #11 |

Die Ladefunktionen in `src/vdl/report.py` (`load_config`, `load_history`,
`load_metrics`, `load_mse_per_t`, `grid_path`, `load_checks`) lesen diese
Dateien. Sie werfen einen Fehler, wenn eine Datei fehlt oder eine Pflichtspalte
fehlt. Das Notebook prüft zuerst `run_exists(run, datei)` bzw. `checks_exist()`
und zeigt sonst einen sichtbaren Hinweis „Resultate folgen“.
