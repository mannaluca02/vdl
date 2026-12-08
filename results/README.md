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
| `<run>/history.csv` | eine Zeile pro geloggtem Schritt, Spalten `step, epoch, train_loss, val_loss`, weitere Spalten erlaubt. `step` und `epoch` sind immer gefüllt, Loss-Spalten dürfen leer sein (Validierung nur alle paar hundert Schritte). `python -m vdl.train` schreibt zusätzlich `val_loss_ema` (Val-Loss der EMA-Gewichte), `lr`, `grad_norm` (globale Norm vor dem Clipping) und `sec_per_step`. `train_loss` und `grad_norm` sind Mittelwerte über das Log-Intervall. Die Zeile mit `step` 0 enthält nur die Val-Werte bei Initialisierung | #9 |
| `<run>/metrics.json` | flaches Dict der skalaren Metriken, geschrieben von `python -m vdl.evaluate`. KID als Mittelwert über Teilmengen, dazu je `*_std` (Standardabweichung über die Teilmengen): `kid` (erzeugt gegen Test), `kid_train` (erzeugt gegen Train-Stichprobe), `kid_real` (Train-Stichprobe gegen Test), `kid_noise` (Rauschen gegen Test). Ausserdem `n_generated, n_test, n_train_ref, kid_subset_size, kid_subsets, sampling_seconds, sampling_device, ckpt_step, inception` | #10 |
| `<run>/mse_per_t.csv` | MSE der Rauschvorhersage pro Zeitschritt, Spalten `t, mse, mse_se` (`mse_se`: Standardfehler über die ausgewerteten Bilder) | #10 |
| `<run>/grid.png` | festes, nicht ausgewähltes Raster erzeugter Bilder | #10 |
| `<run>/colors.csv` | mittlere Farbe pro erzeugtem Bild, Spalten `mean_r, mean_g, mean_b` (0 bis 255, wie im Manifest), eine Zeile pro Bild. `python -m vdl.evaluate` schreibt die Datei. Für die Baseline-Läufe wurde sie mit `image_colors()` aus dem Sample-Cache erzeugt, ohne neues Sampling | #15 |
| `checks.json` | Liste der Korrektheitschecks, je ein Objekt mit `name, expected, observed, passed`, weitere Schlüssel erlaubt. `expected` und `observed` sind fertig formatierter Text, die zusätzlichen Schlüssel enthalten die Rohwerte (z. B. `loss_first`, `loss_last` von Check 1). `python -m vdl.checks` schreibt die Datei | #11 |
| `checks_overfit.jpg` | Loss-Kurve des Overfit-Checks, darunter die Samples und das jeweils ähnlichste Trainingsbild | #11 |
| `diffusion_forward.jpg` | je ein festes Val-Bild aus drei Klassen, nach Gl. 4 mit demselben Rauschen bei festen Zeitschritten verrauscht. `python -m vdl.diffusion` schreibt die Datei | #14 |
| `data/manifest.csv` | eine Zeile pro Rohbild, Spalten `id, label, orig_split, width, height, grayscale, mean_r, mean_g, mean_b, dup_group, split` (`mean_*`: Mittelwert pro Kanal im Zuschnitt, 0 bis 255). `split` ist `train`, `val`, `test` oder `duplicate` (entfernt). Legt die Splits fest | #6 |
| `data/pairs.csv` | Kandidatenpaare der Duplikatsuche, Spalten `id_a, id_b, grad_corr, dhash_dist, exact, duplicate` | #6 |
| `data/eda.json` | Datensatz, Revision, Bildgrösse, Wertebereich der Trainingsdaten nach der Umrechnung und Histogramm der Pixelwerte pro Kanal im Train-Split | #6 |
| `data/*.jpg` | Beispielbilder, Zuschnitt nicht quadratischer Bilder, Duplikatpaare an der Entscheidungsgrenze | #6 |

Die Dateien in `data/` erzeugt `python -m vdl.data` (#6). `data/` ist kein
Lauf. Der zugehörige Bild-Cache liegt nicht versioniert in `data/` im
Repo-Wurzelverzeichnis.

Die Ladefunktionen in `src/vdl/report.py` (`load_config`, `load_history`,
`load_metrics`, `load_mse_per_t`, `load_colors`, `grid_path`, `load_checks`, `load_manifest`,
`load_dup_pairs`, `load_data_eda`, `data_figure_path`) lesen diese
Dateien. Sie werfen einen Fehler, wenn eine Datei fehlt oder eine Pflichtspalte
fehlt. Das Notebook prüft zuerst `run_exists(run, datei)` bzw. `checks_exist()`
und zeigt sonst einen sichtbaren Hinweis „Resultate folgen“.
