# STATUS · vdl Vertiefung Deep Learning, Mini-Challenge HS26

> Laufende Übersicht. Diese Datei ist die einzige Wahrheit über den Stand.
> Konzept und Festlegungen: `konzept_mc.md` (noch nicht angelegt)
> Modulinhalte: `.idea/` (Abzugsprotokoll in `.idea/README.md`)
> Letzte Aktualisierung: 2026-09-14

**Legende:** ✅ erledigt · 🟡 in Arbeit · ⬜ offen · 🔴 blockiert, Aktion nötig

---

## 1. Meilensteine

Struktur nach `.idea/assets/SGDS_VDL_Mini_Challenge_HS26.pdf`. Gewichte gelten für die Note gemäss diesem PDF, siehe Abschnitt 6.

| | Meilenstein | Gewicht | Status | Ergebnis | Blockiert durch |
|---|---|---|---|---|---|
| **M0** | Space-Abzug und Dashboard | · | ✅ | `.idea/`, `STATUS.md`, `CLAUDE.md` | · |
| **M1** | Kickoff und Materialauswahl mit Coach | · | 🟡 | Kickoff-Aufzeichnung angefragt (Beitrag 2026-09-14), Materialauswahl mit Martin Melchior | Antwort Coach |
| **M2** | Initial Agreement | ungewertet | ⬜ | Fragestellung, Datensatz, Modell(familie), Baseline, Hypothesen, Evaluationsplan, Machbarkeit | M1 |
| **M3** | Termine mit Coach fixieren | · | ⬜ | Daten für M4 bis M8 schriftlich | M2 |
| **M4** | Baseline and System Understanding Checkpoint | 10% | ⬜ | Daten- und Evaluationspipeline, Baseline mit Resultaten, Korrektheitschecks, Architekturerklärung, eingefrorenes Notebook | M2 |
| **M5** | Experimental Investigation Checkpoint | 20% | ⬜ | Hypothesen, kontrollierte Vergleiche, nachvollziehbare Configs, mind. eine vollständige Kette Theorie → Experiment → Beobachtung → Interpretation | M4 |
| **M6** | Final Submission | 25% | ⬜ | Notebook/Repo inkl. Adaption oder vertiefte Untersuchung, Limitationen, AI-Nutzungsprotokoll; ca. 2 Wochen vor Defence | M5 |
| **M7** | Presentation (~10 min) | 10% | ⬜ | Folien mit Kernbefunden | M6 |
| **M8** | Defence (~20 min) | 35% | ⬜ | Verständnis von Architektur, Training, Experimenten | M6 |
| **L** | Lernergebnisse LE1 bis LE4 | · | ⬜ | LE1 RNN, LE2 Transformers, LE3 Generative Modelle, LE4 SSL und Foundation Models | · |

**Kritischer Pfad:** M1 → M2 → M4 → M5 → M6 → M7/M8

---

## 2. Quellenlage

### Vorhanden und nutzbar

| Quelle | Wofür | Ablage |
|---|---|---|
| VDL Mini-Challenge Instructions HS26 (3 S.) | massgebliche Aufgabenstellung und Bewertung | `.idea/assets/SGDS_VDL_Mini_Challenge_HS26.pdf` |
| MC VDL engl, Stand 2024 (2 S.) | ältere MC-Variante (Generative Models und Attention), nur als Themenidee | `.idea/assets/SGDS_VDL_MC_engl.pdf` |
| Course Materials VDL (1 S.) | Lernpfad LE1 bis LE4 mit Quellenempfehlungen | `.idea/assets/Course-Materials-VDL.pdf` |
| Deep Dive VDL: RNNs, Attention (49 S.) | LE1, LE2 | `.idea/assets/deepdive_vdl_rnn_attention.pdf` |
| Deep Dive VDL: Generative Models (59 S.) | LE3 | `.idea/assets/deepdive_vdl_gen_models.pdf` |
| Shapes1d Dataset Generator | Toy-Datensatz für Attention-Experimente | `.idea/assets/shapes1d_dataset_generator.ipynb` |
| Kalender HS26 (ICS) | Termine Inputs und Fragestunde | `.idea/raw/kalender.ics`, `.idea/04_beitraege_kalender.md` |

### Selbst beschaffbar, kein Zugriffsproblem

In `Course-Materials-VDL.pdf` nur als Namen genannt, ohne Links. Noch nicht beschafft.

| Quelle | Wofür | Status |
|---|---|---|
| 3Blue1Brown, Attention / Transformers | LE2 | ⬜ |
| Fleuret, Deep Learning Lectures 11.1 bis 11.3, 12.1, 12.2, 13 | LE1, LE2, LE3 | ⬜ |
| MSE Slides Hennebert & Melchior | LE1 bis LE3 | ⬜ Bezugsweg unklar, beim Coach nachfragen |
| Coursera Sequence Models, Module 1, 3, 4 | LE1, LE2 | ⬜ |
| UvA Deep Learning Tutorials (Transformers, ViT, Autoencoders, SSL/SimCLR) | LE2, LE3, LE4 | ⬜ |
| Jay Alammar, Lilian Weng (Attention-Illustrationen) | LE2 | ⬜ |

---

## 3. 🔴 Blockiert · Aktion Luca

| Prio | Quelle | Wofür | Problem | Weg |
|---|---|---|---|---|
| 1 | Notengewichtung | Planung Aufwand | Porträt und HS26-PDF widersprechen sich (Abschnitt 6) | in Kontaktstunde bei Martin Melchior klären |
| 2 | Lernmaterial 834 (deutsche MC-Beschreibung) | Aufgabenstellung | `/r/learning-materials/834` liefert HTTP 403 | vermutlich durch HS26-PDF ersetzt; beim Coach bestätigen |
| 3 | Lernmaterial 810 (Guidance for Exchange Students) | nur für Austauschstudierende | HTTP 403 | niedrig, nur bei Bedarf nachfragen |

---

## 4. Artefakte

| Artefakt | Meilenstein | Status | Datei |
|---|---|---|---|
| Space-Abzug | M0 | ✅ | `.idea/` |
| Dashboard | M0 | ✅ | `STATUS.md` |
| MC-Konzept (Initial Agreement) | M2 | ⬜ | `konzept_mc.md` |
| Baseline-Notebook (eingefroren) | M4 | ⬜ | |
| Experiment-Notebook (eingefroren) | M5 | ⬜ | |
| Finales Notebook/Repo | M6 | ⬜ | |
| Präsentationsfolien | M7 | ⬜ | |
| AI-Nutzungsprotokoll | M6 | ⬜ | |

---

## 5. Nächster Schritt

Kickoff nachholen: Antwort von Martin Melchior auf den Beitrag „Kickoff aufnehmen“ abwarten, sonst die nächste Kontaktstunde nutzen (laut Kalender Di 2026-09-15, 09:15-10:00, oder Do 2026-09-17, 14:15-15:00) und dort Materialauswahl, Terminplan und die Notengewichtung klären.

---

## 6. Korrekturen an Zitier- und Modulangaben

Abweichungen zwischen offiziellen Angaben und den tatsächlichen Dokumenten. Solange nicht geklärt, markiert mit ❓; keine Seite wird stillschweigend gewählt.

| Angabe | laut Modul (Spaces-Porträt) | laut Dokument |
|---|---|---|
| Notengewichtung | Mini-Challenge 50% + mündliche Modulschlussprüfung 50% in den Prüfungswochen | HS26-PDF: Baseline 10% + Experimente 20% + Final 25% + Presentation 10% + Defence 35%; keine separate Modulschlussprüfung genannt ❓ |
| Kontaktstunde Dienstag | Sidebar HS26: 8:15-10:00, Raum 5.3C59 | Kalender-Feed: 09:15-10:00 ❓ |
| Lernaufwand pro LE | LE1 15%, LE2 25%, LE3 35%, LE4 25% | Course Materials PDF: LE1 15h, LE2 20h, LE3 20h, LE4 15h, MC min. 20h ❓ |
| Deep Dive | „siehe Kalender“ | kein Deep-Dive-Termin im Kalender HS26 ❓ |
| MC-Thema | Aufgaben-Tab verweist auf „Generative Models and Attention“ (MC engl, 2024) | HS26-PDF: breiter, „Investigating and Adapting Modern Deep-Learning Models“ (neuer, 2026-09-08 hochgeladen) |
