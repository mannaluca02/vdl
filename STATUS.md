# STATUS · vdl Vertiefung Deep Learning, Mini-Challenge HS26

> Laufende Übersicht. Diese Datei ist die einzige Wahrheit über den Stand.
> Konzept und Festlegungen: `konzept_mc.md` (Entwurf vollständig, Review eingearbeitet, nicht vereinbart)
> Modulinhalte: `.idea/` (Abzugsprotokoll in `.idea/README.md`)
> Letzte Aktualisierung: 2026-09-22

**Legende:** ✅ erledigt · 🟡 in Arbeit · ⬜ offen · 🔴 blockiert, Aktion nötig

---

## 1. Meilensteine

Struktur nach `.idea/assets/SGDS_VDL_Mini_Challenge_HS26.pdf`. Gewichte gelten für die Note gemäss diesem PDF, siehe Abschnitt 6.

| | Meilenstein | Gewicht | Status | Ergebnis | Blockiert durch |
|---|---|---|---|---|---|
| **M0** | Space-Abzug und Dashboard | · | ✅ | `.idea/`, `STATUS.md`, `CLAUDE.md` | · |
| **M1** | Kickoff und Materialauswahl mit Coach | · | 🟡 | Kickoff-Aufzeichnung angefragt (Beitrag 2026-09-14), Materialauswahl mit Martin Melchior | Antwort Coach |
| **M2** | Initial Agreement | ungewertet | 🟡 | Entwurf vollständig in `konzept_mc.md`: Fragestellung, Datensatz, Modellfamilie, Baseline, Hypothesen E0 bis E5, Evaluationsplan, Machbarkeit | Zustimmung Coach |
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
| Shah et al., ACL 2023, *Trillion Dollar Words* | Ankerpaper und Referenzbaseline der MC | https://aclanthology.org/2023.acl-long.368/ |
| HF `gtfintechlab/fomc_communication` | 2480 annotierte FOMC-Sätze, CC BY-NC 4.0. ⚠️ Spalte `year` ist unbrauchbar, siehe Abschnitt 3 | gezogen und geprüft (Parquet) |
| GitHub `gtfintechlab/fomc-hawkish-dovish` | Splits für 3 Seeds, Trainings- und Marktanalysecode, `look_ahead_bias/`. Enthält `data/filtered_data/*_labeled/`: 478 CSV, Dateiname = exaktes Dokumentdatum. Ausserdem `grid_search_results/`: veröffentlichte Gittersuche je Modell, liefert die **base-Messlatte** ohne das gesperrte HF-Modell (`roberta` Test-F1 0.639/0.688/0.681, Mittel 0.669; `roberta-large` 0.711; `finbert` 0.606) | gezogen und geprüft |
| HF `tim9510019/FOMC-RoBERTa` | Ersatz für das gesperrte Referenzmodell. `config.json` bestätigt RoBERTa-large (1024, 24 Schichten) und `_name_or_path` auf das Original. Nicht bit-identisch (1421581361 gegen 1421588461 Bytes), Annahmebedingung in `konzept_mc.md` Kapitel 3 | geprüft, ungesperrt, noch nicht geladen |
| HF `TextCEsInFinance/fomc-communication-counterfactual` | ⚠️ keine Minimalpaare. 494 Zeilen mit je 3 automatisch erzeugten Varianten (PPLM, Polyjuice, RELITC). RELITC in 275/494 (55.7%) leer, Wiederholungsartefakte in 101/494 PPLM-Texten. `Target` kennt nur die Flips 0→2, 1→2, 2→0, 2→1, kein dovish↔hawkish. E5 in der geplanten Form damit nicht abgedeckt | gezogen und geprüft (`counterfactuals.csv`) |
| FRED `DGS2`, `DGS10` | Treasury-Renditen für die Nutzenbewertung E4, ohne API-Key | `fredgraph.csv?id=DGS2,DGS10` |
| arXiv:2603.14313, *Mind the Shift* | belegt Regimedegradation überwachter Stance-Klassifikatoren | https://arxiv.org/html/2603.14313 |
| BIS WP 1215, *CB-LMs* | domänenadaptierte Encoder als Ablationsarm in E3. `CB_LMs_roberta_models.zip` (1.34 GB) enthält **drei** Modelle: `roberta_paper`, `roberta_speech`, `roberta_sp_pa`. Alle drei sind `RobertaForMaskedLM`, `hidden_size` 768, `vocab_size` 50265, `RobertaTokenizer`, also byte-gleich zu `roberta-base` bis auf die Gewichte. Eines ist auszuwählen | Inhaltsverzeichnis und `config.json` per HTTP-Range geprüft, ZIP noch nicht geladen |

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
| 1 | HF `gtfintechlab/FOMC-RoBERTa` | Überlappungscheck in E0 | **Repo ist gesperrt.** Unauthentifiziert HTTP 401, mit Token HTTP 403, `x-error-code: GatedRepo`, `"gated": "manual"`. Der Token `fhnw-luca` hat `canReadGatedRepos: true`, es fehlt allein die Freigabe durch die Autoren. Letzte Repo-Aktivität 2023-09-12, Ausgang offen | 🟡 **Anfrage am 2026-09-22 gestellt**, Antwort abwarten. Prüfen mit `curl -sS -o /dev/null -w "%{http_code}\n" -H "Authorization: Bearer $(cat ~/.cache/huggingface/token)" https://huggingface.co/gtfintechlab/FOMC-RoBERTa/resolve/main/config.json`. Nicht mehr kritisch: die Messlatte kommt aus `grid_search_results/`, Ersatzmodell definiert in `konzept_mc.md` Kapitel 3 |
| 2 | HF `gtfintechlab/fomc_communication`, Spalte `year` | chronologischer Split (E1), Datumsbezug (E4) | **`year` ist nicht mit dem Satz ausgerichtet.** Gemessen an 2063 eindeutig datierbaren Sätzen stimmt `year` in 6.1% der Fälle, mittlere Abweichung 8.5 Jahre. Kontrollprobe: 30 von 30 Sätzen mit COVID-Bezug tragen ein `year` vor 2020. Der Defekt steckt bereits in `data/annotated_data/manual-{mm,pc,sp}.xlsx` des Autorenrepos (3.6% / 9.4% / 7.5% korrekt), ist also nicht dem HF-Upload anzulasten. E1 wäre auf dieser Spalte sinnlos, ohne dass es auffällt | Zweistufige Rekonstruktion, getestet: exakter Join gegen `data/filtered_data/*_labeled/`, danach Substring-Suche in `data/raw_data/`. Ergebnis 2480/2480 gefunden, 2224 (89.7%) eindeutig auf genau ein Datum, 256 mehrdeutig. Die Normalisierung muss Abkürzungspunkte zusammenziehen |
| 3 | Lernmaterial 834 (deutsche MC-Beschreibung) | Aufgabenstellung | `/r/learning-materials/834` liefert HTTP 403 | vermutlich durch HS26-PDF ersetzt; beim Coach bestätigen |
| 4 | Lernmaterial 810 (Guidance for Exchange Students) | nur für Austauschstudierende | HTTP 403 | niedrig, nur bei Bedarf nachfragen |

---

## 4. Artefakte

| Artefakt | Meilenstein | Status | Datei |
|---|---|---|---|
| Space-Abzug | M0 | ✅ | `.idea/` |
| Dashboard | M0 | ✅ | `STATUS.md` |
| MC-Konzept (Initial Agreement) | M2 | 🟡 Entwurf | `konzept_mc.md` |
| Baseline-Notebook (eingefroren) | M4 | ⬜ | |
| Experiment-Notebook (eingefroren) | M5 | ⬜ | |
| Finales Notebook/Repo | M6 | ⬜ | |
| Präsentationsfolien | M7 | ⬜ | |
| AI-Nutzungsprotokoll | M6 | ⬜ | |

---

## 5. Nächster Schritt

1. **Themenentwurf prüfen.** `konzept_mc.md` empfiehlt Zentralbankkommunikation der Fed als
   Hawkish/Dovish-Textklassifikation, untersucht auf Regimestabilität. Entscheidung Luca steht aus.
2. **Datumsrekonstruktion, vor jedem Experiment.** Die Frage ist beantwortet: `year` ist
   unbrauchbar (Abschnitt 3), das exakte Datum ist zweistufig rekonstruierbar. Das betrifft nicht
   nur E4, sondern zuerst E1. Umsetzen und die Trefferquote dokumentieren, bevor irgendein Split
   gezogen wird.
3. **Kickoff nachholen.** Antwort von Martin Melchior auf den Beitrag „Kickoff aufnehmen“ abwarten,
   sonst die nächste Kontaktstunde nutzen (laut Kalender Do 2026-09-17, 14:15-15:00) und dort
   Themenentwurf, Materialauswahl und Terminplan klären. Wichtigster Punkt dort ist der
   Scope-Abgleich: der Aufgaben-Tab verlinkt noch die 2024er MC-Beschreibung.

---

## 6. Korrekturen an Zitier- und Modulangaben

Abweichungen zwischen offiziellen Angaben und den tatsächlichen Dokumenten. Solange nicht geklärt, markiert mit ❓; keine Seite wird stillschweigend gewählt.

| Angabe | laut Modul (Spaces-Porträt) | laut Dokument |
|---|---|---|
| Notengewichtung ✅ **geklärt** | Modulnote: Mini-Challenge 50% + mündliche Modulschlussprüfung 50% | Die Prozentsätze im HS26-PDF (10 + 20 + 25 + 10 + 35) gliedern die MC-Note intern, also die eine Hälfte. Kein Widerspruch. |
| Kontaktstunde Dienstag | Sidebar HS26: 8:15-10:00, Raum 5.3C59 | Kalender-Feed: 09:15-10:00 ❓ |
| Lernaufwand pro LE | LE1 15%, LE2 25%, LE3 35%, LE4 25% | Course Materials PDF: LE1 15h, LE2 20h, LE3 20h, LE4 15h, MC min. 20h ❓ |
| Deep Dive | „siehe Kalender“ | kein Deep-Dive-Termin im Kalender HS26 ❓ |
| MC-Thema | Aufgaben-Tab verweist auf „Generative Models and Attention“ (MC engl, 2024) | HS26-PDF: breiter, „Investigating and Adapting Modern Deep-Learning Models“ (neuer, 2026-09-08 hochgeladen) |
