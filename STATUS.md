# STATUS · vdl Vertiefung Deep Learning, Mini-Challenge HS26

> Laufende Übersicht auf Meta-Ebene: Entscheide, Meilensteine, Coach-Termine, offene Punkte.
> Inhaltliche Details stehen im Hauptkonzept `konzept_mc.md` und im Alternativkonzept `konzept_mc_attention.md`, nicht hier.
> Detailnotizen bis 2026-10-12 (Quellenprüfungen, verworfene Alternativen): `/private/tmp/STATUS.before-meta-restructure-20261012.md`
> Last updated: 2026-10-27

**Legende:** ✅ erledigt · 🟡 in Arbeit · ⬜ offen · 🔴 blockiert

## Auf einen Blick

| | |
|---|---|
| Thema | ✅ entschieden: DDPM (Ho et al. 2020), Rolle der Zeitschritt-Information |
| Datensatz | ✅ entschieden: Intel Image Classification |
| Konzept | ✅ DDPM-Entwurf und Attention-Alternative erstellt · ⬜ Auswahl/Abstimmung mit Coach offen |
| Implementierung | ⬜ nicht begonnen |
| Nächster Coach-Termin | Aktuell nicht bestätigt; nächster Eintrag im gespeicherten Kalender: Di 2026-10-20, 09:15-10:00 |
| Nächster Schritt | Evaluationsplan für die DDPM-Hypothese konkretisieren und mit dem Coach abstimmen |

---

## 1. Meilensteine

Struktur und Gewichte nach der Aufgabenstellung HS26 (`SGDS_VDL_Mini_Challenge_HS26.pdf`). Gewichtung noch unklar, siehe Abschnitt 6.

| | Meilenstein | Gewicht | Status | Termin |
|---|---|---|---|---|
| **M0** | Modul-Space abgezogen, Dashboard angelegt | · | ✅ | 2026-09-14 |
| **M1** | Kickoff | · | 🟡 Aufzeichnung angefragt | 2026-09-15 |
| **M2** | Initial Agreement | ungewertet | 🟡 MC mit Dozenten besprochen; Evaluationsplan und abschliessende Abstimmung offen | ⬜ |
| **M3** | Checkpoint-Termine mit Coach fixiert | · | ⬜ | ⬜ |
| **M4** | Baseline and System Understanding | 10% | ⬜ | ⬜ |
| **M5** | Experimental Investigation | 20% | ⬜ | ⬜ |
| **M6** | Final Submission | 25% | ⬜ | ⬜ ca. 2 Wochen vor Defence |
| **M7** | Presentation (ca. 10 min) | 10% | ⬜ | ⬜ |
| **M8** | Defence (ca. 20 min) | 35% | ⬜ | ⬜ |

**Kritischer Pfad:** M2 → M3 → M4 → M5 → M6 → M7/M8

---

## 2. Verlauf

Neueste Einträge unten. Nur Entscheide und abgeschlossene Schritte.

| Datum | Ereignis |
|---|---|
| 2026-09-14 | Modul-Space abgezogen, Dashboard angelegt |
| 2026-09-14 | Kickoff-Aufzeichnung beim Coach angefragt (Beitrag im Space) |
| 2026-10-10 | Space live geprüft: Aufgabenstellung HS26 ist massgebend |
| 2026-10-11 | Vorgeschlagene Shapes-Aufgabe und MNIST verworfen |
| 2026-10-11 | DDPM-Paper als Grundlage gewählt, PDF in `references/` abgelegt |
| 2026-10-12 | Alternativen geprüft und nicht gewählt: neuere Paper, Videogenerierung, Gesichtsdatensätze |
| 2026-10-12 | **Thema entschieden:** DDPM, Rolle der Zeitschritt-Information |
| 2026-10-12 | Forschungsstand ergänzt: Sun et al. 2025, Abgrenzung zu iDDPM |
| 2026-10-12 | **Datensatz entschieden:** Intel Image Classification |
| 2026-10-12 | **Konzeptentwurf fertig:** `konzept_mc.md` |
| 2026-10-19 | NCM und dessen Bezug zur Bildmethode VAR geprüft; mögliche Erweiterung bzw. Themenänderung zur Diskussion, kein Wechsel beschlossen |
| 2026-10-20 | Attention-Alternative erstellt: kleiner ViT auf Intel, künstliche Bildmarker und Überprüfung von Attention-Maps; `konzept_mc_attention.md`. Kein Themenwechsel oder Coach-Agreement beschlossen. Dashboard-Sicherung: `/private/tmp/STATUS.before-attention-alternative-20261020.md` |
| 2026-10-20 | Kombination von Attention und Diffusion geprüft: DDPM enthält bereits Self-Attention; DiT und Prompt-to-Prompt als mögliche Vertiefungen recherchiert. Keine Konzeptänderung beschlossen. Dashboard-Sicherung: `/private/tmp/STATUS.before-attention-diffusion-review-20261020.md` |
| 2026-10-20 | Erstes Konzept mit Originalarbeiten abgeglichen: zufällige Trainingszeitschritte nach Ho et al., konstante Netzwerkeingabe nach Sun et al. (Anhang B.1 der arXiv-HTML-Fassung). Tatsächlicher Rauschprozess und Sampling-Zeitplan bleiben variabel; Übertragung auf kleines DDPM/Intel ist eine eigene Untersuchung. Keine Konzeptänderung. Sicherung: `/private/tmp/STATUS.before-timestep-clarification-20261020.md` |
| 2026-10-20 | Auf Nutzerwunsch ausschliesslich MSE-Definition und Ressourcen in `konzept_mc.md` ergänzt: MacBook M4 Pro, Training auf AWS mit rund 100 CHF bzw. USD Guthaben (Währung offen); Zeitbudget offen. Sicherungen: `/private/tmp/konzept_mc.before-mse-resources-20261020.md` und `/private/tmp/STATUS.before-mse-resources-20261020.md`. |
| 2026-10-20 | Nutzer berichtet von Gespräch mit Dozenten und Rückfrage zur Definition des Zeitschritts beim Training bzw. Sampling. Antwort anhand der Algorithmen 1 und 2 im lokalen DDPM-Paper geprüft; eine Scope-Freigabe wurde nicht berichtet. Dashboard-Sicherung: `/private/tmp/STATUS.before-lecturer-timestep-question-20261020.md`. |
| 2026-10-27 | Nutzer berichtet nach MC-Gespräch mit Dozenten: Evaluation der Hypothese weiter ausarbeiten; generative Metrik (vermutlich FID) oder eigener Klassifikator diskutiert. Einfluss gemeinsamer Trainingsdaten bzw. Verteilungen berücksichtigen. Keine abschliessende Metrikentscheidung oder Scope-Freigabe berichtet; Konzept unverändert. Dashboard-Sicherung: `/private/tmp/STATUS.before-evaluation-feedback-20261027.md`. |

---

## 3. Coach-Termine

Coach: Martin Melchior. Termine laut Kalender-Feed des Space (Stand 2026-09-14; seither nicht erneut geprüft). Nach jedem Termin hier eintragen, ob er wahrgenommen wurde und was vereinbart ist. Die Checkpoint-Termine M4 bis M8 sind noch nicht vereinbart.

| Datum | Zeit | Art | Wahrgenommen / Ergebnis |
|---|---|---|---|
| Di 2026-09-15 | 09:15-10:00 | Inputs und Fragestunde; Kickoff laut Beitrag vom 2026-09-14 | Luca abwesend, Aufzeichnung angefragt; Antwort nicht erfasst |
| Do 2026-09-17 | 14:15-15:00 | Inputs und Fragestunde | nicht erfasst |
| Di 2026-09-22 | 09:15-10:00 | Inputs und Fragestunde | nicht erfasst |
| Do 2026-09-24 | 14:15-15:00 | Inputs und Fragestunde | nicht erfasst |
| Di 2026-09-29 | 09:15-10:00 | Inputs und Fragestunde | nicht erfasst |
| Do 2026-10-01 | 14:15-15:00 | Inputs und Fragestunde | nicht erfasst |
| Di 2026-10-06 | 09:15-10:00 | Inputs und Fragestunde | nicht erfasst |
| Do 2026-10-08 | 14:15-15:00 | Inputs und Fragestunde | nicht erfasst |
| Di 2026-10-13 | 09:15-10:00 | Inputs und Fragestunde | nicht erfasst |
| Do 2026-10-15 | 14:15-15:00 | Inputs und Fragestunde | |
| **Di 2026-10-20** | 09:15-10:00 | Inputs und Fragestunde | nächster Eintrag im gespeicherten Kalender; Termin nicht erneut bestätigt |
| Do 2026-10-22 | 14:15-15:00 | Inputs und Fragestunde | |
| Di 2026-10-27 | 09:15-10:00 | Inputs und Fragestunde | |
| Do 2026-10-29 | 14:15-15:00 | Inputs und Fragestunde | |
| Di 2026-11-03 | 09:15-10:00 | Inputs und Fragestunde | |
| Do 2026-11-05 | 14:15-15:00 | Inputs und Fragestunde | |
| Di 2026-11-10 | 09:15-10:00 | Inputs und Fragestunde | |
| Do 2026-11-12 | 14:15-15:00 | Inputs und Fragestunde | |
| Di 2026-11-17 | 09:15-10:00 | Inputs und Fragestunde | |
| Do 2026-11-19 | 14:15-15:00 | Inputs und Fragestunde | |
| Di 2026-11-24 | 09:15-10:00 | Inputs und Fragestunde | |
| Do 2026-11-26 | 14:15-15:00 | Inputs und Fragestunde | |
| Di 2026-12-01 | 09:15-10:00 | Inputs und Fragestunde | |
| Do 2026-12-03 | 14:15-15:00 | Inputs und Fragestunde | |
| Di 2026-12-08 | 09:15-10:00 | Inputs und Fragestunde | |
| Do 2026-12-10 | 14:15-15:00 | Inputs und Fragestunde | |
| Di 2026-12-15 | 09:15-10:00 | Inputs und Fragestunde | |
| Do 2026-12-17 | 14:15-15:00 | Inputs und Fragestunde | |

---

## 4. Offene Punkte

| Prio | Punkt | Klären mit |
|---|---|---|
| 1 | Konzept abstimmen (Initial Agreement) | Coach |
| 2 | Notengewichtung: Porträt und HS26-PDF widersprechen sich (Abschnitt 6) | Coach |
| 3 | Checkpoint-Termine M4 bis M8 vereinbaren | Coach |
| 4 | Intel-Datensatz herunterladen, Bildzahlen nachzählen | selbst |
| 5 | Zahlen aus Sun et al. 2025 im Original-PDF prüfen | selbst |
| 6 | Lernmaterialien 834 und 810 im Space nicht zugänglich (HTTP 403), vermutlich nicht nötig | Coach, bei Bedarf |
| 7 | Neue Idee prüfen: NCM-inspirierte Bildgenerierung anhand von VAR, ggf. als zentrale Untersuchung mit DDPM-Vergleich. Zwei Trainingsstufen, Rechenbedarf und faire Vergleichsbedingungen vor einer Zusage prüfen. Noch nicht beschlossen. | selbst / Coach |
| 8 | DDPM-Hauptentwurf und Attention-Alternative vergleichen; bei Auswahl der Alternative Modellgrösse, Rechenbudget und Trainingsdauer durch einen Pilot bestimmen | selbst / Coach |
| 9 | Evaluationsplan konkretisieren: FID/KID als Verteilungsvergleich, MSE als Diagnose; möglichen eigenen Klassifikator auf unabhängigen Realbildern prüfen. Testdaten, Klassenverteilung, Bildzahlen, Preprocessing und Streuung festlegen. Vorschläge, noch nicht beschlossen. | selbst / Coach |

---

## 5. Artefakte und Quellen

| Artefakt | Meilenstein | Status | Ablage |
|---|---|---|---|
| Modul-Space (Porträt, Material, Aufgaben, Kalender) | M0 | ✅ | `.idea/` im Hauptrepo `/Users/lucamanna/Documents/00_Coding/fhnw/05_MachineLearning/vdl/` |
| Konzept (Initial Agreement) | M2 | ✅ Entwurf · ⬜ abgestimmt | `konzept_mc.md` |
| Alternativkonzept Attention (LE2) | M2 | ✅ Entwurf · ⬜ ausgewählt/abgestimmt | `konzept_mc_attention.md` |
| Grundlagen der Attention-Alternative | Themenprüfung | 🟡 Primärquellen geprüft; eigene Übertragung auf Intel, keine Vollreproduktion zugesagt | ViT: https://arxiv.org/abs/2010.11929 · Attention Rollout: https://aclanthology.org/2020.acl-main.385/ · Shortcut Learning: https://arxiv.org/abs/2004.07780 |
| Hauptpaper Ho et al. 2020 | M2 | ✅ | `references/ddpm_ho2020.pdf` |
| Attention und Diffusion: DiT / Prompt-to-Prompt | Themenprüfung | 🟡 Primärquellen und Autoren-Repositories geprüft; DDPM-Self-Attention zusätzlich im lokalen Original-PDF bestätigt (Abschnitt 4, Anhang B). Noch nicht gewählt | DiT: https://arxiv.org/abs/2212.09748 · https://github.com/facebookresearch/DiT · Prompt-to-Prompt: https://arxiv.org/abs/2208.01626 · https://github.com/google/prompt-to-prompt |
| Zweites Paper Sun et al. 2025 | M2 | 🟡 im Konzept verlinkt, nicht lokal | https://arxiv.org/abs/2502.13129 |
| NCM, Kumbong et al. 2026 | Themenprüfung | 🟡 Preprint vom 2026-10-09 und Repository geprüft; Textmethode, baut auf Next-Scale Prediction für Bilder auf | https://arxiv.org/abs/2610.14162 · https://github.com/HazyResearch/ncm |
| VAR, Tian et al. 2024 | Themenprüfung | 🟡 Paper und Autoren-Repository geprüft; direkter Bildansatz für eine mögliche NCM-inspirierte Challenge, noch nicht gewählt | https://arxiv.org/abs/2404.02905 · https://github.com/FoundationVision/VAR |
| Baseline-Notebook (eingefroren) | M4 | ⬜ | |
| Experiment-Notebook (eingefroren) | M5 | ⬜ | |
| Finales Notebook/Repo mit KI-Nutzungsprotokoll | M6 | ⬜ | |
| Präsentationsfolien | M7 | ⬜ | |

---

## 6. Korrekturen an Modulangaben

Widersprüche zwischen Spaces-Porträt und Dokumenten. Ungeklärt markiert mit ❓.

| Angabe | laut Spaces-Porträt | laut Dokument |
|---|---|---|
| Notengewichtung | Mini-Challenge 50% + mündliche Modulschlussprüfung 50% | HS26-PDF: Baseline 10% + Experimente 20% + Final 25% + Presentation 10% + Defence 35%; keine separate Prüfung genannt ❓ |
| Kontaktstunde Dienstag | 8:15-10:00, Raum 5.3C59 | Kalender-Feed: 09:15-10:00 ❓ |
| Lernaufwand pro LE | LE1 15%, LE2 25%, LE3 35%, LE4 25% | Course Materials PDF: LE1 15h, LE2 20h, LE3 20h, LE4 15h, MC min. 20h ❓ |
| Deep Dive | „siehe Kalender“ | kein Deep-Dive-Termin im Kalender HS26 ❓ |
| MC-Thema | Aufgaben-Tab verweist auf „Generative Models and Attention“ (2024) | HS26-PDF: „Investigating and Adapting Modern Deep-Learning Models“ (massgebend) |
