# KI-Nutzungsprotokoll

Wofür und wie KI-Werkzeuge in dieser Mini-Challenge eingesetzt wurden. Stand:
Checkpoint 1 (Tag `cp1-freeze`). Jeder Pull Request ergänzt das Protokoll.
Grundlage sind die Chatverläufe, die Issues, die Pull Requests und die Commits.

## Werkzeuge


| Werkzeug                                                                                                           | Einsatz                                                                                                                                                                                              | Zeitraum                  |
| ------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| Codex (OpenAI, `gpt-6.1-sol`)                                                                                      | Themenfindung, Entwurf und Übersetzung von `konzept_mc.md`, Vorbereitung des Initial Agreement, Fragen zur Metrik nach den Coach-Gesprächen. Zweite Meinung zur Issue-Planung bis Checkpoint 1       | 2026-10-10 bis 2026-12-01 |
| Claude Code (Anthropic, `claude-opus-5`, `claude-opus-5-5`, `claude-fable-5-2`), Koordinator-Chat im Hauptcheckout | Plan und alle Issues, Review von Plänen und Pull Requests, Antworten auf Fragen, Erklärseiten (lokal, nicht im Repo), Antrag für das AWS-Kontingent im Browser, Fazit-Texte, Freeze von Checkpoint 1 | ab 2026-12-01             |
| Claude Code, ein Agent-Chat pro Issue                                                                              | je ein eigener Orca-Worktree: Plan mit Rückfragen, Umsetzung, Commit und Pull Request                                                                                                                | ab 2026-12-01             |
| Claude Code, Subagenten                                                                                            | Code-Review durch einen Python-Reviewer in PR #41, #45, #47 und #50, Faktencheck der Paper-Zitate und der Statistik für \[1.15\]                                                                     | ab 2026-12-01             |
| Claude Code, weitere Chats                                                                                         | Modul-Workspace, Frage nach Best Practice für Training ausserhalb des Notebooks (2026-09), Erklärungen zum Paper (2026-10), `scripts/setup.sh`, Rückfragen zu Seeds und KID-Tabelle (2026-12-08)     | 2026-09 bis 2026-12       |


## Arbeitsweise

- **Plan als Issues.** Luca gab Ziel und Rahmen vor (Notebook-Format wie in seiner
DEL-Mini-Challenge, W&B, nummerierte Issues bis Checkpoint 1). Die KI entwarf den
Plan. Luca forderte sechs Änderungen, bevor er ihn freigab: Metrik erst analysieren,
Split 80/20, kein Probelauf, keine Testsuite, kürzere Gesamtlaufzeit, Eckwerte aus
der Literatur herleiten. Danach legte die KI die Issues an.
- **Ein Agent pro Issue.** Der Agent stellt Rückfragen, Luca beantwortet sie. In 48 von
54 Rückfragen mit einer empfohlenen Option wählte er die Empfehlung der KI, sonst
antwortete er selbst. Commit und Pull Request nur auf seine Anweisung.
- **Zweite KI als Prüfer.** Der Koordinator-Chat prüft Pläne und Pull Requests. Luca
trägt die Reviews in den Agent-Chat und entscheidet, was übernommen wird. Gemergt
wird nur über Lucas Konto.
- **Vorgaben zu Umfang und Stil.** Kein Over-Engineering, kurze Texte, Deutsch für
alles Lesbare, keine Regel- oder Issue-Verweise im Notebook, jede Formel mit
Erklärung aller Variablen.
- **Verstehen.** Luca liess sich Code und Begriffe erklären (U-Net, Vorwärts- und
Rückwärtsprozess, ELBO, EMA, LR-Warm-up, KID-Teilmengen, einzelne Codezeilen),
schaute ein Video zu DDPM, formulierte sein Verständnis in eigenen Worten und liess
es von der KI streng prüfen. Eine lokale Erklärseite zum Vorwärtsprozess entstand
ausdrücklich aus seinen eigenen Formulierungen.
- **Hinterfragen.** Beispiele: schwarze Bildraster in W&B selbst bemerkt, Verdacht auf
gleiche Seeds bei fast deckungsgleichen Kurven, KID gegen Test kleiner als gegen
Train, Train-Loss über Val-Loss, Notation von ᾱ_t. Das Fazit zur KID liess er in
zwei Chats getrennt erstellen und verglich sie.
- **Training.** Luca startete die drei Baseline-Läufe in seinem Terminal auf dem
MacBook (M4 Pro) und überwachte sie.

## Beispiele aus den Issues

Jedes Issue lief nach demselben Muster: Ein Agent plante und setzte um, der Koordinator prüfte, Luca entschied und mergte. Zwei Beispiele:


| Issue (PR)                    | Was die KI gemacht hat                                                            | Was Luca entschieden hat                                      | Wie geprüft                                                                     |
| ----------------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| \[1.04\] Hyperparameter (#41) | Herleitung jedes Werts mit Quelle in `configs/baseline_provenance.yaml`           | Herleitung aus der Literatur verlangt, Rückfragen beantwortet | Koordinator prüfte die Zitate am offiziellen Code und die Seitenzahlen im Paper |
| \[1.03\] Metriken (#44)       | Entscheidungsgrundlage zu KID, FID und Alternativen, Notebook-Abschnitt Schritt 1 | Nur KID statt KID und FID, 1'000 statt 3'000 erzeugte Bilder  | Belege bei Bińkowski et al. 2018 durch die KI, Review des Koordinators          |
| \[1.14\] Baseline-Resultate (#53) | Fazits, Farbvergleich der Samples, W&B-Report per Skript, Merge mit dem Freeze-Stand | Farbvergleich verlangt, Aufbau des Reports, Skript und Bibliothek gelöscht, main als Basis beim Merge | Report und Notebook selbst angesehen, Feedback zum Report eingeholt |
| \[1.15\] Fazit und Hypothese (#54) | Hypothesen aus Ho et al. und Sun et al. abgeleitet, Nachweisgrenze aus der Streuung der Seeds berechnet, Fazit-Texte, Faktencheck der Zitate und der Statistik durch einen Subagenten | Fazit sehr kurz und Hypothese aus den Papern verlangt, zwei Teilhypothesen gewählt | Rückfragen zum Signifikanztest und zur Bedeutung von Power 0.8, Erklärung erhalten |
| \[2.06\] Notebook kürzen (#55) | Plan mit Rückfragen, alle Abschnitte gekürzt, zwei Checks entfernt, Unterabschnitt zu Gleichung 11, Merge mit main, Vergleichsseite alt gegen neu (lokal, nicht im Repo) | Alle Formeln mit Erklärung behalten, rund 4'000 Wörter statt eines Drittels weniger, Vergleich nebeneinander verlangt | Vergleichsseite verlangt, danach Commit freigegeben. Lauf im frischen Klon durch die KI |
| \[2.02\] Vergleichsmodell trainieren (#56) | Plan mit Rückfragen, Kurzlauf zur Paarung der Seeds, Startskript mit der Konfiguration als Argument, Prüfung jedes Seeds gegen die Baseline | Lokal statt AWS, die drei Läufe selbst gestartet und überwacht, Evaluation von Seed 0 von Hand nachgeholt | Prüfung nach jedem Seed verlangt, Ergebnisse der KI gelesen |


Die übrigen Issues stehen mit Beschreibung in den Pull Requests #38 bis #50.

## Werte und Entscheidungen

Bis Checkpoint 1 drei Beispiele je Art, danach jeder Wert und Entscheid aus den Pull Requests. Alle Werte mit Quelle stehen in `configs/baseline_provenance.yaml`.

**Von der KI vorgeschlagen:**


| Wert                                                     | Herkunft                                       | Prüfung durch Luca                                            |
| -------------------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------- |
| LR-Warm-up 5'000 Schritte                                | von der KI aus dem offiziellen Code übernommen | Lernkurve angesehen: kein starkes Rauschen, darum beibehalten |
| KID über 100 Teilmengen mit je 500 Bildern               | Vorschlag der KI nach Bińkowski et al. 2018    | Grund erklären lassen, nicht selbst hergeleitet               |
| Schwellen des Overfit-Checks (16 Bilder, 4'000 Schritte) | Überlegung der KI                              | übernommen, nicht selbst hergeleitet                          |
| Farbvergleich gesamt statt pro Klasse (#53)              | Empfehlung der KI, erzeugte Bilder haben keine Klasse | Rückfrage beantwortet, Empfehlung gewählt                |
| Schwellen „sehr dunkel“ < 40 und „sehr hell“ > 200 (#53) | Vorschlag der KI                               | übernommen, nicht selbst hergeleitet                          |
| Konkrete Fehlerfälle im Raster (#53)                     | Sichtung des Rasters durch die KI              | nicht separat geprüft                                         |
| Fehlende Raster von Seed 2 in W&B nachgeladen (#53)      | Ursache (Netzausfall) von der KI gefunden      | Upload verlangt, Bilder im Lauf angesehen                     |
| Zwei Teilhypothesen, MSE und KID                         | Empfehlung der KI, abgeleitet aus Ho et al. 2020 und Sun et al. 2025 | Rückfrage beantwortet, Empfehlung gewählt |
| Obergrenze der KID in Teilhypothese 2: unter dem Doppelten der Baseline | von der KI gesetzt, knapp über der stärksten Verschlechterung bei Sun et al. 2025, Tabelle 2 | nachgefragt, ob nicht ein Signifikanztest reicht, Erklärung erhalten, übernommen |
| Nachweisgrenze per t-Test mit α = 0.05 und Power 0.8     | Vorschlag der KI, Konvention der Power nach Cohen 1988 | Bedeutung der Power erklären lassen, übernommen         |
| t-Test für zwei unabhängige Gruppen von Seeds, Entscheid über das 95-%-Konfidenzintervall der Differenz | Vorschlag der KI | übernommen, nicht selbst hergeleitet |
| Check der Schedule-Konstanten zusätzlich zum Sampler-Check entfernt (#55) | Empfehlung der KI, der Check rechnete dieselben Formeln nach | Rückfrage beantwortet, Empfehlung gewählt |
| Liste in „Abweichungen vom Paper“ durch Verweis auf Schritt 4 ersetzt (#55) | Empfehlung der KI, die Liste wiederholte die Tabelle | Rückfrage beantwortet, Empfehlung gewählt |
| Zwei Sätze zur Augmentation, angepasste Begründung der Zeile „Sampling“ (#55) | von der KI ergänzt, stand nicht im Plan | im Pull Request offengelegt, nicht separat geprüft |
| Satz im Fazit von Schritt 5, dass die rohen Gewichte die Schwellen verfehlt hatten (#55) | Inhalt aus dem Issue, von der KI formuliert | zur Bestätigung vorgelegt, nicht separat bestätigt |
| Vergleichsmodell lokal auf dem M4 Pro statt auf AWS | Empfehlung der KI, gleiches Gerät wie die Baseline, AWS verlangte das Upgrade auf den Paid plan | Rückfrage beantwortet, Empfehlung gewählt |
| Kurzlauf vor dem Training: gleiche Startgewichte und gleicher erster Loss bei gleichem Seed | Vorschlag der KI | Rückfrage beantwortet, Empfehlung gewählt, Ausgabe gelesen |
| Startskript `checkpoints/run_seed.sh` mit der Konfiguration als Argument, nicht versioniert | Vorschlag der KI, Verallgemeinerung des Skripts der Baseline | Rückfrage beantwortet, Empfehlung gewählt, für Seed 1 und 2 benutzt |
| Nur Resultatdateien, Notebook unverändert, Auswertung im Folge-Issue | Empfehlung der KI | Rückfrage beantwortet, Empfehlung gewählt |


**Aus dem Paper übernommen** (Ho et al. 2020, Anhang B):


| Wert                                           | Prüfung durch Luca |
| ---------------------------------------------- | ------------------ |
| T = 1'000 Schritte, β linear von 10⁻⁴ bis 0.02 | übernommen         |
| Adam mit Lernrate 2 × 10⁻⁴                     | übernommen         |
| EMA der Gewichte mit 0.9999                    | übernommen         |


**Von Luca entschieden:**


| Entscheid                                 | Hintergrund                        |
| ----------------------------------------- | ---------------------------------- |
| Nur KID, kein FID                         | Die KI hatte KID und FID empfohlen |
| 1'000 erzeugte Bilder pro Modell und Seed | Die KI hatte 3'000 empfohlen       |
| Split 80/20, stratifiziert                | wie in der DEL-Mini-Challenge      |
| Mittlere Farbe der Samples prüfen (#53)   | eigene Idee, wie in der explorativen Analyse |
| Report-Skript und `wandb-workspaces` gelöscht (#53) | Die KI hatte empfohlen, beides zu behalten |
| Finale Raster aus dem W&B-Report entfernt, Schieberegler behalten (#53) | eigene Gestaltung des Reports |
| Fazit Checkpoint 1 sehr kurz, Hypothese aus den Papern ableiten | eigene Vorgabe |
| Alle Formeln mit Erklärung behalten, rund 4'000 Wörter genügen (#55) | Die KI hatte empfohlen, Nebenformeln zu streichen. Das Issue verlangte ein Drittel weniger Wörter |
| Vergleich alt gegen neu als zwei Notebook-Versionen nebeneinander (#55) | Die KI hatte einen Textexport mit Git-Diff empfohlen, der war zu unübersichtlich |
