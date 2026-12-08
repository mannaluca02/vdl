# KI-Nutzungsprotokoll

Wofür und wie KI-Werkzeuge in dieser Mini-Challenge eingesetzt wurden. Stand:
Checkpoint 1 (Tag `cp1-freeze`). Jeder Pull Request ergänzt das Protokoll.
Grundlage sind die Chatverläufe, die Issues, die Pull Requests und die Commits.

## Werkzeuge

| Werkzeug | Einsatz | Zeitraum |
|---|---|---|
| Codex (OpenAI, `gpt-6.1-sol`) | Themenfindung, Entwurf und Übersetzung von `konzept_mc.md`, Vorbereitung des Initial Agreement, Fragen zur Metrik nach den Coach-Gesprächen. Zweite Meinung zur Issue-Planung bis Checkpoint 1 | 2026-10-10 bis 2026-12-01 |
| Claude Code (Anthropic, `claude-opus-5`, `claude-opus-5-5`, `claude-fable-5-2`), Koordinator-Chat im Hauptcheckout | Plan und alle Issues, Review von Plänen und Pull Requests, Antworten auf Fragen, Erklärseiten (lokal, nicht im Repo), Antrag für das AWS-Kontingent im Browser, Fazit-Texte, Freeze von Checkpoint 1 | ab 2026-12-01 |
| Claude Code, ein Agent-Chat pro Issue | je ein eigener Orca-Worktree: Plan mit Rückfragen, Umsetzung, Commit und Pull Request | ab 2026-12-01 |
| Claude Code, Subagenten | Code-Review durch einen Python-Reviewer in PR #41, #45, #47 und #50 | ab 2026-12-01 |
| Claude Code, weitere Chats | Modul-Workspace, Frage nach Best Practice für Training ausserhalb des Notebooks (2026-09), Erklärungen zum Paper (2026-10), `scripts/setup.sh`, Rückfragen zu Seeds und KID-Tabelle (2026-12-08) | 2026-09 bis 2026-12 |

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

## Pro Issue und Pull Request

| Issue (PR) | Was die KI gemacht hat | Was Luca entschieden oder selbst gemacht hat | Wie geprüft |
|---|---|---|---|
| [1.01] Projektgerüst (#38) | Paket, gepinnte Umgebung, `CLAUDE.md`, `README.md`. `scripts/setup.sh` in einem separaten Chat | Setup-Script für Orca-Worktrees angefordert, Branch-Regel gestrichen | Import und MPS-Tensor durch die KI |
| [1.06] Diffusions-Kern (#39) | Schedule, Vorwärtsprozess, Loss, Sampler | Rückfragen beantwortet (σ²_t = β_t, Algorithmus 2 wörtlich), deutsche Kommentare verlangt, Code-Details erklären lassen | Plan vom Koordinator geprüft. Selbsttest der KI: ᾱ_T, Loss ≈ 1 bei Null-Modell, Sampler mit wahrem Rauschen |
| [1.02] Notebook-Skelett (#40) | Gliederung, `report.py` mit `fmt_pm()` (PDG-Regel) | Regelverweise und die PDG-Erklärung aus dem Notebook gestrichen, Demo-Zelle entgegen dem Review behalten | Plan und PR vom Koordinator geprüft, Notebook-Lauf |
| [1.04] Hyperparameter (#41) | Herleitung jedes Werts mit Quelle in `configs/baseline_provenance.yaml` | Herleitung aus der Literatur verlangt, Rückfragen beantwortet, unnötige Notebook-Teile hinterfragt | Koordinator prüfte Zitate am Originalcode und Seitenzahlen im Paper |
| [1.07] U-Net (#42) | Port des offiziellen U-Nets nach PyTorch | Initialisierung wie im Original gewählt, Komponenten erklären lassen, Erklärseite zum U-Net verlangt | `python -m vdl.unet` (Form, Abhängigkeit von t), Review des Koordinators |
| [1.05] Daten (#43) | Laden, Zuschnitt, Duplikatsuche, Split, EDA | EDA aus der DEL-Mini-Challenge übernehmen lassen, einfachere Texte, bessere Grafik, Formeln mit Variablen verlangt | Asserts im Notebook, zweiter Lauf byte-identisch |
| [1.03] Metriken (#44) | Entscheidungsgrundlage, Notebook Schritt 1, Konstanten in `evaluate.py` | Nur KID, 1'000 Bilder, Begründung höchstens vier Sätze, keine FID-Formel, keine Issue-Nummern | Belege an Bińkowski et al. 2018 durch die KI, Review des Koordinators |
| [1.08] Training mit W&B (#45) | `train.py`, W&B-Projekt im Browser angelegt | W&B-Login selbst, Rückfragen beantwortet | Kurzlauf mit Fortsetzung, Reproduzierbarkeit, Python-Reviewer |
| [1.10] Korrektheitschecks (#46) | Vier Checks, Begrenzung von x_0 im Sampler vorgeschlagen | Begrenzung angenommen, Schwelle offen angehoben, Bewertung an EMA-Gewichten nach Empfehlung des Koordinators | Review des Koordinators (Sampler gleichwertig, Zitat), Fazit geschärft |
| [1.09] Evaluation (#47) | Sampling, eigene KID, Bezugspunkte, MSE pro Zeitschritt | Rückfragen beantwortet | KID auf 7 Stellen gleich wie torch-fidelity, Real gegen Real ≈ 0, Python-Reviewer |
| [1.11] Seed 0 (#48) | Upload als W&B-Artefakt, Korrektur der schwarzen Raster | Lauf gestartet und überwacht, Fehler in W&B bemerkt, lokales Training gewählt, Kommentare vor dem Posten sehen wollen | Loss-Kurve und Resultatdateien durch die KI |
| [1.12] Seeds 1 und 2 (#49) | Startskript, Tabelle über die Seeds | Startzeiten festgelegt, Läufe überwacht, Seeds hinterfragt | `config.json` mit Seed 0, 1, 2, Tabelle unabhängig nachgerechnet (KI) |
| [1.13] Notebook Architektur (#50) | Texte und Abbildungen zu Schritt 2 und 3 | Abbildungen gewählt, Notation von ᾱ_t ändern lassen | Notebook-Lauf, Python-Reviewer |
| [1.18] Freeze Checkpoint 1 (`cp1-freeze`) | Fazits zu Lernkurven und Evaluation auf Auftrag, Commit, Tag, Release mit HTML | Text im Notebook gekürzt (Commit `ba8c5eb`), Abschnitt Timestep Embedding stark vereinfachen lassen, Form des Snapshots festgelegt, kein neues Training | Frischer Klon läuft ohne Fehler durch (#19) |

## Werte und Entscheidungen

„Übernommen“ heisst: von der KI übernommen, nicht selbst hergeleitet. Quellen im
Detail stehen in `configs/baseline_provenance.yaml`.

| Wert oder Entscheid | Vorschlag | Herkunft | Prüfung durch Luca |
|---|---|---|---|
| Fragestellung: korrekter gegen konstanten Zeitschritt | KI-Vorschläge, Luca entschieden, Coach | Ho et al. 2020, Sun et al. 2025 | mit dem Coach abgestimmt |
| Datensatz Intel Image Classification | Luca | eigene Idee | eigener Entscheid |
| Auflösung 64 × 64 | KI (Konzeptphase) | Rechenbudget | übernommen, im Konzept mit dem Coach abgestimmt |
| Drei Seeds (0, 1, 2) | KI (Konzeptphase) | Streuung über Seeds | übernommen |
| Tracking mit W&B | Luca | eigener Wunsch | eigener Entscheid |
| Code in `src/vdl/`, Notebook lädt nur Resultate | Luca (Frage), KI (Empfehlung) | Training ausserhalb des Notebooks | gewählt |
| Keine Testsuite, vier sichtbare Checks | Luca (keine Tests), KI (vier Checks) | kein Over-Engineering | gewählt |
| Kein Probelauf | Luca | | eigener Entscheid |
| Training lokal auf dem M4 Pro, alle Seeds | KI empfohlen, Luca gewählt | AWS-Konto im Free plan ohne GPU, Upgrade nicht vorgenommen | gewählt |
| Split 80/20, stratifiziert | Luca (Rückfrage zu 12'000/2'000) | wie in DEL | eigener Entscheid |
| `split_seed` 42 | KI | wie in DEL | übernommen |
| Duplikatsuche und ihre Schwellen | KI | Festlegung der KI | übernommen |
| Mittelzuschnitt, Antialiasing, horizontaler Flip | KI | guided-diffusion, Paper | übernommen |
| T = 1'000, β linear von 10⁻⁴ bis 0.02 | KI | Paper | übernommen, Vorwärtsprozess selbst nachvollzogen |
| σ²_t = β_t | KI empfohlen, Luca gewählt | Paper, offizieller Code | übernommen |
| Begrenzung von x_0 auf [−1, 1] im Sampler | KI | offizieller Code, Overfit-Check | übernommen |
| 64 Basiskanäle | KI | Rechenbudget | übernommen |
| `channel_mult` (1, 2, 2, 2) | KI empfohlen, Luca gewählt | offizieller Code | übernommen |
| 2 ResBlocks, Attention bei 16 und im Mittelblock, Dropout 0 | KI | Paper, offizieller Code | übernommen |
| Initialisierung wie im Original | KI empfohlen, Luca gewählt | offizieller Code | übernommen |
| Adam, Lernrate 2 × 10⁻⁴ | KI | Paper (CIFAR) | übernommen |
| Batch 64 | KI empfohlen, Luca gewählt | Rechenbudget | übernommen, als Abweichung markiert |
| 30'000 Schritte | KI | Rechenbudget, Luca verlangte kürzere Gesamtlaufzeit | übernommen |
| LR-Warm-up 5'000 Schritte | KI | offizieller Code | Lernkurve angesehen: kein starkes Rauschen, darum beibehalten |
| Gradient Clipping 1.0 | KI | offizieller Code | übernommen |
| EMA 0.9999 mit Warm-up | KI | Paper, TensorFlow | übernommen, Bedeutung erklären lassen |
| Letzter Checkpoint statt bestem | KI | bewusst anders als Paper | übernommen |
| Val-Loss mit rohen und EMA-Gewichten | KI empfohlen, Luca gewählt | | übernommen |
| Nur KID, kein FID | Luca (KI empfahl KID und FID) | Bińkowski et al. 2018 | eigener Entscheid |
| 1'000 erzeugte Bilder pro Modell und Seed | Luca (KI empfahl 3'000) | Rechenzeit | eigener Entscheid |
| KID über 100 Teilmengen mit je 500 Bildern | KI empfohlen, Luca gewählt | Bińkowski et al. 2018 | übernommen, Grund erklären lassen |
| Bezugspunkte Testset, Train-Stichprobe, Real gegen Real, Rauschen | KI | Einordnung der KID | übernommen |
| Inception-Merkmale mit torch-fidelity | KI empfohlen, Luca gewählt | Referenzimplementierung | übernommen |
| MSE pro Zeitschritt: jeder 10. Schritt, 512 Val-Bilder | KI empfohlen, Luca gewählt | Rechenzeit | übernommen |
| Overfit-Check: 16 Bilder, 4'000 Schritte, mindestens 7 verschiedene Bilder | KI | Überlegung der KI | übernommen |
| Schwelle NN-Verhältnis 25 % statt 10 % | KI empfohlen, Luca gewählt | erster Lauf mit Begrenzung von x_0 | übernommen, offen deklariert in `checks.json` |
| Bewertung des Overfit-Checks an EMA-Gewichten | KI (Koordinator), Luca übernommen | Baseline sampelt aus EMA | übernommen |
| Toleranzen der Checks 2 bis 4 | KI | Überlegung der KI | übernommen |

## Grenzen

- Der Code in `src/vdl/`, die Issues, die PR-Beschreibungen und der grösste Teil
  der Notebook-Texte stammen von der KI. Die Commits laufen unter Lucas Namen.
- Die Quellen der Hyperparameter (Seitenzahlen, Permalinks in den offiziellen Code)
  hat die KI im Review nachgeschlagen, nicht Luca.
- Viele Werte hat Luca übernommen, ohne sie selbst herzuleiten (Tabelle oben).
  Zum Verständnis nutzte er Erklärungen der KI, ein Video, eigene Zusammenfassungen
  und Nachfragen zu einzelnen Codezeilen.
