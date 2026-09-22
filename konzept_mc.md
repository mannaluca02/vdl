# Konzept Mini-Challenge VDL

> Status: **Entwurf**, noch nicht mit dem Fachcoach vereinbart.
> Modulnote: Mini-Challenge 50%, mündliche Modulschlussprüfung 50%.
> Stand: 2026-09-22

---

## 1. Fragestellung

**Hauptfrage:** Zerfällt ein per Supervised Learning trainierter Hawkish/Dovish-Klassifikator,
wenn er über einen geldpolitischen Regimewechsel hinweg angewendet wird, und liegt der Zerfall
in der Repräsentation oder im Klassifikationskopf?

> **Geldpolitischer Regimewechsel:** dieselbe Formulierung bedeutet unter neuen
> Rahmenbedingungen etwas anderes. „We expect rates to remain low for an extended period“ ist an
> der Nullzinsgrenze eine Routineformel, 2022 ein starkes Signal. Im Datensatz: Nullzins 2009 bis
> 2015, Normalisierung 2016 bis 2019, Straffung ab 2022.

> **Repräsentation gegen Klassifikationskopf:** Der Encoder legt den Satz als Vektor ab, das ist
> die Repräsentation. Die lineare Schicht darüber zieht die Trennlinie zwischen den Klassen, das
> ist der Kopf. Versagt das Modell im neuen Regime, liegt es entweder daran, dass der Encoder die
> Sätze nicht mehr trennbar ablegt, oder daran, dass nur die alte Trennlinie falsch liegt. Der
> zweite Fall ist mit wenigen neuen Labels reparierbar, der erste nicht.

Die Frage ist kein Konstrukt. Der Standardbenchmark der Aufgabe (Shah et al., ACL 2023)
evaluiert auf einem **zufälligen** Split über 1996 bis 2022. Ein zufälliger Split mischt
Nullzinsphase, Normalisierung und Inflationsschock in Training und Test. Das ist genau die
Look-ahead-Konstellation, die in der Praxis verboten ist.

**Nebenfrage (Entscheidungsnutzen):** Welches Modell ist nützlicher? Gemessen wird nicht die
Accuracy, sondern ob der Stance-Score eines Dokuments die Richtung der Zinsbewegung am
Veröffentlichungstag richtig anzeigt. Das beste Modell nach Accuracy muss nicht das beste nach
diesem Mass sein.

---

## 2. Datensatz

| Ressource | Inhalt | Zugang |
|---|---|---|
| `gtfintechlab/fomc_communication` | 2480 annotierte Sätze aus FOMC-Minutes, Pressekonferenzen und Reden. Spalten `sentence`, `year`, `label`. Train 1980 / Test 496, CC BY-NC 4.0. Die Spalte `year` ist defekt, siehe unten | HuggingFace |
| `gtfintechlab/fomc-hawkish-dovish` | Train/Test-Splits für 3 Seeds, Trainings- und Marktanalysecode. Ausserdem die Quelldokumente satzweise unter `data/filtered_data/*_labeled/`: 478 CSV-Dateien, deren Dateiname das exakte Dokumentdatum trägt | GitHub |
| `TextCEsInFinance/fomc-communication-counterfactual` | 494 automatisch erzeugte Satzvarianten, drei Generatoren. Für E5 nur eingeschränkt brauchbar, siehe Kapitel 4 | HuggingFace |
| FRED `DGS2`, `DGS10` | Treasury-Renditen für die Nutzenbewertung, ohne API-Key. Nur Handelstage, fehlende Werte sind leere Felder | `fredgraph.csv` |

Label-Schema: 0 dovish, 1 hawkish, 2 neutral.

### Befund zur Zeitachse

Der chronologische Split ist der Kern dieser Arbeit und braucht eine belastbare Zeitangabe. Die
mitgelieferte Spalte `year` ist das nicht. Eigene Prüfung gegen den datierten Originalkorpus:

| Prüfung | Ergebnis |
|---|---|
| `year` stimmt mit dem echten Dokumentjahr überein | 6.1% von 2063 eindeutig datierbaren Sätzen |
| mittlere Abweichung | 8.5 Jahre |
| Sätze mit COVID-Bezug, echtes Datum ab 2020 | 30 von 30 |
| davon mit `year` ab 2020 | 5 von 30 |

6.1% ist Zufallsniveau, die Spalte verhält sich wie durchgemischt. Der Defekt steckt bereits in
den Excel-Dateien der Autoren (`manual-mm` 3.6%, `manual-pc` 9.4%, `manual-sp` 7.5%) und ist
damit nicht dem HuggingFace-Upload anzulasten. Ein chronologischer Split auf `year` hätte zwei
Zufallsstichproben getrennt und einen plausibel aussehenden, aber bedeutungslosen Abfall
geliefert.

**Rekonstruktion in zwei Stufen.** Zuerst ein exakter Satz-Join gegen
`data/filtered_data/*_labeled/`, 478 CSV-Dateien mit zusammen 38169 Sätzen, deren Dateiname das
Dokumentdatum trägt (`labeled_20220316_filtered.csv`). Für die dort nicht gefundenen Sätze
danach eine Substring-Suche in den 1318 Rohdokumenten unter `data/raw_data/`. Getestet:

- gefunden: 2480 von 2480 (100%)
- eindeutig auf genau ein Datum: 2224 (89.7%), davon 2063 über Stufe 1 und 161 über Stufe 2
- mehrdeutig: 256, durchweg Floskeln, die in mehreren Dokumenten vorkommen

Die Normalisierung muss neben Leerraum auch Abkürzungspunkte zusammenziehen („U. S.“ gegen
„U.S.“), sonst scheitern einzelne Sätze an reiner Formatierung.

Gearbeitet wird auf den 2224 eindeutig datierten Sätzen. Damit liegt nicht das Jahr vor, sondern
der Tag, was zusätzlich E4 erst ermöglicht. Der Verlust von rund 10% ist der Preis dafür und
wird bei jedem Ergebnis mitgenannt.

---

## 3. Modellfamilie und Baseline

Die Baseline besteht aus zwei getrennten Dingen:

| | Was | Wozu |
|---|---|---|
| Messlatte | veröffentlichte Gittersuche der Autoren, `grid_search_results/` im GitHub-Repo | liefert die Referenzzahl, ohne Training und ohne Modelldownload |
| Eigene Baseline | blankes RoBERTa, eigener Kopf, Fine-Tuning auf den Original-Splits der 3 Seeds | beweist, dass die eigene Pipeline funktioniert |

Landet die eigene Zahl nahe an der Messlatte, ist das Messgerät kalibriert und E1 ist belastbar.
Weicht sie ab, liegt ein Fehler in Pipeline, Tokenisierung, Label-Mapping oder Metrik vor. Ziel
ist die Kalibrierung, nicht der Score.

### Die richtige Referenzzahl

Aus `final_lab-manual-combine_*.xlsx`, Hyperparameter je Seed über die Validierungs-F1 gewählt,
dann Test-F1 abgelesen:

| Modell | Test-F1 je Seed | Mittel |
|---|---|---|
| `roberta-base` | 0.639 / 0.688 / 0.681 | **0.669** |
| `roberta-large` | 0.715 / 0.733 / 0.686 | 0.711 |
| `bert-base` | 0.628 / 0.629 / 0.641 | 0.632 |
| FinBERT | 0.607 / 0.615 / 0.596 | 0.606 |

**0.669 ist die Zahl, die die eigene Pipeline treffen muss.** Nicht die 0.711. Das auf
HuggingFace veröffentlichte `gtfintechlab/FOMC-RoBERTa` ist RoBERTa-large, die README des
Autorenrepos sagt es wörtlich. Gegen dessen Zahl gemessen, würde eine völlig korrekte
base-Pipeline um rund vier Punkte danebenliegen und wie ein Defekt aussehen.

Zwei Nebenbefunde aus derselben Tabelle sind für die Fragestellung relevant. FinBERT liegt mit
0.606 unter blankem BERT mit 0.632 und deutlich unter RoBERTa. Fachliches Vortraining hilft im
gewohnten Regime also nachweislich nicht. Die Frage dieser Arbeit verschiebt sich damit von
„hilft es“ zu „hilft es wenigstens beim Regimewechsel, wo es sonst schadet“.

### Zugang zum Referenzmodell

`gtfintechlab/FOMC-RoBERTa` ist gesperrt. Ohne Anmeldung antwortet der Abruf mit HTTP 401, mit
angemeldetem Token mit HTTP 403 und `x-error-code: GatedRepo`. Die API meldet
`"gated": "manual"`, die Freigabe erfolgt also von Hand durch die Autoren. Die Anfrage ist
gestellt, der Ausgang ist offen. Zuletzt bearbeitet wurde das Repo am 2023-09-12.

Das Modell steht deshalb nicht auf dem kritischen Pfad. Die Referenzzahl kommt aus der Tabelle
oben, gebraucht wird das Modell nur für den Überlappungscheck in E0.

**Ersatzmodell.** Kommt keine Freigabe, wird `tim9510019/FOMC-RoBERTa` verwendet, ungesperrt.
Die `config.json` weist es als dasselbe Modell aus: `_name_or_path` zeigt auf das Original,
`RobertaForSequenceClassification`, `hidden_size` 1024, 24 Schichten, 16 Köpfe. Bit-identisch
ist es nicht, `pytorch_model.bin` hat 1421581361 Bytes gegen 1421588461 im Original. Zusammen
mit `transformers_version 4.31.0` und den zusätzlich eingetragenen Feldern `id2label` und
`problem_type` deutet das auf ein Laden und Neuspeichern hin, nicht auf andere Gewichte. Belegt
ist das nicht, solange das Original gesperrt bleibt.

Deshalb gilt eine Annahmebedingung: das Ersatzmodell wird nur benutzt, wenn es auf den
Testsplits der Autoren die veröffentlichte large-Grössenordnung trifft, also Macro-F1 zwischen
0.69 und 0.74. Enger lässt sich die Schranke nicht ziehen, weil nicht dokumentiert ist, zu
welchem Seed der veröffentlichte Checkpoint gehört. Trifft es die Grössenordnung nicht, wird es
verworfen und der Überlappungscheck entfällt mit ausdrücklichem Vermerk im Bericht.

### Untersuchte Familie

RoBERTa, FinBERT und die CB-LMs bauen auf derselben Architekturfamilie auf und laufen durch
dieselbe Verdrahtung. Variiert wird genau eine Grösse: welcher Checkpoint den Steckplatz
aus Tokenizer und Encoder besetzt. Pro Lauf ist es genau einer.

```mermaid
flowchart TB
    subgraph CKPT["Checkpoint · die einzige manipulierte Variable"]
        direction LR
        C1["A<br/>FacebookAI/roberta-base<br/>allgemeines Vortraining"]
        C2["B<br/>yiyanghkust/finbert-pretrain<br/>+ Finanzkorpus"]
        C3["C<br/>CB-LM der BIS, roberta_speech<br/>+ Zentralbanktexte"]
    end

    S["Satz aus einem FOMC-Dokument<br/>„Inflation remains elevated.“"]
    T["Tokenizer<br/>Sub-Word-Zerlegung"]
    E["Encoder<br/>12 Transformer-Schichten, hidden_size 768"]
    V["Satzvektor<br/>CLS-Token, 768 Zahlen"]
    H["Klassifikationskopf<br/>Dropout + Linear(768 → 3)<br/>in jeder Variante identisch"]
    O["dovish · hawkish · neutral"]

    S --> T --> E --> V --> H --> O

    CKPT -. "Vokabular" .-> T
    CKPT -. "Gewichte" .-> E

    classDef var fill:#fff4e6,stroke:#e8891c,stroke-width:2px
    classDef fix fill:#eef4fb,stroke:#3d6ea8,stroke-width:2px
    classDef io  fill:#f5f5f5,stroke:#999,stroke-width:1px
    class C1,C2,C3,T,E var
    class H fix
    class S,V,O io
```

Orange ist variabel, blau ist fix. Die gestrichelten Pfeile zeigen den Kern des Designs: der
Checkpoint liefert nicht nur die Encoder-Gewichte, sondern auch das Vokabular des Tokenizers.
Beides wird mitgeliefert und nicht selbst gewählt.

Der Kopf wird selbst gebaut, also `AutoModel` laden und darauf `Dropout + Linear(768, 3)`.
`AutoModelForSequenceClassification` würde je nach Architektur verschiedene Köpfe erzeugen, bei
BERT über den Pooler, bei RoBERTa über eine eigene zweischichtige Konstruktion. Das wäre ein
zweiter Unterschied zwischen den Varianten, der nicht zur Fragestellung gehört.

Der Vergleich beantwortet, ob fachliches Vortraining beim Regimewechsel hilft oder nur im
gewohnten Regime.

### Konkrete Checkpoints

| Variante | Checkpoint | Begründung |
|---|---|---|
| Allgemein | `FacebookAI/roberta-base` | `RobertaForMaskedLM`, Vokabular 50265, 12 Schichten, kein Kopf |
| Finanz | `yiyanghkust/finbert-pretrain` | `BertForMaskedLM`, Vokabular 30873, kein Kopf. Vortrainiert auf 4.9 Mrd. Tokens aus 10-K/10-Q, Earnings Calls und Analystenberichten |
| Zentralbank | CB-LM der BIS, `roberta_speech` aus `CB_LMs_roberta_models.zip` | `RobertaForMaskedLM`, Vokabular 50265, 12 Schichten, `hidden_size` 768, kein Kopf. Bis auf die Gewichte gleich zu `roberta-base` |

> **Bemerkung zur Sauberkeit des Vergleichs.** FinBERT ist BERT-basiert, RoBERTa nicht. Der
> Wechsel tauscht damit auch Tokenizer und Vokabular (30873 gegen 50265), also mehr als nur das
> Nachtraining. Ein beobachteter Unterschied ist deshalb nicht eindeutig dem Finanzkorpus
> zuzuschreiben. Das CB-LM ist die saubere Variante: identische Architektur, identischer
> Tokenizer, identisches Vokabular wie `roberta-base`, geprüft an der `config.json` im Archiv.
> Dort unterscheidet sich ausschliesslich das Vortrainingskorpus, und nur dieser Arm trägt die
> Aussage über fachliches Vortraining ohne Vorbehalt.

Das Archiv enthält **drei** Modelle, nicht eines: `roberta_paper` (Forschungspapiere),
`roberta_speech` (Reden) und `roberta_sp_pa` (beides). Alle drei sind `roberta-base` mit je
498 MB. Gewählt wird `roberta_speech`, weil FOMC-Minutes, Pressekonferenzen und Reden
gesprochener Kommunikation näher stehen als akademischen Papieren. `roberta_sp_pa` wird als
Gegenprobe mitgerechnet, falls die Zeit reicht; bei 498 MB je Modell ist das billig.

---

## 4. Hypothesen und Experimente

Für das Erstgespräch sind nur E0 und E1 festzulegen, also die Richtung. E2 bis E5 stehen als
Ausblick. Geschärft werden sie, sobald E1 Zahlen liefert, denn welche Vertiefung sich lohnt,
hängt vom Ergebnis von E1 ab.

### E0 · Baseline

Zufälliger Split, 3 Seeds, dieselben Aufteilungen wie im Autorenrepo. Erwartung: Macro-F1 nahe
an 0.669, der veröffentlichten base-Zahl.

Korrektheitschecks:

- **Overfitting-Test** auf einem Mini-Batch. Das Modell muss ihn auswendig lernen können, sonst
  ist der Trainingspfad kaputt.
- **Label-Permutationstest.** Labels durchmischen, die Accuracy muss auf Zufallsniveau fallen.
- **Konfusionsmatrix**, unter anderem als Kontrolle gegen ein vertauschtes Label-Mapping.
- **Datumsrekonstruktion.** Stichprobe gegen die Originaldokumente, dazu als automatischer
  Test: kein Satz mit COVID-Bezug darf vor 2020 datiert sein.
- **Überlappungscheck gegen das Referenzmodell**, sobald es verfügbar ist. `FOMC-RoBERTa` wurde
  auf einer bestimmten Aufteilung trainiert. Vor jeder Auswertung ist zu prüfen, ob die
  ausgewerteten Sätze in seinem Training vorkamen. Andernfalls kennt es die Antworten und
  liefert eine zu hohe Zahl, an der die eigene, korrekte Baseline dann scheinbar scheitert.
  Dieser Check ist der einzige Grund, das gesperrte Modell überhaupt zu brauchen.

### E1 · Regimewechsel

**Hypothese:** Bei chronologischem Split (Training bis 2015, Test ab 2016; zweiter Schnitt
Training bis 2019, Test ab 2020) fällt das Macro-F1 deutlich gegenüber dem zufälligen Split,
und der Abfall konzentriert sich auf die Klasse *dovish*, weil dovishe Sprache an der
Nullzinsgrenze anders formuliert ist als im Straffungszyklus 2022.

**Design:** identische Hyperparameter, identisches Trainingsvolumen, nur die Split-Regel
variiert. Mehrere Seeds mit Streuungsangabe, sonst ist der Effekt nicht vom Rauschen zu trennen.
Grundlage sind die rekonstruierten Dokumentdaten, nicht die Spalte `year`.

Grössen und Labelverteilung der beiden Schnitte auf den 2224 datierten Sätzen:

| Schnitt | Train | Test | Test: dovish / hawkish / neutral |
|---|---|---|---|
| bis 2015 gegen ab 2016 | 1526 | 698 | 191 / 192 / 315 |
| bis 2019 gegen ab 2020 | 1827 | 397 | 107 / 127 / 163 |

Der zweite Schnitt ist der schärfere Regimekontrast, hat aber die kleinere Testmenge. Beide
werden gerechnet. Die kleinste Testklasse umfasst 107 Sätze, Macro-F1 ist damit auf beiden
Schnitten aussagekräftig; die Streuung über Seeds wird trotzdem mitberichtet.

**Validierung.** Die Modellauswahl darf den Test nicht sehen. Ein Transformer lernt 1800 Sätze
innerhalb weniger Epochen auswendig, und wer den Checkpoint nach der Testmetrik aussucht, misst
sich selbst. Die Validierungsmenge wird deshalb aus dem Trainingsfenster gezogen, und zwar
**chronologisch an dessen Ende**, nicht zufällig: beim Schnitt 2020 also Training bis 2017,
Validierung 2018 bis 2019, Test ab 2020. Ein zufälliger Validierungsschnitt, wie ihn der
Autorencode verwendet, würde den Checkpoint auf einer Verteilung auswählen, die im Test nicht
mehr existiert, und damit genau den Effekt verwischen, den E1 messen soll.

### Ausblick

| | Inhalt |
|---|---|
| **E2 · Wo sitzt der Zerfall** | Der auf dem alten Regime trainierte Encoder wird eingefroren, geändert wird nur die lineare Trennlinie darüber (lineare Probes). Verglichen werden die alte Trennlinie und eine, die mit Labels aus dem neuen Regime neu gelernt wurde. Beide werden auf **derselben** Teilmenge des neuen Regimes getestet, die für das Lernen der neuen Trennlinie nicht benutzt wurde. Wird das Ergebnis mit der neuen Trennlinie deutlich besser, lag der Fehler im Kopf und wenige neue Labels reichen. Bleibt es schlecht, sitzt er in der Repräsentation und der Encoder selbst muss nachtrainiert werden. Zusätzlich dieselbe Messung auf den Hidden States eines Decoder-LLM. |
| **E3 · Anpassung** | Welche Strategie holt pro gelabeltem Satz aus dem neuen Regime am meisten zurück? Volles Fine-Tuning gegen LoRA gegen nur den Kopf, als Lernkurve. |
| **E4 · Entscheidungsnutzen** | Das Modell über **alle** Sätze eines Dokuments laufen lassen, die Scores je Dokument aggregieren und gegen die Tagesänderung von `DGS2` halten. Metrik ist die Richtungstrefferquote gegen die Nullhypothese „immer neutral“. Durch die Datumsrekonstruktion möglich. |
| **E5 · Robustheit** | Kontrafaktische Minimalpaare, selbst erstellt. Kippt das Modell bei „risks tilted to the upside“ gegen „downside“? |

#### Bereits geprüfte Randbedingungen

Drei Dinge sind an den Quellen nachgemessen und legen fest, wie E4 und E5 aussehen können.

**E4 braucht Inferenz über die vollen Dokumente.** Die Annotation ist eine Stichprobe fester
Grösse, keine Vollannotation: 403 Dokumente tragen im Mittel 5.1 annotierte Sätze, Median 5, und
212 davon haben exakt fünf. Die Dokumente selbst umfassen im Median 79 Sätze. Ein Stance-Score
aus fünf von 79 Sätzen bildet ein Dokument nicht ab. Gerechnet wird deshalb auf den 38169 Sätzen
aus `data/filtered_data/*_labeled/`, für die Bewertung des Modells bleiben die Annotationen.

**E4 muss über den vollen Zeitraum laufen.** Die Testmenge ab 2020 umfasst nur 67 Dokumente. Auf
67 Beobachtungen ist eine Richtungstrefferquote gegen „immer neutral“ praktisch nicht von Null
zu unterscheiden. E4 ist damit kein Regime-Experiment, sondern eine Aussage über den gesamten
Korpus.

**E5 kann den fertigen Datensatz nicht verwenden.** `fomc-communication-counterfactual` enthält
keine Minimalpaare, sondern je Satz drei automatisch erzeugte Varianten (PPLM, Polyjuice,
RELITC). RELITC ist in 275 von 494 Zeilen leer, in 101 der PPLM-Texte treten
Wiederholungsartefakte auf. Entscheidend ist aber die Struktur: die Spalte `Target` kennt nur
die Übergänge dovish → neutral, hawkish → neutral, neutral → dovish und neutral → hawkish.
Ein direkter Wechsel dovish gegen hawkish, also genau das „upside gegen downside“ aus der
Fragestellung, kommt nicht vor. Das ist kein Qualitätsmangel, den man wegfiltern kann. E5
braucht daher von Hand erstellte Paare, etwa 50 bis 100 Stück entlang fachlicher Gegensätze
(`upside`/`downside`, `hike`/`cut`, `transitory`/`persistent`, `accommodative`/`restrictive`).
Der Datensatz bleibt als Zweitmessung nutzbar, aber nicht als Grundlage.

**FRED liefert nur Handelstage.** `fredgraph.csv?id=DGS2` hat 13125 Zeilen ab 1976-06-01,
ausschliesslich Werktage und ohne Lücke gegen den Werktagskalender. Fehlende Werte an Feiertagen
sind leere Felder, nicht der früher übliche Punkt; `pandas` liest sie als `NaN`. Dokumente, die
auf einen Feiertag oder ein Wochenende fallen, werden auf den nächsten Handelstag gelegt, und
diese Regel wird im Notebook einmal festgeschrieben statt implizit zu entstehen.

---

## 5. Evaluationsplan

- **Primär:** Macro-F1, weil die drei Klassen unbalanciert sind. Accuracy nur als Beiwert.
- **Streuung:** jede Konfiguration über mindestens 3 Seeds, Mittelwert und Spanne. Bei 1980
  Trainingssätzen ist Einzellauf-Evidenz wertlos.
- **Vergleichbarkeit:** nur eine Variable je Vergleich, Configs versioniert im Notebook.
- **Nutzen:** Richtungstrefferquote auf Delta 2y gegen eine Nullhypothese „immer neutral“.
- **Negativergebnis:** Falls E1 keinen Abfall zeigt, ist das ein verwertbares Ergebnis.

**Machbarkeit:** Apple M4 Pro, 24 GB, MPS (gemessen). RoBERTa-base auf 1980 Sätzen dauert
geschätzt Minuten je Lauf. Der Datensatz ist klein, die Rechenzeit ist damit kein Risiko. Das
Risiko liegt in der statistischen Sorgfalt.

Alle Daten per Download, kein Scraping. Ein HuggingFace-Token wird gebraucht, und zwar nur für
das gesperrte Referenzmodell; für Datensatz, Autorenrepo, CB-LMs und FRED nicht. Der Token ist
vorhanden und hat das nötige Recht `canReadGatedRepos`, es fehlt allein die Freigabe durch die
Autoren. Fällt sie aus, greift das Ersatzmodell aus Kapitel 3.

---

## 6. Offene Punkte für den Coach

1. **Scope-Abgleich, der wichtigste Punkt.** Die im Spaces verlinkte MC-Beschreibung von 2024
   lautet „Generative Models and Attention“. Die Fassung vom 2026-09-08 ist deutlich breiter und
   nennt Transformer, SSL, Foundation Models und Modelladaption gleichrangig. Dieses Projekt ist
   nach der neuen Fassung klar im Scope, nach der alten nicht. **Das muss ausdrücklich abgenickt
   werden.**
2. **Umgang mit dem Datendefekt.** Die Spalte `year` des veröffentlichten Datensatzes ist nicht
   mit den Sätzen ausgerichtet (Kapitel 2). Der Befund ist belegt, die Rekonstruktion über die
   datierten Originaldateien funktioniert und kostet rund 10% der Annotationen. Zu entscheiden:
   reicht das, oder sollen die 256 mehrdeutigen Sätze von Hand zugeordnet werden. Zweitens, ob
   der Befund an die Autoren des Datensatzes gemeldet werden soll.
3. **Modellgrösse, entschieden.** Durchgehend base. Die Referenz auf HuggingFace ist
   RoBERTa-large, aber die Autoren haben ihre Gittersuche für base mitveröffentlicht. Damit gibt
   es eine base-Messlatte von 0.669, und ein large-Lauf zur Kalibrierung ist nicht nötig. Alle
   drei CB-LMs sind ohnehin base. Nur zur Kenntnis, keine Entscheidung nötig.
4. **Zugang zum Referenzmodell.** `gtfintechlab/FOMC-RoBERTa` ist gesperrt, die Freigabe läuft
   von Hand über die Autoren, die Anfrage ist gestellt. Das Ersatzmodell und die Bedingung, unter
   der es akzeptiert wird, stehen in Kapitel 3. Falls der Coach die Verwendung einer
   Drittkopie nicht mittragen will, entfällt nur der Überlappungscheck in E0.
5. **E5 nach dem Datenbefund.** Der geplante Datensatz trägt das Experiment nicht (Kapitel 4).
   Zu entscheiden: von Hand 50 bis 100 Paare erstellen, oder E5 durch ein generatives Verfahren
   ersetzen, das die Paare selbst erzeugt. Die zweite Variante würde zugleich LE3 abdecken.
6. **LE-Abdeckung.** Das Projekt trägt LE2 und LE4, nicht LE1 und nicht LE3. Falls LE3 gefordert
   ist, ist der Ausbau von E5 nach Punkt 5 der naheliegende Weg.

---

## 7. Quellen

- Aufgabenstellung: *VDL Mini-Challenge HS26, Investigating and Adapting Modern Deep-Learning
  Models*, Martin Melchior, FHNW.
- Shah, Paturi, Chava (2023): *Trillion Dollar Words: A New Financial Dataset, Task & Market
  Analysis*, ACL 2023. https://aclanthology.org/2023.acl-long.368/
- Code und Daten: https://github.com/gtfintechlab/fomc-hawkish-dovish
- Datensatz: https://huggingface.co/datasets/gtfintechlab/fomc_communication
- Referenzmodell: https://huggingface.co/gtfintechlab/FOMC-RoBERTa (gesperrt)
- Ersatz für das Referenzmodell: https://huggingface.co/tim9510019/FOMC-RoBERTa
- Kontrafaktische Variante: https://huggingface.co/datasets/TextCEsInFinance/fomc-communication-counterfactual
- FinBERT: https://huggingface.co/yiyanghkust/finbert-pretrain
- *Mind the Shift: Decoding Monetary Policy Stance from FOMC Statements with Large Language
  Models*, arXiv:2603.14313. https://arxiv.org/html/2603.14313
- BIS Working Paper 1215: *CB-LMs: language models for central banking*.
  https://www.bis.org/publ/work1215.htm
