# VDL Mini-Challenge: Sieht der Transformer die Landschaft oder nur ein Wasserzeichen?

**Zuordnung:** LE2, Attention und Transformers. **Status:** Alternativvorschlag; mit dem Coach abzustimmen.

## Aufgabe und Lernziel

Ich werde einen kleinen Vision Transformer (ViT) in PyTorch implementieren, der die sechs Landschaftsklassen des Intel-Datensatzes unterscheidet. Ich erkläre Bild-Patches, Positionsinformationen, Query/Key/Value und Multi-Head Self-Attention. Die Forschungsfrage lautet: Zeigen Attention-Maps zuverlässig, wenn das Modell eine künstliche Bildmarkierung als Abkürzung für seine Entscheidung verwendet?

## Experimente und Hypothesen

1. **Referenz:** Training auf Originalbildern. Eine zweite Variante derselben Architektur erhält Trainingsbilder mit einem kleinen farbigen Quadrat, dessen Farbe bei 95 % der Bilder zur Klasse passt. Architektur, Trainingsbudget und Datensplits bleiben gleich.
2. **Shortcut-Test:** Ich teste die Modelle auf korrekt markierten Bildern, Bildern ohne Marker und Bildern mit einer falschen Markerfarbe. Meine Hypothese: Das auf Markern trainierte Modell verliert beim Entfernen oder Vertauschen der Markierung stärker an Klassifikationsleistung.
3. **Attention prüfen:** Ich vergleiche rohe Attention-Maps mit Attention Rollout, das Informationen über mehrere Schichten zusammenführt. Ich messe die Gewichtung der bekannten Markerregion und verdecke hoch bewertete Patches. Als Kontrolle verdecke ich zufällig ausgewählte Patches derselben Gesamtfläche. Meine zweite Hypothese: Die Attention-Rangfolge sagt einen stärkeren Rückgang des Scores der ursprünglichen Vorhersageklasse voraus als zufällige Rangfolgen.

## Auswertung und Umfang

Die Daten werden vor dem Erzeugen der Markierungen getrennt. Auf Validierungsdaten werden Einstellungen festgelegt; das Testset dient der abschliessenden Auswertung. Ich berichte Accuracy, Macro-F1, Score-Veränderungen und Heatmaps und wiederhole beide Trainingsvarianten mit drei Seeds. Maskierungsartefakte und Unterschiede zwischen Attention-Methoden werden als Grenzen diskutiert; eine Heatmap allein gilt nicht als Erklärung.

Ein Probelauf mit kleinen Bildern bestimmt Modellgrösse und Rechenbudget. Das Ergebnis ist ein reproduzierbares Notebook mit Korrektheitsprüfungen, Befunden, Fehlerfällen und KI-Nutzungsprotokoll. Termine werden mit dem Coach vereinbart.

**Grundlagen:** [Vision Transformer](https://arxiv.org/abs/2010.11929), [Quantifying Attention Flow in Transformers](https://aclanthology.org/2020.acl-main.385/), [Shortcut Learning](https://arxiv.org/abs/2004.07780). Die Markerexperimente sind eine eigene Anwendung dieser Ideen.
