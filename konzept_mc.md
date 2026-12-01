# VDL Mini-Challenge: Wie wichtig ist die Information über den Zeitschritt bei Diffusionsmodellen?

**Paper:** Ho, Jain & Abbeel (NeurIPS 2020), *Denoising Diffusion Probabilistic Models*. [Lokales PDF](references/ddpm_ho2020.pdf) · [Frei zugängliches Paper](https://arxiv.org/abs/2006.11239)

**Zweites Paper:** Sun, Jiang, Zhao & He (ICML 2025), *Is Noise Conditioning Necessary for Denoising Generative Models?* [Frei zugängliches Paper](https://arxiv.org/abs/2502.13129)

**Status:** Thema mit dem Coach abgestimmt. Offen: Evaluationsplan um eine generative Metrik (FID/KID) oder einen eigenen Klassifikator ergänzen und dabei den Einfluss gemeinsamer Trainingsdaten berücksichtigen (Feedback Coach, 2026-10-27).

## Aufgabe und Lernziel

Ich werde die zentralen Trainings- und Sampling-Algorithmen des Papers in PyTorch implementieren und kleine Farbbilder erzeugen. Der  Datensatz ist Intel Image Classification mit sechs Landschaftsklassen. Ich beginne mit einem Probelauf bei 64 × 64 Pixeln; Endgültige Auflösung bleibt noch offen. Ein kleines U-Net lernt, das zu Bildern hinzugefügte Rauschen vorherzusagen. Ich werde den Vorwärts- und Rückwärtsprozess, die Timestep Embeddings und den Loss für die Rauschvorhersage erklären. Die Methode wird dafür im kleinen Massstab nachgebaut.

## Eigene Untersuchung

Verbessert die Information über den aktuellen Diffusionsschritt die Rauschvorhersage und die erzeugten Bilder? Meine Hypothese ist, dass diese Information dem Modell hilft, mit unterschiedlichen Rauschstärken umzugehen.

Die Baseline erhält den korrekten Zeitschritt. Das zu testende Modell erhält beim Training und Sampling ein konstantes Timestep Embedding. Architektur, Noise Schedule, Daten und Trainingsbudget bleiben bei beiden gleich. Ich werde den Vergleich mit drei Seeds wiederholen.

## Auswertung und Abgabe

Ich werde den Fehler der Rauschvorhersage auf zurückgehaltenen Daten mit dem **Mean Squared Error (MSE)** nach Zeitschritt vergleichen. Der MSE ist der Mittelwert der quadrierten Differenzen zwischen dem tatsächlich hinzugefügten und dem vom U-Net vorhergesagten Rauschen, gemittelt über alle Pixel, Farbkanäle und ausgewerteten Bilder. Ein niedrigerer MSE bedeutet eine genauere Rauschvorhersage. Dazu kommen Bildraster ohne Auswahl besonders guter Beispiele, die sichtbare Vielfalt und die Sampling-Laufzeit. Der Vorhersagefehler allein gilt nicht als Nachweis für die Qualität der Bildgenerierung. Vor den Hauptexperimenten stehen Korrektheitsprüfungen und ein Probelauf zur Laufzeitmessung.

Das Ergebnis ist ein reproduzierbares Notebook mit Befunden, Fehlerfällen, Abweichungen vom Paper und einer Dokumentation der KI-Nutzung. Modellgrösse, Trainingsbudget und Checkpoint-Termine werden nach dem Probelauf mit dem Coach vereinbart.

## Ressourcen

Für die lokale Entwicklung steht ein MacBook mit M4 Pro zur Verfügung. Das Training ist auf AWS geplant; dafür stehen rund 100 CHF bzw. USD AWS-Guthaben zur Verfügung (genaue Guthabenwährung noch zu bestätigen). Das Zeitbudget bleibt offen.
