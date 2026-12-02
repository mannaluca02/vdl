"""Evaluation der erzeugten Bilder.

Entscheid aus #4: Die Bildqualität wird nur mit der Kernel Inception Distance
(KID, Bińkowski et al. 2018) gemessen, kein FID. Die Begründung steht im
Notebook, Schritt 1. Sampling und Berechnung der KID folgen mit #10 in dieser
Datei.
"""

from __future__ import annotations

# Erzeugte Bilder pro Modell und Seed. Gleich gross ist die Stichprobe aus dem
# Train-Split für den Bezugspunkt Real gegen Real.
N_GENERATED = 1000

# Streuung der KID innerhalb eines Laufs: KID auf KID_SUBSETS zufälligen
# Teilmengen mit je KID_SUBSET_SIZE erzeugten und echten Bildern. Die
# Teilmengen müssen kleiner als N_GENERATED sein, sonst bestünde jede
# Teilmenge aus denselben erzeugten Bildern.
KID_SUBSET_SIZE = 500
KID_SUBSETS = 100

# Zahl der Merkmale pro Bild: Ausgabe der letzten Pooling-Schicht von
# Inception-v3, auf der KID und FID üblicherweise berechnet werden.
INCEPTION_DIM = 2048

if KID_SUBSET_SIZE >= N_GENERATED:
    raise ValueError("KID_SUBSET_SIZE muss kleiner als N_GENERATED sein")
