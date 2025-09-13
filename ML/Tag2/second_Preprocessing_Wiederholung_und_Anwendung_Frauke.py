# -*- coding: utf-8 -*-
"""
Created on Tue Dec 17 11:14:06 2024

@author: frauk
"""

# =============================================================================
# Preprocessing – Encoding und Scaling
# =============================================================================


# =============================================================================
# 1. StandardScaler
# =============================================================================

# Der StandardScaler ist eine Methode der Datenvorverarbeitung, die dafür sorgt, dass die Features (Spalten)
# in einem Datensatz eine standardisierte Skala haben. Es wird häufig angewendet, wenn Daten verschiedene 
# Maßstäbe haben, zum Beispiel bei Algorithmen, die auf der Berechnung von Entfernungen basieren 
# (wie KNN, SVM oder lineare Regression)

# Der StandardScaler ist wie ein "Normalisierer", der Daten so umwandelt, dass:
# Der Durchschnitt (Mittelwert) = 0 wird
# Die Streuung (Standardabweichung) = 1 wird

# Original-Daten:    [100, 200, 300]
# Nach Skalierung:   [-1.22, 0, 1.22]   

# Die Formel: Neuer Wert = (Alter Wert - Mittelwert) / Standardabweichung
# Standardabweichung hat eigene Formell, bitte nachschlagen

# Vorteile:

# Ausreißer beeinflussen weniger stark
# Gut für viele Machine Learning Algorithmen
# Macht verschiedene Merkmale vergleichbar

# Wann verwendet man ihn?

# Bei den meisten Machine Learning Modellen
# Wenn die Daten einer Normalverteilung ähneln
# Wenn Ausreißer vorhanden sind


from sklearn.preprocessing import StandardScaler
import numpy as np

X_train = np.array([
    [1.0, 2.0, 3.0],
    [2.0, 3.0, 4.0],
    [3.0, 4.0, 5.0],
    [4.0, 5.0, 6.0],
    [5.0, 6.0, 7.0]
])

X_test = np.array([
    [6.0, 7.0, 8.0],
    [7.0, 8.0, 9.0]
])

scaler = StandardScaler()                       # 1. Instanz des Scalers erstellen

scaler.fit(X_train)                             # 2. Scaler auf die Trainingsdaten anpassen

X_train_scaled = scaler.transform(X_train)      # 3. Trainings- und Testdaten transformieren
X_test_scaled = scaler.transform(X_test)

print("Skalierte Trainingsdaten:")
print(X_train_scaled)
print("\nSkalierte Testdaten:")
print(X_test_scaled)



# Wichtig:

# Erst auf Trainingsdaten anwenden (fit)
# Dann diese Werte für Test- und neue Daten verwenden (transform)
# Wenn wir den Scaler auf ALLE Daten anwenden würden:

# # FALSCH
# scaler.fit(alle_daten)  # Hier sieht der Scaler auch die Testdaten!

# Dann kennt unser Modell schon Informationen aus den Testdaten
# Das nennt man "Data Leakage" (Datenleck),  Das Ergebnis wäre zu optimistisch

    
# # RICHTIG
# scaler.fit(X_train)                         # Nur von Trainingsdaten lernen
# X_train_scaled = scaler.transform(X_train)  # Trainingsdaten umwandeln
# X_test_scaled = scaler.transform(X_test)    # Testdaten mit GLEICHEN Werten umwandeln  


# =============================================================================
# 2. MinMaxScaler
# =============================================================================

# Der MinMaxScaler wird ebenfalls verwendet, um die Daten auf denselben Maßstab zu bringen, 
# aber auf eine andere Weise: Minimierung und Maximierung der Werte innerhalb jedes Features (also jeder Spalte)

# Was macht der MinMaxScaler?
# Der MinMaxScaler ist wie ein Maßstab-Umwandler, 
# der alle Zahlen auf einen Bereich zwischen 0 und 1 bringt:

# Der kleinste Wert wird zu 0, der größte Wert wird zu 1
# Alle Werte dazwischen werden entsprechend verteilt


from sklearn.preprocessing import MinMaxScaler
import numpy as np


X = np.array([[10, 20, 30],                 # Beispiel-Datenmatrix erstellen
              [15, 25, 35],
              [25, 30, 40]])

scaler = MinMaxScaler()                     # MinMaxScaler-Objekt erstellen
X_scaled = scaler.fit_transform(X)          # Daten skalieren
print(X_scaled)                             # Ausgabe der skalierten Daten


# Am Beispiel:

# Original-Daten:  [10, 20, 30]  
# Nach Skalierung: [0.0, 0.5, 1.0]
# Die Formel dafür ist:

# Neuer Wert = (Alter Wert - Minimum) / (Maximum - Minimum)

# Vorteile:

# Alle Werte liegen zwischen 0 und 1
# Die Verhältnisse zwischen den Werten bleiben erhalten
# Gut für Daten, die keine Ausreißer haben

# Wann verwendet man ihn?

# Bei Bilddaten (Pixel-Werte auf 0-1 skalieren)
# Bei Features, die einen festen Wertebereich haben sollen
# Wenn Algorithmen Werte zwischen 0 und 1 erwarten



# =============================================================================
# 3. RobustScaler
# =============================================================================


# Der RobustScaler ist wie ein "Ausreißer-resistenter" Skalierer:

# Verwendet den Median statt Mittelwert
# Verwendet Quartile statt Standardabweichung
# Ist unempfindlich gegen Ausreißer (extreme Werte)

# Am Beispiel:

# Original-Daten: [1, 2, 3, 100]  # 100 ist ein Ausreißer
# StandardScaler: [-0.5, -0.4, -0.3, 1.2]  # Stark vom Ausreißer beeinflusst
# RobustScaler:   [-1.0, 0.0, 1.0, 32.3]   # Weniger vom Ausreißer beeinflusst


# =============================================================================
# Beispiel 1
# =============================================================================

# https://pieriantraining.com/complete-guide-to-feature-scaling-in-scikit-learn/
#`load_boston` has been removed from scikit-learn since version 1.2.

from sklearn.preprocessing import RobustScaler
from sklearn.datasets import load_wine

boston = load_wine()                          # Load Boston Housing dataset
scaler = RobustScaler()                         # Initialize RobustScaler
X_scaled = scaler.fit_transform(boston.data)    # Fit and transform data

print(boston)
print(X_scaled)



# =============================================================================
# Beispiel 2:
# =============================================================================

from sklearn.preprocessing import RobustScaler
import numpy as np

X = np.array([[10, 100, 1000],              # Beispiel-Daten mit Ausreißern
              [15, 110, 1050],
              [25, 120, 2000],              # Ausreißer
              [20, 115, 1020]])

scaler = RobustScaler()                     # RobustScaler-Objekt erstellen
X_scaled = scaler.fit_transform(X)          # Daten skalieren

print("Originale Daten:")
print(X)
print("\nSkalierte Daten (RobustScaler):")
print(X_scaled)



# =============================================================================
# Beispiel 2: Vergleich 
# =============================================================================

from sklearn.preprocessing import RobustScaler, StandardScaler
import numpy as np

# Beispiel-Daten mit vielen Ausreißern
X = np.array([
    [100, 2000, 30],      # normal
    [95, 2100, 32],       # normal
    [105, 1950, 28],      # normal
    [98, 2050, 31],       # normal
    [500, 2000, 31],      # Ausreißer in Spalte 1
    [102, 5000, 29],      # Ausreißer in Spalte 2
    [97, 2150, 100],      # Ausreißer in Spalte 3
    [1000, 1980, 31],     # Ausreißer in Spalte 1
    [101, 10000, 33],     # Extremer Ausreißer in Spalte 2
    [99, 2020, 200]       # Extremer Ausreißer in Spalte 3
])

# Scaler im Vergleich
robust_scaler = RobustScaler()
standard_scaler = StandardScaler()

# Daten mit beiden Methoden skalieren
X_robust = robust_scaler.fit_transform(X)
X_standard = standard_scaler.fit_transform(X)

print("Originale Daten:")
print(X)
print("\nSkalierte Daten (RobustScaler):")
print(X_robust)
print("\nSkalierte Daten (StandardScaler):")
print(X_standard)

# Vergleich der Streuung für jede Spalte
print("\nStreuung der Werte:")
print("RobustScaler:", np.std(X_robust, axis=0))
print("StandardScaler:", np.std(X_standard, axis=0))



# =============================================================================
# 4. MaxAbsScaler
# =============================================================================


# Der MaxAbsScaler ist wie ein "Maximum-Teiler":

# Teilt alle Werte durch den größten absoluten Wert
# Der größte Wert wird zu 1 oder -1
# Alle anderen Werte liegen dann zwischen -1 und 1
# Am Beispiel:

# Original-Daten:    [-4, 2, -8, 6]
# Größter Betrag:    8
# Nach Skalierung:   [-0.5, 0.25, -1.0, 0.75]

# Die Formel ist sehr einfach:

# Neuer Wert = Alter Wert / Maximum(|Werte|)
# |Werte| bedeutet "Betrag der Werte"

# Vorteile:

# Behält das Vorzeichen (plus/minus)
# Gut für dünn besetzte Daten (viele Nullen)
# Sehr einfach zu verstehen

# Wann verwendet man ihn?

# Bei Daten mit positiven und negativen Werten
# Bei Textdaten (TF-IDF Vektoren)
# Wenn Null-Werte wichtig sind




from sklearn.preprocessing import MaxAbsScaler
import numpy as np

# Create sample data
X = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

# Create MaxAbsScaler object
scaler = MaxAbsScaler()

# Fit and transform the data
X_scaled = scaler.fit_transform(X)

print(X_scaled)



from sklearn.preprocessing import MaxAbsScaler
import numpy as np

# Beispieldaten mit positiven und negativen Zahlen
X = np.array([
    [-100, 50, -30],    # Aktienkursschwankungen
    [80, -70, 20],      # in verschiedenen Zeiträumen
    [-50, -20, -80],    
    [30, 40, 100],      # 100 ist der größte absolute Wert
    [-90, 60, -10]
])

# MaxAbsScaler erstellen
scaler = MaxAbsScaler()

# Daten skalieren
X_scaled = scaler.fit_transform(X)

# Ausgabe zum Vergleich
print("Originale Daten:")
print(X)
print("\nSkalierte Daten:")
print(X_scaled)

# Zur Veranschaulichung: Maximum der Beträge für jede Spalte
print("\nMaximale Beträge in den originalen Daten:")
print(np.max(np.abs(X), axis=0))


# %%

# =============================================================================
# 5. Vergleich Scaler
# =============================================================================

"""
Übersicht über alle Scaler soweit
"""

from sklearn.preprocessing import MaxAbsScaler, StandardScaler, MinMaxScaler, RobustScaler
import numpy as np
#import pandas as pd

# Beispieldaten mit positiven und negativen Zahlen
X = np.array([
    [-100, 50, -30],    # Gemischte Werte
    [80, -70, 20],      # Positive und negative
    [-50, -20, -80],    # Einige Ausreißer
    [30, 40, 100],      # Extreme Werte
    [-90, 60, -10]
])

# Verschiedene Scaler erstellen
scalers = {
    'MaxAbsScaler': MaxAbsScaler(),
    'StandardScaler': StandardScaler(),
    'MinMaxScaler': MinMaxScaler(),
    'RobustScaler': RobustScaler()
}

# Alle Scaler anwenden und Ergebnisse speichern
results = {}
for name, scaler in scalers.items():
    results[name] = scaler.fit_transform(X)

# Ergebnisse ausgeben
print("Originale Daten:")
print(X)
print("\nVergleich der verschiedenen Scaler:")
for name, scaled_data in results.items():
    print(f"\n{name}:")
    print(scaled_data)

# Statistiken für jeden Scaler
print("\nStatistiken für jeden Scaler:")
for name, scaled_data in results.items():
    print(f"\n{name}:")
    print(f"Min: {scaled_data.min(axis=0)}")
    print(f"Max: {scaled_data.max(axis=0)}")
    print(f"Mittelwert: {scaled_data.mean(axis=0)}")
    print(f"Standardabweichung: {scaled_data.std(axis=0)}")



# Hauptunterschiede:

# MaxAbsScaler:
# Skaliert auf [-1, 1]
# Behält Null-Werte
# Teilt durch maximalen Absolutwert

# StandardScaler:
# Mittelwert = 0
# Standardabweichung = 1
# Gut für normalverteilte Daten

# MinMaxScaler:
# Skaliert auf [0, 1]
# Behält Verhältnisse bei
# Empfindlich gegen Ausreißer

# RobustScaler:
# Nutzt Median und Quartile
# Robust gegen Ausreißer
# Gut für schiefe Verteilungen
# Typische Anwendungsfälle:

# MaxAbsScaler:
# Sparse Daten
# Text-Daten
# Wenn Null wichtig ist

# StandardScaler:
# Machine Learning Algorithmen
# Normalverteilte Daten
# Vergleichbare Features

# MinMaxScaler:
# Neuronale Netze
# Bildverarbeitung
# Feste Grenzen wichtig

# RobustScaler:
# Daten mit Ausreißern
# Finanzdaten
# Sensordaten


