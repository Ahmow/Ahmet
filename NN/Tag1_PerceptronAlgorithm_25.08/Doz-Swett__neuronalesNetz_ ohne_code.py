# -*- coding: utf-8 -*-
"""
Created on Mon May 19 13:33:11 2025

@author: swetlana
"""
from numpy import mean
from numpy import std # standard deviation among axis 
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import Perceptron
from sklearn.model_selection import GridSearchCV 

#%%

# Model definieren

# Datensatz erstellen
X, y = make_classification(n_samples=1000, n_features=10, n_informative=10, n_redundant=0, random_state=1)

# Datensatz evaluieren
print(X.shape, y.shape)

# Definiere die Methode zur Modellauswertung oder Lernrate
# GridSearchCV hilft dabei, automatisch die besten Einstellungen (Hyperparameter) für dein Modell zu finden.
# "Grid Search" = Testet alle möglichen Kombinationen der von dir angegebenen Parameter.
# CV (Cross-Validation) = Bewertet jede Kombination mehrfach, um zuverlässige Ergebnisse zu gewährleisten.
# cv = -----

# Modell evaluieren
# scoring='accuracy' → Measures success by 
# correct prediction rate.
# scores = cross_val_score(------------)

# Accuracy
print('Mean Accuracy: %.3f (%.3f)' %'' )#(mean(scores), std(scores)))


# Ergebnis zusammenfassen – In diesem Fall sehen wir, dass das Modell eine
# durchschnittliche Genauigkeit (mean accuracy) von etwa xx,x % erreicht hat.
# Die Zahlen sind auf drei Stellen formatiert.
# Das ± 0.0zy bedeutet: Die Genauigkeit schwankt typischerweise zwischen xx,x + 0.0zy % und xx,x - 0.0zy %

# Hoher Mittelwert + niedrige Standardabweichung = Modell ist konstant gut.
# Niedriger Mittelwert + hohe Standardabweichung = Modell ist unzuverlässig



#%% evaluate the model


# Datensatz erstellen
X, y = make_classification(n_samples=1000, n_features=10, n_informative=10, n_redundant=0, random_state=1)

# Model definieren Perceptron

# fit Modell

# neue Zeile mit Daten:
row = [0.12777556,-3.64400522,-2.23268854,-1.82114386,1.75466361,0.1243966,1.03397657,2.35822076,1.01001752,0.56768485]

# Vorhersage

# Predicted Class: 1 or 0
print('Predicted Class: %d' )

# Wichtigste Erkenntnisse (Takeaways):
# Modellauswertung:
#   mean(scores) = durchschnittliche Genauigkeit
#   std(scores) = Schwankung / Zuverlässigkeit der Leistung

# Ablauf: Training und Vorhersage
#   Daten erzeugen → Modell trainieren → Modell an neuen Beispielen testen

# Perzeptron-Grundlagen:
#   Einfaches, aber effektives Modell für linear trennbare Daten.
#   Gibt als Ausgabe 0 oder 1 zurück, basierend auf erlernten Mustern.

#%%

#%% Hyperparameter testen – z. B. Lernrate oder Anzahl der Epochen

# Grid definieren


# Wir erstellen eine Liste von Lernraten (eta0), die getestet werden sollen.
# Denk daran wie an Lern-Geschwindigkeiten:
# 0.0001 = sehr langsames Lernen (wie ein Lehrbuch Wort für Wort lesen)
# 1.0 = sehr schnelles Lernen (wie das Buch in 5 Minuten überfliegen)


#%%
# Datensatz erstellen
X, y = make_classification(n_samples=1000, n_features=10, n_informative=10, n_redundant=0, random_state=1)

# Modell definieren perceptron


# Bewertungsmethode definieren – testen durch Cross-Validation
# cv = ---

# Grid Search definieren – automatisches Hyperparameter-Tuning starten

# n_jobs=-1 → verwendet alle verfügbaren CPU-Kerne (wie mehrere Trainer parallel arbeiten lassen)

# Suche durchführen (Fit führt alle Tests aus)


# Beste Ergebnisse zusammenfassen
print('Mittlere Genauigkeit: %.3f' )
# Beispiel: Das Modell hatte mit dieser Einstellung eine mittlere Trefferquote von xx,x %

print('Beste Einstellung: %s' )
# Beispiel: Die beste Lernrate war? Eher schnell? Eher langsam?

#%%

# Alle getesteten Kombinationen ausgeben


#%%

#%% Anzahl der Epochen testen

# Datensatz definieren
X, y = make_classification(n_samples=1000, n_features=10, n_informative=10, n_redundant=0, random_state=1)

# Modell mit fixer Lernrate definieren


# Bewertungsmethode wie zuvor


# Grid definieren – hier für die Trainingsdurchläufe (max_iter)

# Von wenig Training (billig) bis sehr viel Training (teuer)

# Grid Search Setup


# Suche ausführen

# Beste Konfiguration ausgeben
print('Mittlere Genauigkeit: %.3f' )
print('Beste Konfiguration: %s' )

# Alle getesteten Kombinationen auflisten



#%%
# ZUSAMMENFASSUNG

# Wir haben künstliche Daten erstellt, um das Modell zu testen.
# Eine Lernrate festgelegt.
# Verschiedene Anzahlen von Trainingsdurchläufen (Epochen) getestet.
# Herausgefunden: ?? Durchläufe liefern die beste Genauigkeit!























