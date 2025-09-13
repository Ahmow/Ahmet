# -*- coding: utf-8 -*-
"""
Created on Mon May 19 15:10:41 2025

@author: swett
"""

# Gewichtsanpassung nach der Lernregel:
# weights(t + 1) = weights(t) + learning_rate * (erwartet_i – vorhergesagt_i) * input_i

# Aktivierung = Summe aus (Gewichte * Eingaben) + Bias
# Wenn die Aktivierung > 0 ist, gibt das Modell 1 zurück, sonst 0.

# Vorhersage 1: Wenn Aktivierung > 0.0
# Vorhersage 0: Wenn Aktivierung ≤ 0.0

# Der Perceptron-Classifier ist ein lineares Modell für binäre Klassifikation.
# Zeigt: Wie man ein Modell trainiert, bewertet und Vorhersagen trifft – mit Scikit-Learn.

# Zeigt, wie man die besten Einstellungen (z. B. Lernrate, Epochen) für das Perzeptron findet.

#%% Build Perceptron 

# evaluate a perceptron model on the dataset
from numpy import mean
from numpy import std # standard deviation among axis 
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import Perceptron
from sklearn.model_selection import GridSearchCV # GridSearchCV: A "coach" that makes the player try all learning rates (eta0).

#%% Fit the Model (eg learning rate)

# Modell definieren
model = Perceptron(eta0=1.0)  # Lernrate = 1.0

# Modell mit bestimmter Anzahl Epochen (Trainingsdurchläufe)
model = Perceptron(max_iter=1000)  # z. B. 1000 Epochen

# Datensatz erzeugen
X, y = make_classification(n_samples=1000, n_features=10, n_informative=10, n_redundant=0, random_state=1)
# Beispiel: 1000 E-Mails mit 10 relevanten Eigenschaften

#%% Datensatz prüfen
print(X.shape, y.shape)  # Zeigt: Form des Eingabearrays (1000, 10) und der Zielvariable (1000,)

#%% Modell evaluieren


cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
# 10-fache Kreuzvalidierung, 3 Wiederholungen = insgesamt 30 Trainings-/Testdurchläufe

scores = cross_val_score(model, X, y, scoring='accuracy', cv=cv, n_jobs=-1)

print('Mean Accuracy: %.3f (%.3f)' % (mean(scores), std(scores)))
# Beispielausgabe: Mean Accuracy: 0.847 (0.052)
# → Die durchschnittliche Vorhersagegenauigkeit liegt bei 84,7 %, typischerweise zwischen 81 % und 89 %

# Interpretation:
# Hoher Mittelwert + niedrige Standardabweichung = Modell ist konstant gut.
# Niedriger Mittelwert + hohe Abweichung = Modell ist unzuverlässig.



#%% Modell testen mit neuer Eingabe
model.fit(X, y)  # Modell auf alle Daten trainieren

# Neue Test-Eingabe mit 10 Merkmalen
row = [0.1277, -3.644, -2.233, -1.821, 1.755, 0.124, 1.034, 2.358, 1.010, 0.568]

yhat = model.predict([row])  # Vorhersage treffen
print('Predicted Class: %d' % yhat[0])


#%% Hyperparameter: Lernrate testen

grid = dict()
grid['eta0'] = [0.0001, 0.001, 0.01, 0.1, 1.0]
# Verschiedene Lernraten testen – von „super langsam“ bis „sehr schnell“

search = GridSearchCV(model, grid, scoring='accuracy', cv=cv, n_jobs=-1)
results = search.fit(X, y)

# Beste Ergebnisse anzeigen
print('Mean Accuracy: %.3f' % results.best_score_)
print('Config: %s' % results.best_params_)

# Alle getesteten Kombinationen anzeigen
means = results.cv_results_['mean_test_score']
params = results.cv_results_['params']
for mean, param in zip(means, params):
    print(">%.3f mit: %r" % (mean, param))

#%% Hyperparameter: Anzahl Epochen (max_iter) testen

model = Perceptron(eta0=0.0001)  # Lernrate fix auf 0.0001
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)


grid = dict()
grid['max_iter'] = [1, 10, 100, 1000, 10000]
# Von minimalem Training (1 Durchlauf) bis sehr viel Training (10.000 Durchläufe)

search = GridSearchCV(model, grid, scoring='accuracy', cv=cv, n_jobs=-1)
results = search.fit(X, y)

print('Mean Accuracy: %.3f' % results.best_score_)
print('Config: %s' % results.best_params_)

means = results.cv_results_['mean_test_score']
params = results.cv_results_['params']
for mean, param in zip(means, params):
    print(">%.3f with: %r" % (mean, param))


#%% Fazit
# Wir haben künstliche Daten generiert.
# Eine sehr langsame Lernrate (0.0001) verwendet.
# Unterschiedliche Trainingslängen (Epochen) getestet.
# Ergebnis: 10 Durchläufe waren optimal für dieses Setup.



















