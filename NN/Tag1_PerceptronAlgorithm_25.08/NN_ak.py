import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import Perceptron
from sklearn.model_selection import GridSearchCV


#model definieren
model=Perceptron(eta0=1.0)#eta0 ist nicht die Lernrate. Wie stark die Rate/Gewicht/Parameter in der Formel angepasst wird , damit der neidrigste Fehlerquotient gefunden wird.

#Anzahl der Epochen, 1 Epoche =ein Durchlauf über alle Trainingsbeispiele.(Iterationen) 
model=Perceptron(max_iter=1000)

#Datensatzerzeugen
X,y= make_classification(# X= 1000 Datensätze und 10 Merkmalen, Y= ein Vektor der Länge 1000 (enthält 0 und 1,z.B. 0=Spam , 1=E-Mail)
    n_samples=1000, #Es werden 1000 Datensätze gewählt z.B. 1000 E-Mails
    n_features=10, #Jeder Datensatz hat 10 Merkmal
    n_informative=10,#Alle 10 Merkmale sind "Informativ" oder nicht redundant, d.h. Sie tragen zur Klassifizierung bei .
    n_redundant=0, #kein merkmal ist redundant.
    random_state=1 #sorgt dafür, dass du jedes Mal die gleichen Daten bekommst?
)

print(X.shape, y.shape) # zeigt die Form von X und Y an.


cv= RepeatedStratifiedKFold(#Daten werden in 10 Teile (Fold's) aufgeteilt. Die Klassenverteilung wird ausgeglichen sein. Beispiel Klassenverteilung 0=Spam, 1=E-Mail
    n_splits=10, #9 Teile fürs Training und 1 Teil fürs testen und das ganze 10mal damit jeder Teil einmal getestet wird. 
    n_repeats=3, #Der prozess wird 3 mal wiederholt, somit hat man 3 verschiedene Aufteilungen(Ergebnisse)--> 30 verschiedene Train/Test splits
    random_state=1
)

scores = cross_val_score(model, X,y,scoring='accuracy', cv=cv, n_jobs=-1) #was genau passiert hier?


print('Mean Accuracy: %.3f (%.3f)' % (np.mean(scores), np.std(scores)))
# Beispielausgabe: Mean Accuracy: 0.847 (0.052)
# → Die durchschnittliche Vorhersagegenauigkeit liegt bei 84,7 %, typischerweise zwischen 81 % und 89 %

# Interpretation:
# Hoher Mittelwert + niedrige Standardabweichung = Modell ist konstant gut.
# Niedriger Mittelwert + hohe Abweichung = Modell ist unzuverlässig.


model.fit(X,y) #warum nochmal ein fit und passen es an?speichert er es ein? wozu dann makeclassification?

row = [0.1277, -3.644, -2.233, -1.821, 1.755, 0.124, 1.034, 2.358, 1.010, 0.568] #neue datenpunkte frei erfunden?

#predict
yhat= model.predict([row])
print('predicted class: %d' % yhat[0])#%d = gesamtzahl, warum [0]?


#grid eta0

grid = dict()
grid['eta0'] = [0.0001, 0.001, 0.01, 0.1, 1.0]


search = GridSearchCV(model, grid, scoring='accuracy', cv=cv, n_jobs=1) #was macht das GridsearchCV? bestmögliche eta0 erkennen?
results = search.fit(X,y)

# Beste Ergebnisse anzeigen
print('Mean Accuracy: %.3f' % results.best_score_)
print('Config: %s' % results.best_params_)

#results.best_score_ = beste durchschnittliche Genauigkeit über die CV-Folds.
#results.best_params_ = beste Hyperparameter-Kombination, die dazu geführt hat.

means = results.cv_results_['mean_test_score']#woher cv_results und meantestscore?
params= results.cv_results_['params']# gleiche fragen wie oben
for mean, param in zip(means,params): #zip kombiniert
    print(">%.3f mit: %r" % (mean,param))


#grid iteration
model = Perceptron(eta0=0.0001)  # Lernrate fix auf 0.0001
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)

#grid iteration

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