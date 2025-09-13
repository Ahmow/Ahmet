# Tag 1 Typen des Machinellen Lernens

## Vorlesung

Typen des Maschinellen Lernens im ML Verzeichnis

## Lineare Regression

https://thaddeus-segura.com/lasso-ridge/

The result is a best-fit line with a smaller slope, that will hopefully fit our test data better.w

## Aufgaben

### Aufgabe A

https://www.dropbox.com/scl/fi/fk3uoe25w17xad0r09h0g/Python_Machine_Learning_Projects_-_Tagliaferri_Morales_Birbeck_Wan.pdf?rlkey=0koh2j35b6h7xyv9vz4qjpsa9&dl=0

Studium Python Machine Learning Projects, Kap. 4

### Aufgabe B

Folgenden Algorithmus ausführen und verstehen: 
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)
print("Accuracy:", clf.score(X_test, y_test))