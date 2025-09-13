# -*- coding: utf-8 -*-
"""
Created on Fri Mar 28 11:44:37 2025

@author: Abdullah Kaplan
"""

"""
IRIS KLASSIFIZIERUNGSBEISPIEL - mit PyTorch
Diese Überschrift zeigt das Hauptziel des Projekts und die verwendete Technologie.
Ziel: Dem Leser schnell Informationen über den Projektinhalt geben.

Dieser Code löst ein klassisches Problem im maschinellen Lernen - die Klassifizierung von Iris-Blumenarten -
mit Hilfe der PyTorch-Bibliothek. Das Projekt bietet eine grundlegende neuronale Netzwerkanwendung
für Anfänger und führt gleichzeitig in die Grundkomponenten von PyTorch ein.

Warum der Iris-Datensatz?
- Kleine Größe und schnelle Trainingszeit
- Gut verstandenes und klares Klassifizierungsproblem
- Anerkannter Referenzdatensatz im maschinellen Lernen
- Bietet grundlegende Komplexität mit 4 Merkmalen und 3 Klassen

Projektziele und Anwendungsszenarien:
1. Verständnis der grundlegenden neuronalen Netzwerkarchitektur
2. Lernen der Grundkomponenten von PyTorch (Tensor, nn.Module, Optimierung)
3. Erfahrung mit kleinen Datensätzen sammeln
4. Einführung in Klassifizierungsprobleme
5. Fähigkeit zur Bewertung der Modellleistung entwickeln

Projektschritte:
1. Laden und Vorverarbeitung des Datensatzes
2. Entwurf des neuronalen Netzwerkmodells
3. Training des Modells
4. Leistungsbewertung
5. Visualisierung der Ergebnisse
"""

# =============================================
# 1. NOTWENDIGE BIBLIOTHEKEN LADEN
# =============================================
"""
Gründe für die Bibliotheksauswahl:
- PyTorch: Flexible und leistungsstarke Deep-Learning-Bibliothek, bietet dynamische Berechnungsgraphen
- Pandas: Standardbibliothek für Datenverarbeitung und -analyse
- Matplotlib: Bietet grundlegende Visualisierungswerkzeuge
- scikit-learn: Bietet einfache und effektive Tools für die Datenaufteilung
"""

import torch  
"""
PyTorch-Bibliothek: Grundbibliothek zum Erstellen von Deep-Learning-Modellen
Warum: Ausgewählt wegen flexibler Struktur und breitem Anwendungsbereich
Grundlegende Tensor-Operationen und GPU-Unterstützung
"""

import torch.nn as nn  
"""
Neuronale Netzwerkmodule: Enthält Komponenten wie Schichten, Verlustfunktionen
Ziel: Bereitstellung der grundlegenden Strukturen für den Modellaufbau
Schichten und Module für neuronale Netze
"""

import torch.nn.functional as F  
"""
Aktivierungsfunktionen und andere funktionale Operationen
Warum: Ermöglicht einfachen Zugriff auf Aktivierungsfunktionen wie ReLU
Aktivierungsfunktionen und Verlustberechnungen
"""

import pandas as pd  
"""
Datenverarbeitungs- und Analysebibliothek
Ziel: Wird zum Laden und Verarbeiten des Datensatzes verwendet
Datenladen und Vorverarbeitung
"""

import matplotlib.pyplot as plt  
"""
Datenvisualisierungsbibliothek
Warum: Zur Visualisierung der Datenverteilung und Ergebnisse
Daten- und Ergebnisvisualisierung
"""

from sklearn.model_selection import train_test_split  
"""
Funktion zur Aufteilung der Daten in Trainings- und Testsets
Ziel: Daten für die Modellleistungsbewertung aufteilen
Daten in Trainings- und Testdaten teilen
"""

# =============================================
# 2. DATENSATZ LADEN UND VORBEREITEN
# =============================================
"""
Schritte und Gründe für die Datenvorbereitung:

1. Daten laden:
- Verwendung des UCI Machine Learning Repository: Ursprüngliche Quelle des Datensatzes
- Keine Header: Originaldatensatz enthält keine Spaltennamen

2. Daten bereinigen:
- Keine fehlenden Daten: Iris-Datensatz ist sauber und vollständig
- Keine Ausreißerprüfung: Wegen der kleinen und sauberen Datenmenge

3. Vorverarbeitung:
- Kategorische Werte in Zahlen umwandeln: Neuronale Netze arbeiten mit numerischen Eingaben
- Keine Normalisierung: In diesem einfachen Beispiel nicht notwendig
"""

df = pd.read_csv('https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data',
                 header=None,
                 names=['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species'])
"""
Daten laden:
- Direktes Lesen von URL: Um aktuelle Version des Datensatzes zu erhalten
- header=None: Weil Originaldaten keine Spaltennamen haben
- names-Parameter: Zum Zuweisen von aussagekräftigen Spaltennamen
"""

df['species_category'] = df['species'].map(
    {'Iris-setosa': 0, 'Iris-versicolor': 1, 'Iris-virginica': 2}
)
"""
Kategorische Artnamen in numerische Werte umwandeln:
Ziel: In ein numerisches Format umwandeln, das das neuronale Netz verarbeiten kann
Warum: Machine-Learning-Modelle arbeiten meist mit numerischen Eingaben
"""

labels = ['Iris setosa', 'Iris versicolor', 'Iris virginica']
"""
Artbezeichnungen: Für die Visualisierung
Warum: Numerische Werte in verständliche Bezeichnungen umwandeln
"""

plt.figure(figsize=(7, 5))
"""
Neue Figur erstellen: 7x5 Zoll groß
Ziel: Größe der Visualisierung kontrollieren
"""

plt.scatter(df['sepal_length'].values, 
            df['sepal_width'].values,
            c=df['species_category'].values)
"""
Scatter-Plot erstellen:
- X-Achse: Sepal-Länge
- Y-Achse: Sepal-Breite
- Farben: Nach Artkategorien
Ziel: Datenverteilung und Trennung der Klassen beobachten
"""

plt.colorbar(ticks=[0, 1, 2], 
             format=plt.FuncFormatter(lambda i, *args: labels[i]))
"""
Farbbalken hinzufügen:
- ticks: Markierungen auf dem Farbbalken
- format: Numerische Werte in Bezeichnungen umwandeln
Warum: Einfacheres Verständnis der Grafik
"""

plt.xlabel('sepal length(cm)')
"""
X-Achsen-Beschriftung
"""

plt.ylabel('sepal width(cm)')
"""
Y-Achsen-Beschriftung
"""

plt.tight_layout()
"""
Grafik anpassen: Randoptimierung
"""

plt.show()
"""
Grafik anzeigen
"""

X = df.iloc[:, 0:4].values
"""
Merkmalsmatrix: Erste 4 Spalten (Blumenmessungen)
Warum: Eingabedaten, die das Modell lernen soll
"""

y = df.iloc[:, 5].values
"""
Zielvariable: 5. Spalte (Artkategorie)
Ziel: Ausgaben, die das Modell vorhersagen soll
"""

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
"""
Daten aufteilen:
- test_size=0.2: 20% der Daten für Tests
- random_state=42: Fester Zufallsseed für Reproduzierbarkeit
Warum: Allgemeine Fähigkeit des Modells messen
"""

X_train = torch.FloatTensor(X_train)
"""
Trainingsdaten in PyTorch-Tensor umwandeln (float-Typ)
Ziel: PyTorch-Modelle arbeiten mit Tensoren
"""

X_test = torch.FloatTensor(X_test)
"""
Testdaten in PyTorch-Tensor umwandeln
"""

y_train = torch.LongTensor(y_train)
"""
Trainingslabels in Long-Tensor umwandeln
Warum: Klassenindizes müssen ganze Zahlen sein
"""

y_test = torch.LongTensor(y_test)
"""
Testlabels in Long-Tensor umwandeln
"""

# =============================================
# 3. NEURONALES NETZMODEL DEFINIEREN
# =============================================
"""
Entscheidungen zum Modelldesign:
1. Anzahl der Schichten: 3 (1 Eingabe, 1 versteckt, 1 Ausgabe)
2. Anzahl der Neuronen:
   - Eingabe: 4 (Anzahl der Merkmale)
   - Versteckte Schicht 1: 120 (optimaler Wert durch Versuch)
   - Versteckte Schicht 2: 84 (~70% der vorherigen Schicht)
   - Ausgabe: 3 (Anzahl der Klassen)
3. Aktivierungsfunktion: ReLU
4. Keine Aktivierung in der Ausgabeschicht:
   - CrossEntropyLoss enthält bereits Softmax
"""

class NeuralNet(nn.Module):
    """
    Benutzerdefinierte Netzwerkklasse: Abgeleitet von nn.Module
    Warum: Benutzerdefinierte Modelle werden in PyTorch so erstellt
    """
    
    def __init__(self, in_features=4, out_features=3):
        """
        Modellinitialisierung:
        - in_features: Anzahl der Eingabemerkmale (4 Messungen)
        - out_features: Anzahl der Ausgabeklassen (3 Arten)
        """
        super().__init__()
        """
        Konstruktor der Elternklasse aufrufen
        Warum: Um Grundfunktionen von PyTorch nutzen zu können
        """
        self.fc1 = nn.Linear(in_features=in_features, out_features=120)
        """
        Erste vollverbundene Schicht: 4 -> 120 Neuronen
        Ziel: Eingabedaten in höhere Dimension abbilden
        """

        self.fc2 = nn.Linear(in_features=120, out_features=84)
        """
        Zweite vollverbundene Schicht: 120 -> 84 Neuronen
        Warum: Merkmale kompakter darstellen
        """

        self.fc3 = nn.Linear(in_features=84, out_features=out_features)
        """
        Ausgabeschicht: 84 -> 3 Neuronen
        Ziel: Eine Ausgabe pro Klasse erzeugen
        """

    def forward(self, X):
        """
        Vorwärtsmethode: Definiert den Datenfluss durch die Schichten
        """
        X = F.relu(self.fc1(X))
        """
        Durch erste Schicht leiten und ReLU-Aktivierung anwenden
        Warum: Nichtlinearität hinzufügen
        """

        X = F.relu(self.fc2(X))
        """
        Durch zweite Schicht leiten und ReLU-Aktivierung anwenden
        """

        return self.fc3(X)
        """
        Durch Ausgabeschicht leiten (keine Aktivierung)
        Ziel: CrossEntropyLoss wendet automatisch Softmax an
        """

model = NeuralNet()
"""
Modellinstanz erstellen
Warum: Konkretes Modell für Training und Tests notwendig
"""

print(model)
"""
Modellstruktur ausgeben
Ziel: Modellarchitektur überprüfen
"""

# =============================================
# 4. MODELLTRAINING
# =============================================
"""
Trainingsparameter und Auswahlgründe:
1. Verlustfunktion: CrossEntropyLoss
2. Optimierung: Adam
3. Lernrate: 0.01
4. Epochen: 50
"""

criterion = nn.CrossEntropyLoss()
"""
Verlustfunktion: Für Mehrklassenklassifizierung
Warum: Arbeitet mit Klassenwahrscheinlichkeiten
"""

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
"""
Optimierungsalgorithmus: Adam
lr=0.01: Lernrate (durch Versuche bestimmt)
Ziel: Modellgewichte effizient aktualisieren
"""

epochs = 50
"""
Anzahl der Trainingsiterationen
Warum: Optimaler Wert für ausreichende Konvergenz
"""

losses = []
"""
Liste zum Speichern der Verlustwerte
Ziel: Trainingsfortschritt verfolgen
"""

for i in range(epochs):
    i += 1
    
    y_pred = model(X_train)
    """
    Modellvorhersagen auf Trainingsdaten
    Warum: Notwendig für Verlustberechnung
    """
    
    loss = criterion(y_pred, y_train)
    """
    Verlustberechnung: Unterschied zwischen Vorhersagen und echten Werten
    """
    losses.append(loss.item())
    """
    Verlust zur Liste hinzufügen: Für spätere Analyse
    """

    optimizer.zero_grad()
    """
    Gradienten zurücksetzen: Alte Gradienten aus vorheriger Iteration löschen
    Ziel: Gradientenansammlung verhindern
    """

    loss.backward()
    """
    Rückwärtsrechnung: Gradienten berechnen
    Warum: Richtung der Gewichtsaktualisierung bestimmen
    """

    optimizer.step()
    """
    Optimierungsschritt: Gewichte aktualisieren
    Ziel: Modellleistung verbessern
    """

    if i % 10 == 0:
        """
        Alle 10 Epochen den Verlust ausgeben
        Warum: Trainingsfortschritt verfolgen
        """
        print(f'Epoche {i}/{epochs}, Verlust: {loss.item()}')

# =============================================
# 5. MODELLTEST UND AUSWERTUNG
# =============================================
"""
Bewertungsschritte:
1. Modell in Evaluierungsmodus versetzen
2. Vorhersagen auf Testdaten machen
3. Genauigkeit berechnen
"""

model.eval()
"""
Modell in Evaluierungsmodus versetzen
Ziel: Dropout/BatchNorm-Schichten deaktivieren
"""

y_pred_test = model(X_test)
"""
Vorhersagen auf Testdaten machen
Warum: Leistung auf unbekannten Daten messen
"""

_, predicted = torch.max(y_pred_test, 1)
"""
Aus Vorhersagen die Klasse mit höchster Wahrscheinlichkeit wählen
Ziel: Klassenindizes erhalten
"""

correct = (predicted == y_test).sum().item()
"""
Anzahl der richtigen Vorhersagen berechnen
Warum: Für Genauigkeitsmetrik notwendig
"""

accuracy = correct / y_test.size(0)
"""
Genauigkeit berechnen
Ziel: Modellleistung messen
"""

print(f"Modellgenauigkeit: {accuracy * 100}%")
"""
Ergebnis anzeigen
Warum: Leistung dem Benutzer zeigen
"""

# =============================================
# 6. VISUALISIERUNG DER ERGEBNISSE
# =============================================
"""
Analyse des Verlustdiagramms:
- Verfolgung des Trainingsfortschritts
- Überprüfung, ob Lernen korrekt verläuft
- Erkennung von Überanpassung
- Beobachtung der Konvergenz
"""

plt.figure(figsize=(7, 5))
"""
Neue Figur erstellen
Ziel: Passende Größe für Verlustdiagramm
"""

plt.plot(range(1, epochs+1), losses, label='Verlust')
"""
Verlustwerte zeichnen
X-Achse: Epochennummern
Y-Achse: Verlustwerte
Warum: Trainingsprozess visualisieren
"""

plt.xlabel('Epochen')
"""
X-Achsen-Beschriftung
"""

plt.ylabel('Verlust')
"""
Y-Achsen-Beschriftung
"""

plt.title('Verlustfunktion über Epochen')
"""
Diagrammtitel
"""

plt.legend()
"""
Legende hinzufügen
"""

plt.show()
"""
Diagramm anzeigen
"""

"""
Mögliche Erweiterungen des Projekts:
1. Datenanreicherungstechniken
2. Hyperparameteroptimierung
3. Komplexere Modellarchitekturen
4. Umfangreiche Kreuzvalidierung
5. Bewertung mit verschiedenen Metriken
6. Modellinterpretationstechniken
"""