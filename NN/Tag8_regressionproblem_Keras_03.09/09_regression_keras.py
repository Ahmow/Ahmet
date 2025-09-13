# -*- coding: utf-8 -*-
"""
SCreated on Tue Mar 25 09:17:36 2025

@author: Ralph Herrmann

# ===============================================
# Keras: regressionsbasiertes Neuronales Netzwerk
#        (regression-based neural network)
# ===============================================

# Quelle: https://datascienceplus.com/keras-regression-based-neural-networks/
"""

#%%

# =============================================================================
# Wiederholung: Unterschied Klassifikation und Regression bei NN
# =============================================================================

# Der Unterschied zwischen Klassifikation und Regression bei neuronalen Netzen basiert auf der Art der 
# Zielvariable (Output) und der Art der Vorhersage. Beide Aufgabenarten stellen grundlegende Problem-
# stellungen in der Machine Learning-Welt dar:

# Klassifikation:
    # Zuordnung von Eingabedaten zu einer von mehreren vordefinierten Klassen
        # Binäre Klassifikation:       Eine E-Mail als Spam oder Nicht-Spam klassifizieren.
        # Mehrklassige Klassifikation: Eine Handgeschriebene Zahl (0-9) erkennen / Iris Datensatz

# Regression:
    # Das Modell soll einen kontinuierlichen Wert vorhersagen.
    # Beispiele:
        # Vorhersage des Hauspreises basierend auf Merkmalen wie m3, Lage und Anzahl der Zimmer.
        # Vorhersage des Einkommens einer Person basierend auf Ausbildung und Berufserfahrung.
        # Vorhersage von Aktienkursen
        # Wetterprognosen
        # Schätzung von Immobilienpreisen
        # Vorhersage des Energieverbrauchs

#%%

# =============================================================================
# Let's Start: Vorhersage von Kauf- bzw. Verkaufspreis 
# =============================================================================

# Wir verwenden den "Cars" Datensatz und wollen den Betrag eines potenziellen Autokaufs (d. h. wie viel eine 
# bestimmte Person für den Kauf eines Autos ausgeben wird) für einen Kunden anhand vorhandener Informationen 
# (Features) vorherzusagen:

    # Features:     Alter, Geschlecht, Meilen/Tag, Schulden, Einkommen
    # Zielvariable: Kauf- / Verkaufspreis
    
#%%

# =============================================================================
# Importieren der benötigten Bibliotheken
# =============================================================================

import matplotlib.pyplot as plt                       
import numpy as np                                    
import pandas as pd  
                                 
from sklearn.model_selection import train_test_split  # Zum Aufteilen des Datensatzes in Trainings- und Testsets
from sklearn.preprocessing import MinMaxScaler        # Zum Skalieren der Daten

# Klassen von Keras:
from tensorflow.python.keras.models import Sequential # Für den Aufbau eines sequenziellen Modells
from tensorflow.python.keras.layers import InputLayer # Für die Eingangsschichten im neuronalen Netzwerk
from tensorflow.python.keras.layers import Dense      # Für die Dense-Schichten im neuronalen Netzwerk


#%%

# =============================================================================
# Datenseatz betrachten
# =============================================================================

dataset = pd.read_csv("09_cars.csv")
print(dataset.info())
print()
print(dataset.head)
print()

# No Data Preprozessing!

#%%

# =============================================================================
# Datensatz laden, teilen und normalisieren
# =============================================================================

dataset = np.loadtxt("09_cars.csv", delimiter=",", skiprows=1)  # Lädt die CSV-Datei (ohne Kopfzeile)

x = dataset[:, 0:5]         # Eingabedaten (erste 5 Spalten)
y = dataset[:, 5]           # Zielvariable (letzte Spalte) --> Kaufpreis
y = np.reshape(y, (-1, 1))  # Umformen von 1D np Array, zu einem 2D np Array 
                            # (notwendig für TensorFlow, Keras, Scikit-Learn)

# 1. Aufteilen der Daten in Trainings- und Testsets:

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)

# Die Eingabedaten (Features) und Zielvariable (Labels) werden in Trainingsdaten und Testdaten 
# aufgeteilt. Wir verwenden die Funktion train_test_split() aus sklearn.model_selection.

# Warum ist diese Aufteilung wichtig:
# Die Aufteilung in Trainings- und Testdaten ist ein grundlegender Schritt im maschinellen Lernen:
   
    # Training:     Das Modell lernt auf den Trainingsdaten, um eine Vorhersagefunktion zu erstellen.
   
    # Testen:       Mit den Testdaten wird das Modell evaluiert, um zu prüfen, wie gut es auf Daten, 
    #               die es noch nie gesehen hat, funktioniert. Das hilft dabei, Overfitting zu verhindern, 
    #               bei dem ein Modell zu gut auf die Trainingsdaten passt und auf neuen Daten versagt.


# 2. Normalisieren (Scalierung) der Trainings- und Testdaten mit MinMaxScaler

# Da wir ein neuronales Netz implementieren, müssen die Variablen normalisiert werden, damit das neuronale 
# Netz sie richtig interpretieren kann. Daher werden unsere Variablen mit dem MinMaxScaler() transformiert:

scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()
    
# Der MinMaxScaler ist ein Skalierungsverfahren, das in vielen maschinellen Lernmodellen verwendet wird, um 
# die Eingabedaten (Features) in einem bestimmten Wertebereich zu normalisieren. Dies hilft dabei, Modelle 
# effizienter zu trainieren, da sie weniger anfällig für unterschiedliche Skalen der Eingabewerte sind. Er
# skaliert die Eingabedaten auf einen vorgegebenen Bereich, typischerweise den Bereich [0, 1]. 

# Skaler wird nur mit den Trainingsdaten berechnet und dann auf Testdaten angewendet
X_train = scaler_x.fit_transform(X_train)
X_test  = scaler_x.transform(X_test)

y_train = scaler_y.fit_transform(y_train)
y_test  = scaler_y.transform(y_test)

# Der Unterschied zwischen fit_transform() und transform() liegt in ihrer Anwendung während der Datenvorverarbeitung:

# 1. fit_transform() Führt zwei Schritte gleichzeitig aus:
    # Fit (Anpassen):           Berechnet die statistischen Parameter 
    # Transform (Umwandeln):    Wendet die berechneten Parameter an, um die Daten zu transformieren.

    # Wird nur auf den Trainingsdatensatz angewendet, damit das Modell keine Informationen über die Testdaten erhält.

# 2. transform() Führt nur die Transformation mit bereits berechneten Parametern durch (kein erneutes Lernen).
    # Wird auf Testdaten oder neue Eingabedaten angewendet, um sicherzustellen, dass die Skalierung konsistent bleibt.

#%%

# =============================================================================
# Exkurs: Datenleck falls Normalisierung vor Teilung:
# =============================================================================
    
# Wenn die Normalisierung vor der Teilung des Datensatzes durchgeführt werden würde, würde der MinMaxScaler die 
# Skalierungsparameter (Minimum und Maximum) auf dem gesamten Datensatz berechnen. Er "erhält" somit auch schon 
# Informationen aus den Testdaten.

# Beim späteren Training mit den Trainingsdaten werden diese Skalenwerte verwendet, was bedeutet, dass das Modell 
# indirekt Wissen über die Testdaten hat. Das kann zu einer überschätzten Modellleistung führen. Das Modell würde
# dann auf Testdaten treffen, die bereits in gewisser Weise „gesehen“ wurden.

#%%

# =============================================================================
# Kontrollausgabe
# =============================================================================

# Ausgabe zur Kontrolle
print("X_train (nach Skalierung):\n", X_train[:5])  
print()
print("y_train (nach Skalierung):\n", y_train[:5])
print()
    # Zeigt die ersten 5 Zeilen der normalisierten Trainingsdaten

print("X_test (nach Skalierung):\n", X_test[:5])  
print()
print("y_test (nach Skalierung):\n", y_test[:5])
    # Zeigt die ersten 5 Zeilen der normalisierten Testdaten
    

#%%

# =============================================================================
# Keras Model Configuration: Initialisieren und Kompillieren des NN
# =============================================================================

# Initialisieren des Modells als sequentielles Modell in Keras 

model = Sequential()  

# Ein sequentielles Modell bedeutet, dass die Schichten (Layers) des neuronalen Netzes in einer 
# linearen Reihenfolge angeordnet sind, d.h., die Eingabeschicht geht zur ersten versteckten Schicht, 
# dann zur zweiten, und so weiter, bis zur Ausgangsschicht.

# Erstellen des neuronale Netzes:
    # Wir verwenden die fünf Eingabevariablen (Alter, Geschlecht, Meilen, Schulden und Einkommen), zusammen 
    # mit zwei "Hidden Layern" von 12 bzw. 8 Neuronen und schließlich die lineare Aktivierungsfunktion 
    # ("linear") zur Verarbeitung der Ausgabe.

model.add(InputLayer(5))
    # Hinzufügen der ersten Schicht (Input Layer):

model.add(Dense(12, input_dim=5, kernel_initializer='normal', activation='relu'))
    # Hinzufügen der zweiten Schicht:
        # Dense-Schicht mit 12 Neuronen, Eingabedimension 5, ReLU-Aktivierung
        # Dense-Schicht bedeutet, dass jedes Neuron mit jedem Neuron der vorherigen Schicht verbunden ist.

model.add(Dense(8, activation='relu'))
    # Hinzufügen der dritten Schicht 
        # Dense-Schicht mit 8 Neuronen und ReLU-Aktivierung

model.add(Dense(1, activation='linear'))
    # Hinzufügen der Ausgangsschicht 
        # Dense-Schicht mit 1 Neuron und linearer Aktivierung

print(model.summary())
    # Zusammenfassung des Modells ausgeben (zeigt die Architektur und Parameter)

# Erster  Übergang (Input -   Hidden1): 72 Parameter (60 (5*12) Gewichtungen + 12 Biases)
# Zweiter Übergang (Hidden1 - Hidden2): 104 Parameter (96 (12*8) Gewichtungen + 8 Biases)
# Dritter Übergang (Hidden2 - Output) : 9 Parameter (8*1) Gewichtungen + 1 Bias)

model.compile(loss='mse', optimizer='adam', metrics=['mse', 'mae'])
# Kompilieren des Modells (Loss-Funktion: MSE, Optimierer: Adam, Metriken: MSE und MAE)

# Diese Zeile konfiguriert das Modell für das Training, indem sie festlegt:
    # Verlustfunktion (loss) ist Mean Squared Error (MSE).
    # Der Optimierer ist Adam (Adaptive Moment Estimation).
    # Zusätzliche Metriken die die Modellleistung überwachen (mse und mae).


#%%

# =============================================================================
# Trainieren des Modells inkl. Ausgabe des Lernprozesses
# =============================================================================

history = model.fit(X_train, y_train, epochs=150, batch_size=50, verbose=1, validation_split=0.2)   

# Datenaufteilung im Detail (test_size=0.25 & validation_split=0.2)
   
     # train_test_split (test_size=0.25) trennt den Datensatz:
            # 75% Trainingsdaten
            # 25% Testdaten (unberührt bis zur finalen Bewertung)
 
        # validation_split=0.2 nimmt 20% der Trainingsdaten für die Validierung:
            # 60% Training (für Training verwendet)
            # 15% Validierung (für Optimierung verwendet)
            # 25% Test (für finale Bewertung verwendet, bleibt unberührt während des Trainings)

            # Hauptzweck vom validation_split:                
                # Testdaten werden erst am Ende benutzt (echte unabhängige Bewertung).
                # Validierungsdaten helfen während des Trainings, um das Modell zu optimieren.
        
# Ausgabe der Verlaufsschlüssel des Trainingsprozesses

# Erwartung:
    # Das Modell wird über 150 "Forward" und "Backward" Durchläufe trainiert.
    # Die Erwartung ist, dass mit jeder Epoche der "Loss" kleiner wird. 

print(history.history.keys())  
    # Zeigt die verfügbaren Metriken während des Trainings an.
        # loss: Verlust (MSE) auf den Trainingsdaten.
        # mse: Mittlerer quadratischer Fehler auf den Trainingsdaten.
        # mae: Mittlerer absoluter Fehler auf den Trainingsdaten.
        # val_loss, val_mse, val_mae: Die gleichen Metriken, aber auf den Validierungsdaten.
        

# Visualisierung des Trainingsverlaufs

# Plot für Verlustfunktion (Loss) über die Epochen
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'validation'], loc='upper left')
plt.show()


# Ergebnis:
    
# Sowohl der Trainings- als auch der Validierungsverlust nehmen exponentiell ab, wenn die Anzahl
# der Epochen erhöht wird, was darauf hindeutet, dass das Modell mit zunehmender Epochenzahl 
# (oder Anzahl der Vorwärts- und Rückwärtsdurchläufe) ein hohes Maß an Genauigkeit erreicht.

#%%

# =============================================================================
# Vorhersage für neue Daten
# =============================================================================

Xnew = np.array([[40, 0, 26, 9000, 8000]])  # Neue Eingabedaten (Beispiel)
    # Ein neuer Datenpunkt wird als NumPy-Array erstellt. 
    # Die Werte entsprechen den 5 Eingabevariablen, die das neuronale Netz erwartet.

Xnew = scaler_x.transform(Xnew)
    # Die neue Daten müssen skaliert werden, damit sie mit den Trainingsdaten vergleichbar sind.

ynew = model.predict(Xnew)
    # Vorhersage für die Zielvariable des Modells
    # Die Ausgabe ist allerdings noch skaliert.

ynew = scaler_y.inverse_transform(ynew)  
    # Inverse Transformation der Vorhersage (Skalierung zurückrechnen)
    
Xnew = scaler_x.inverse_transform(Xnew)
    # Inverse Transformation der Eingabedaten (falls notwendig)

print("X=%s, Predicted=%s" % (Xnew[0], ynew[0]))  
    # Gibt die Eingabedaten und die Vorhersage aus



#%% 

# =============================================================================
# Reg. NN mit Keras - Initialisierung und Training (ohne Kommentare)
# =============================================================================

# Mit Keras können NN innerhalb weniger Zeilen initialisiert und trainiert werden können:

model = Sequential()  
model.add(InputLayer(5))
model.add(Dense(12, input_dim=5, kernel_initializer='normal', activation='relu'))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='linear'))
model.compile(loss='mse', optimizer='adam', metrics=['mse', 'mae'])
history = model.fit(X_train, y_train, epochs=150, batch_size=50, verbose=1, validation_split=0.2)
print(history.history.keys())


#%% 

# =============================================================================
# Zusammnefassung / Was wurde gelernt?
# =============================================================================

# Regressionsbasierte Neuronale Netze mit Keras zu konstruieren.
# Einen Datensatz in Trainings-, Validierungs- und Testdaten aufzuteilen.
# Daten mit MinMaxScaler angemessen zu skalieren.
# Trainings- und Test "Losses" zu berechnen und darzustellen.
# Vorhersagen mit dem neuronalen Netzwerkmodell zu treffen.





