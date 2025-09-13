#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 23 13:49:12 2025

IMDB movie review sentiment classification dataset
mit RNN
@author: hendrik
"""

# =============================================================================
# Vorbereitung (gemeinsam für alle Modelle)
# =============================================================================

import tensorflow as tf
from tensorflow.keras.datasets import imdb #siehe: https://keras.io/api/datasets/imdb/
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt

# 1. Datensatz laden
# Wir verwenden den IMDB-Filmkritik-Datensatz. Die Texte sind bereits als Ganzzahlen kodiert.
# num_words=10000 bedeutet: Nur die 10.000 häufigsten Wörter werden berücksichtigt.
max_features = 10000
maxlen = 200  # Maximale Länge der Texte (alles darüber wird abgeschnitten)

(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=max_features)

# 2. Texte auf gleiche Länge bringen
# Da RNNs mit Sequenzen gleicher Länge arbeiten müssen, kürzen wir längere Texte und füllen kürzere mit Nullen.
x_train = pad_sequences(x_train, maxlen=maxlen)
x_test = pad_sequences(x_test, maxlen=maxlen)


# Neuronale Netze (vor allem RNNs, LSTMs und GRUs) erwarten, dass alle Eingaben gleich lang sind. 
# Da Texte (wie Filmkritiken in IMDB) unterschiedlich viele Wörter enthalten, 
# müssen kürzere Texte aufgefüllt (gepadded) oder längere gekürzt werden.


#%%
# =============================================================================
# SimpleRNN
# =============================================================================
# 3. Modell definieren
model = Sequential() #infachste Modellform in Keras:

# Embedding-Schicht:
# Wandelt jedes Wort (ganzzahlige ID) in einen dichten Vektor (Word Embedding) mit 32 Dimensionen.
#Embedding-Schicht ist speziell für Sequenzdaten wie Texte gedacht.
model.add(Embedding(input_dim=max_features, output_dim=32, input_length=maxlen))


# Was macht Embedding?
# Die Embedding-Schicht wandelt Ganzzahlen (Wort-IDs) in dichte Vektoren um, die trainierbar sind.
# Statt One-Hot-Encoding (sehr groß und spärlich) bekommst du kompakte, kontinuierliche Repräsentationen von Wörtern.
# Diese Vektoren werden während des Trainings gelernt, d. h. sie enthalten semantische Informationen (ähnliche Wörter bekommen ähnliche Vektoren).


# RNN-Schicht:
# Einfache RNN-Zelle mit 32 Neuronen, die die Sequenz Wort für Wort verarbeitet und sich „merkt“, was vorher kam.
# Aktivierungsfunktion tanh ist Standard bei RNNs.
model.add(SimpleRNN(units=32, activation='tanh'))

# Dense-Schicht:
# Eine Ausgabeschicht mit einem Neuron und einer Sigmoid-Aktivierung, um die Wahrscheinlichkeit (0–1) für positiv/negativ zu bestimmen.
model.add(Dense(1, activation='sigmoid'))

# 4. Kompilierung des Modells:
# - Verlustfunktion: binary_crossentropy (für binäre Klassifikation)
# - Optimierer: Adam (effizienter Lernalgorithmus)
# - Metrik: accuracy (wie viele Vorhersagen korrekt waren)
model.compile(loss='binary_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

# 5. Training des Modells:
# - 5 Epochen (Durchgänge durch den Trainingsdatensatz)
# - 64 Beispiele pro Mini-Batch
# - 20 % der Trainingsdaten werden für die Validierung während des Trainings verwendet
history = model.fit(x_train, y_train,
                    epochs=5,
                    batch_size=64,
                    validation_split=0.2)

# 6. Bewertung des Modells auf Testdaten (neue, ungesehene Daten)
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Testgenauigkeit: {test_acc:.3f}")
print(f"Verlsutwert: {test_loss:.3f}")

# 7. Visualisierung der Lernkurve (Trainings- vs. Validierungsgenauigkeit)
plt.plot(history.history['accuracy'], label='Training')
plt.plot(history.history['val_accuracy'], label='Validierung')
plt.title("Modellgenauigkeit pro Epoche")
plt.xlabel("Epoche")
plt.ylabel("Genauigkeit")
plt.legend()
plt.grid(True)
plt.show()

#%%
# =============================================================================
# LSTM (Long Short-Term Memory)
# =============================================================================
#Alternative Verwendung von LSTM
#Long-Short-Term-Memory-Netzwerke (LSTM) sind eine Erweiterung von RNNs, die den Speicher erweitern. 
#LSTMs dienen als Bausteine ​​für die Schichten eines RNNs. LSTMs weisen Daten „Gewichte“ zu, 
#die RNNs helfen, neue Informationen zuzulassen, Informationen zu vergessen oder ihnen eine ausreichende Bedeutung zuzuschreiben, um die Ausgabe zu beeinflussen.

from tensorflow.keras.layers import LSTM #für Sprachverarbeitung

model = Sequential([
    Embedding(max_features, 32, input_length=maxlen),
    LSTM(32),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=3, batch_size=64, validation_split=0.2)



#%%
# =============================================================================
# GRU - Gated Recurrent Unit 
# =============================================================================

from tensorflow.keras.layers import GRU

model = Sequential([
    Embedding(max_features, 32, input_length=maxlen),
    GRU(32),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=3, batch_size=64, validation_split=0.2)


#%%
# =============================================================================
# Bidirectional RNNs
# =============================================================================
#durch Nutzung von "Bidirectional", werden Informationen in beide Richtungen verarbeitet
from tensorflow.keras.layers import Bidirectional
model.add(Bidirectional(SimpleRNN(32)))



# =============================================================================
# Bidirectional LSTM
# =============================================================================
from tensorflow.keras.layers import Bidirectional, LSTM

model = Sequential([
    Embedding(max_features, 32, input_length=maxlen),
    Bidirectional(LSTM(32)),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=3, batch_size=64, validation_split=0.2)


#%%

#Gegenüberstellung der Methoden
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, GRU, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Parameter
max_features = 10000  # Anzahl der Wörter im Vokabular
maxlen = 200          # Maximale Sequenzlänge
batch_size = 128
epochs = 3

# IMDB-Daten laden
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=max_features)
x_train = pad_sequences(x_train, maxlen=maxlen)
x_test = pad_sequences(x_test, maxlen=maxlen)

# Modellbau-Funktion
def build_model(rnn_layer):
    model = Sequential()
    model.add(Embedding(input_dim=max_features, output_dim=32, input_length=maxlen))
    model.add(rnn_layer(32))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Modelle definieren
models = {
    'SimpleRNN': build_model(SimpleRNN),
    'LSTM': build_model(LSTM),
    'GRU': build_model(GRU)
}

# Training und Evaluation
results = {}

for name, model in models.items():
    print(f"\n🔄 Training {name}...")
    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        verbose=2
    )
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    results[name] = {
        'val_accuracy': history.history['val_accuracy'],
        'test_accuracy': test_acc
    }

# Plotten
plt.figure(figsize=(10, 6))
for name, result in results.items():
    plt.plot(result['val_accuracy'], label=f"{name} (Test Acc: {result['test_accuracy']:.2f})")

plt.title("📊 Validierungsgenauigkeit pro Epoche")
plt.xlabel("Epoche")
plt.ylabel("Genauigkeit")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

