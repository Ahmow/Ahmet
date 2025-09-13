#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 31 14:13:28 2023

@author: d
"""

'''
===================================
= Recurrent Neural Network (RNN), = 
= Long-Short-Term-Memory (LSTM),  =
= Gated Recurrent Unit (GRU)      =
= mit Keras                       =
===================================
'''

# RNN, LSTM, GRU
# https://towardsdatascience.com/a-brief-introduction-to-recurrent-neural-networks-638f64a61ff4

# LSTM Bild
# https://medium.com/analytics-vidhya/lstms-explained-a-complete-technically-accurate-conceptual-guide-with-keras-2a650327e8f2

# LSTM Code
# https://machinelearningmastery.com/time-series-prediction-lstm-recurrent-neural-networks-python-keras/

# Problem: Typische neuronale Netze sehen Beobachtungen als zeitlich unabhängig.
#          Bei Zeitreihen sind sie aber abhängig von der Zeit.
#          NN können sich nicht merken, was in der Vergangheit war und welchen
#          Einfluss diese hat.

# Lösung: Recurrent Neural Networks (RNN)
#         Zeitliche Abhängigkeiten zwischen Datenpunkten werden berücksichtigt.

# Ansatz: Feedback-Loops
#         Erlauben Datenaustausch innerhalb einer Layer und nicht nur zwischen
#         zwei Layern

#%% import 

import keras_tuner as kt # conda install -c conda-forge keras-tuner
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, GRU, LSTM, SimpleRNN
from tensorflow.keras.optimizers import Adam
from tensorflow.random import set_seed

#%% Settings

# Set plot quality of matplotlib permanently to 300 dpi
plt.rcParams['figure.dpi'] = 300

# Random Seed für Reproduzierbarkeit
set_seed(7)

#%% Recurrent Neural Network (RNN) Intuition

img = mpimg.imread("RNN.png")
plt.figure(figsize=(15,10))
plt.axis("off")
plt.title("RNN - unfolded feedback loop (not nodes)", fontsize = 28)
plt.imshow(img)
plt.show()

# Inputs eines Feedback Loops = Output des letzten Loops & X-Wert des
# aktuellen Zeitpunkts

# Aktivierung = (x-Input * x-Gewicht) + (h-Input * h-Gewicht) + b
# Gewichte sind Matrizen, alles andere sind Vektoren

# Output eines feedback loops = hidden state (h),
# "Zusammenfassung" aller vergangenen Werte
# Nach Berechnung des hidden state -> Loop-Input an nächstem Zeitpunkt
#                                     & Ausbruch aus Loop in die nächste Layer                                         

# Gewichtsupdate durch "backpropagation in time" algorithm (BPTT)

# Vorteil:
    # Dank Kurzzeitgedächtnis: Handling aufeineinanderfolgender Daten und
    # Mustererkennung in den vergangenen Daten
    # Handling von Inputs unterschiedlicher Länge

# Nachteil:
    # "vanishing gradient": Gradienten der Backpropagation werden, je länger
    #                       ein Effekt zurückliegt, immer kleiner
    #                       -> Gewichtsupdate langsam
    #                       -> RNN vergisst anfängliche Werte bei langen Sequenzen

#%% Datensatz einlesen und anzeigen

dataset_in = pd.read_csv('airline-passengers.csv', engine='python')
print(dataset_in.head())
print()
print(dataset_in.tail())
# Zeitabstände immer gleich -> obsolet -> drop
dataset_filtered = pd.DataFrame(dataset_in["Passengers"])

# Plot
plt.plot(dataset_filtered)
plt.xlabel("Month")
plt.ylabel("Passengers")
plt.show()

#%% Datensatz vorbereiten

# Umwandeln in NumpyArray & float32
dataset_arr = dataset_filtered.values
dataset = dataset_arr.astype("float32")

# Normalisieren
scaler = MinMaxScaler(feature_range=(0, 1)) # Alle Zahlen zwischen 0 und 1
dataset_scaled = scaler.fit_transform(dataset) # Normalisierung anwenden

# Train-Test-Split bei Zeitreihen nicht randomisiert
train_size = int(len(dataset_scaled) * 0.67)
test_size = len(dataset_scaled) - train_size
train, test = dataset_scaled[0:train_size,:], dataset_scaled[train_size:len(dataset_scaled),:]
print(len(train), len(test)) # 67% Training, 33% Test

#%% Datensatz umschreiben

# Da es eine Zeitserie ist, wissen wir, dass ein Monat auf den anderen folgt.
# Deshalb braucht es einen Datensatz, in dem y der X-Wert des Folgetages ist.
# look_back: Anzahl an time steps, die als Input genutzt werden sollen
def create_dataset(dataset, look_back=1):
	X, y = [], []
	for i in range(len(dataset)-look_back):
		a = dataset[i:(i+look_back), 0]
		X.append(a)
		y.append(dataset[i + look_back, 0])
	return np.array(X), np.array(y)

# mit look_back = 1:
# X = X(t) und Y = X(t + 1)
#
# X		Y
# 112	118
# 118	132
# 132	129
# 129	121
# 121	135

# Umschreiben
look_back = 1
X_train, y_train = create_dataset(train, look_back)
X_test, y_test = create_dataset(test, look_back)

print(X_train.shape)
print(y_train.shape)

#%% Input umschreiben

# Input ist noch in Form [Samples, Features]
# RNN erwartet bestimmte Form: [Samples, Time Steps, Features]
# Samples = Anzahl Zeitpunkte, Features = Anzahl beschreibende Variablen

X_train = np.reshape(X_train, (X_train.shape[0], look_back, X_train.shape[1]))
X_test = np.reshape(X_test, (X_test.shape[0], look_back, X_test.shape[1]))

print(X_train.shape)
print(X_test.shape)

#%% RNN in Keras

# Parameter definieren
n_timesteps, n_features, n_outputs = look_back, X_train.shape[1], 1

# Modell definieren
rnn_model = Sequential()
rnn_model.add(SimpleRNN(130, dropout=0.1, return_sequences=True, input_shape=(n_timesteps, n_features)))
rnn_model.add(SimpleRNN(70, dropout=0.1, activation="relu", return_sequences=True)) # 70 "units": Knoten 
rnn_model.add(SimpleRNN(130, dropout=0.3, activation="tanh", return_sequences=True)) # return_sequences: the RNN layer will output the hidden state (or cell state) for each time step of the input sequence, not just the final time step.
rnn_model.add(SimpleRNN(60, dropout=0.1, activation="relu", return_sequences=True))
rnn_model.add(SimpleRNN(20, dropout=0.3, activation="sigmoid"))
rnn_model.add(Dense(n_outputs))

# Kompilieren
rnn_model.compile(loss='mean_squared_error', optimizer=Adam(learning_rate=0.001))

# Summary
print(rnn_model.summary())

#%% Trainieren & Validieren

stop_early = EarlyStopping(monitor='val_loss', patience=40) # Stoppt das Training, wenn monitor-Parameter innerhalb von patience steps nicht besser wird
rnn_model.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.2, callbacks=[stop_early])

# Testen
y_pred = rnn_model.predict(X_test, verbose=1)

#%% Predict and Plot

# make predictions
y_train_pred = rnn_model.predict(X_train, verbose=0)
y_test_pred = rnn_model.predict(X_test, verbose=0)
# invers transform predictions
y_train_pred_it = scaler.inverse_transform(y_train_pred)
y_train_it = scaler.inverse_transform([y_train])
y_test_pred_it = scaler.inverse_transform(y_test_pred)
y_test_it = scaler.inverse_transform([y_test])
# calculate root mean squared error
train_score = np.sqrt(mean_squared_error(y_train_it[0], y_train_pred_it[:,0]))
print('Train Score: %.2f RMSE' % (train_score))
test_score = np.sqrt(mean_squared_error(y_test_it[0], y_test_pred_it[:,0]))
print('Test Score: %.2f RMSE' % (test_score))

# shift train predictions for plotting
train_predict_plot = np.empty_like(dataset_scaled)
train_predict_plot[:, :] = np.nan
train_predict_plot[:len(y_train_pred_it), :] = y_train_pred_it
# shift test predictions for plotting
test_predict_plot = np.empty_like(dataset_scaled)
test_predict_plot[:, :] = np.nan
test_predict_plot[len(y_train_pred_it)+(look_back):(len(dataset_scaled)-(look_back)), :] = y_test_pred_it
# plot baseline and predictions
plt.plot(scaler.inverse_transform(dataset_scaled))
plt.plot(train_predict_plot)
plt.plot(test_predict_plot)
plt.xlabel("Month")
plt.ylabel("Passengers")
plt.title("RNN Performance")
plt.show()

#%% Recurrent - Hyperparameter Tuning

# Beste Anzahl "Knoten", dropout-Rate, Aktivierungsfunktion finden

# Hypermodell bauen : Gleiches Prinzip wie oben aber mit Suchbereichen für Units/Knoten, Dropout, Aktivierung
def build_RNN_model(hp):
    
    # define parameters
    n_timesteps, n_features, n_outputs = look_back, X_train.shape[1], X_train.shape[2]

    # define model
    model = Sequential()
    # Suchbereiche mit hp.Int(), hp.Float(), hp.Choice(), mit unique String als Name
    model.add(SimpleRNN(hp.Int('input_unit', min_value=50,max_value=150,step=20), \
                        return_sequences = True, \
                        dropout = hp.Float('in_dropout',min_value=0,max_value=.5,step=0.1), \
                        input_shape = (n_timesteps, n_features)))
    model.add(SimpleRNN(hp.Int('layer 1',min_value=50,max_value=150,step=20), \
                        activation = hp.Choice("l1_activation", values = ["tanh", "relu", "sigmoid"]), \
                        dropout = hp.Float('l1_dropout',min_value=0,max_value=.5,step=0.1), \
                        return_sequences = True))
    model.add(SimpleRNN(hp.Int('layer 2',min_value=50,max_value=150,step=20), \
                        activation = hp.Choice("l2_activation", values=["tanh", "relu", "sigmoid"]), \
                        dropout = hp.Float('l2_dropout',min_value=0,max_value=.5,step=0.1), \
                        return_sequences = True))
    model.add(SimpleRNN(hp.Int('layer 3',min_value=20,max_value=150,step=20), \
                        activation = hp.Choice("l3_activation", values=["tanh", "relu", "sigmoid"]), \
                        dropout = hp.Float('l3_dropout',min_value=0,max_value=.5,step=0.1), \
                        return_sequences = True))
    model.add(SimpleRNN(hp.Int('layer 4',min_value=20,max_value=150,step=20), \
                        activation = hp.Choice("l4_activation", values=["tanh", "relu", "sigmoid"]), \
                        dropout = hp.Float('l4_dropout',min_value=0,max_value=.5,step=0.1)))

    # output layer
    model.add(Dense(n_outputs))

    model.compile(loss='mean_squared_error', optimizer=Adam(learning_rate=1e-3))

    return model

# Tuner vorbereiten
tuner = kt.Hyperband(build_RNN_model,
                     objective="val_loss", # objective: zu optimierende Größe
                     max_epochs=100, # Integer, the maximum number of epochs to train one model.
                     factor=3, # Integer, the reduction factor for the number of epochs
                     hyperband_iterations=5, # Wie oft soll über den Algorithmus iteriert werden
                     directory='kt_dir', # Ordner in dem die Ergebnisse gespeichert werden sollen
                     project_name='rnn',
                     overwrite=True)

# tuner.search() : Tunen
stop_early = EarlyStopping(monitor='val_loss', patience=10)
tuner.search(X_train, y_train, validation_split=0.2, callbacks=[stop_early])

#get_best_hyperparameters : Ergebnisse ausgeben
best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
print(f"input: {best_hps.get('input_unit')}")
print(f"input dropout: {best_hps.get('in_dropout')}")
print(f"layer 1: {best_hps.get('layer 1')}")
print(f"l1_activation: {best_hps.get('l1_activation')}")
print(f"l1_dropout: {best_hps.get('l1_dropout')}")
print(f"layer 2: {best_hps.get('layer 2')}")
print(f"l2_activation: {best_hps.get('l2_activation')}")
print(f"l2_dropout: {best_hps.get('l2_dropout')}")
print(f"layer 3: {best_hps.get('layer 3')}")
print(f"l3_activation: {best_hps.get('l3_activation')}")
print(f"l3_dropout: {best_hps.get('l3_dropout')}")
print(f"layer 4: {best_hps.get('layer 4')}")
print(f"l4_activation: {best_hps.get('l4_activation')}")
print(f"l4_dropout: {best_hps.get('l4_dropout')}")

"""
Results:
=======
Best val_loss So Far: 0.003941495902836323
Total elapsed time: 02h 27m 50s
INFO:tensorflow:Oracle triggered exit
input: 130
input dropout: 0.1
layer 1: 70
l1_activation: relu
l1_dropout: 0.1
layer 2: 130
l2_activation: tanh
l2_dropout: 0.30000000000000004
layer 3: 60
l3_activation: relu
l3_dropout: 0.1
layer 4: 20
l4_activation: sigmoid
l4_dropout: 0.30000000000000004
"""

#%% Long-Short-Term-Memory (LSTM) Intuition

img = mpimg.imread("LSTM.webp")
plt.figure(figsize =(15,10))
plt.axis("off")
plt.title("LSTM", fontsize = 28)
plt.imshow(img)
plt.show()

# Problem bei RNN: vanishing gradients und damit Informationsverlust von frühen Zeitpunkten

# Lösung: LSTM sorgt für ein Langzeitgedächtnis

# Ein "cell state" wird vom Input zum Output durchgegeben -> Langzeitgedächtnis
# Drei gates filtern und kontrollieren die Informationen im Langzeitgedächtnis

# Forget Gate:
    # entscheidet, wie viel vom Langzeigedächtnis behalten werden soll
    # Input: hidden state, derzeitiges X, jeweils mit Gewicht + Bias
    # Output ist 0-1. 0: nichts behalten, 1: alles behalten

# Input Gate:
    # entscheidet, was/wie viel vom aktuellen Zeitpunkt zum Gedächtnis
    # hinzugefügt werden soll
    # Input: hidden state, derzeitiges X, jeweils mit Gewicht + Bias
    # Hier: tanh: "normale" Aktivierung des aktuellen Zeitpunkts
    # Sigmoid entscheidet, welcher Anteil davon addiert werden soll

# Cell state/Langzeitgedächtnis wird von Forget und Input Gate aufrechterhalten/aktualisiert

# Output Gate:
    # entscheidet, was/wie viel vom Langzeitgedächtnis als neuer Input dienen soll
    # -> verantwortlich für Langzeitgedächtnis
    # Input: hidden state, derzeitiges X, jeweils mit Gewicht + Bias
    # Output: zusammen mit cell state -> neuer hidden state

# Vorteil:
    # Wie bei RNN
    # + Muster über lange Zeiträume durch Langzeitgedächtnis
    #   -> meist genutztes RNN
    # komplexere Zusammenhänge als bei GRU

# Nachteil:
    # Komplexer Aufbau -> rechnerisch größerer Aufwand & längere Trainingsdauer
    # gleiches Problem mit Backpropagation wie RNN (tote ReLU)

#%% LSTM in Keras

# Parameter bestimmen
n_timesteps, n_features, n_outputs = look_back, X_train.shape[1], 1

# Modell bauen
lstm_model = Sequential()
lstm_model.add(LSTM(150, return_sequences=True, dropout=0.0, recurrent_dropout=0.1, input_shape=(n_timesteps, n_features)))
lstm_model.add(LSTM(90, activation="tanh", dropout=0.2, recurrent_dropout=0.0, return_sequences=True))
lstm_model.add(LSTM(150, activation="sigmoid", dropout=0.4, recurrent_dropout=0.0))

# Output Layer
lstm_model.add(Dense(n_outputs))

# Zusammenstellen
lstm_model.compile(loss='mean_squared_error', optimizer=Adam(learning_rate=0.001))

# Trainieren & Validieren
lstm_model.fit(X_train, y_train, epochs=150, batch_size=32, validation_split=0.2)

#%% Predict and Plot

# make predictions
y_train_pred = lstm_model.predict(X_train, verbose=0)
y_test_pred = lstm_model.predict(X_test, verbose=0)
# invers transform predictions
y_train_pred_it = scaler.inverse_transform(y_train_pred)
y_train_it = scaler.inverse_transform([y_train])
y_test_pred_it = scaler.inverse_transform(y_test_pred)
y_test_it = scaler.inverse_transform([y_test])
# calculate root mean squared error
train_score = np.sqrt(mean_squared_error(y_train_it[0], y_train_pred_it[:,0]))
print('Train Score: %.2f RMSE' % (train_score))
test_score = np.sqrt(mean_squared_error(y_test_it[0], y_test_pred_it[:,0]))
print('Test Score: %.2f RMSE' % (test_score))

# shift train predictions for plotting
train_predict_plot = np.empty_like(dataset_scaled)
train_predict_plot[:, :] = np.nan
train_predict_plot[:len(y_train_pred_it), :] = y_train_pred_it
# shift test predictions for plotting
test_predict_plot = np.empty_like(dataset_scaled)
test_predict_plot[:, :] = np.nan
test_predict_plot[len(y_train_pred_it)+(look_back):(len(dataset_scaled)-(look_back)), :] = y_test_pred_it
# plot baseline and predictions
plt.plot(scaler.inverse_transform(dataset_scaled))
plt.plot(train_predict_plot)
plt.plot(test_predict_plot)
plt.xlabel("Month")
plt.ylabel("Passengers")
plt.title("LSTM Performance")
plt.show()

#%% LSTM - Hyperparameter Tuning

# Beste Anzahl "Knoten", dropout-Rate, recurrent dropout-Rate, Aktivierungsfunktion finden

# Hypermodell bauen : Gleiches Prinzip wie oben aber mit Suchbereichen für Units/Knoten, (Rec.) Dropout, Aktivierung
def build_LSTM_model(hp):
    
    # define parameters
    n_timesteps, n_features, n_outputs = look_back, X_train.shape[1], X_train.shape[2]

    # define model
    lstm_model = Sequential()
    lstm_model.add(LSTM(hp.Int('input_unit', min_value=50,max_value=150,step=20), \
                        dropout = hp.Float('in_dropout',min_value=0,max_value=.5,step=0.1), \
                        recurrent_dropout = hp.Float('in_rec_dropout',min_value=0,max_value=.5,step=0.1), \
                        input_shape = (n_timesteps, n_features), \
                        return_sequences = True))
    lstm_model.add(LSTM(hp.Int('layer 1',min_value=50,max_value=150,step=20), \
                        activation = hp.Choice("l1_activation", values = ["tanh", "relu", "sigmoid"]), \
                        dropout = hp.Float('l1_dropout',min_value=0,max_value=.5,step=0.1), \
                        recurrent_dropout = hp.Float('l1_rec_dropout',min_value=0,max_value=.5,step=0.1), \
                        return_sequences = True))
    lstm_model.add(LSTM(hp.Int('layer 2',min_value=50,max_value=150,step=20), \
                        activation = hp.Choice("l2_activation", values = ["tanh", "relu", "sigmoid"]), \
                        dropout = hp.Float('l2_dropout',min_value=0,max_value=.5,step=0.1), \
                        recurrent_dropout = hp.Float('l2_rec_dropout',min_value=0,max_value=.5,step=0.1)))
    
    # output layer
    lstm_model.add(Dense(n_outputs))

    lstm_model.compile(loss='mean_squared_error', optimizer=Adam(learning_rate=1e-3))

    return lstm_model

# Tuner vorbereiten
tuner = kt.Hyperband(build_LSTM_model,
                     objective="val_loss", # objective: zu optimierende Größe
                     max_epochs=200, # Epochen etwas höher anlegen als man erwartet
                     factor=3,
                     hyperband_iterations=5, # Wie oft soll über den Algorithmus iteriert werden
                     directory='kt_dir', # Ordner in dem die Ergebnisse gespeichert werden sollen
                     project_name='lstm',
                     overwrite=True)

# tuner.search(): Tunen
stop_early = EarlyStopping(monitor='val_loss', patience=20)
tuner.search(X_train, y_train, validation_split=0.2, callbacks=[stop_early])

# get_best_hyperparameters: Ergebnisse ausgeben
best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
print(f"input: {best_hps.get('input_unit')}")
print(f"input dropout: {best_hps.get('in_dropout')}")
print(f"input recurrent dropout: {best_hps.get('in_rec_dropout')}")
print(f"layer 1: {best_hps.get('layer 1')}")
print(f"l1_activation: {best_hps.get('l1_activation')}")
print(f"l1_dropout: {best_hps.get('l1_dropout')}")
print(f"l1_rec_dropout: {best_hps.get('l1_rec_dropout')}")
print(f"layer 2: {best_hps.get('layer 2')}")
print(f"l2_activation: {best_hps.get('l2_activation')}")
print(f"l2_dropout: {best_hps.get('l2_dropout')}")
print(f"l2_rec_dropout: {best_hps.get('l2_rec_dropout')}")

"""
Results:
=======
Best val_loss So Far: 0.004319298081099987
Total elapsed time: 03h 25m 29s
INFO:tensorflow:Oracle triggered exit
input: 150
input dropout: 0.0
input recurrent dropout: 0.1
layer 1: 90
l1_activation: tanh
l1_dropout: 0.2
l1_rec_dropout: 0.0
layer 2: 150
l2_activation: sigmoid
l2_dropout: 0.4
l2_rec_dropout: 0.4
"""

#%% Gated Recurrent Unit (GRU) Intuition

img = mpimg.imread("GRU2.png")
plt.figure(figsize =(15,10))
plt.axis("off")
plt.title("GRU", fontsize = 28)
plt.imshow(img)
plt.show()

# löst wie LSTM das Problem des vanishing gradient
# nutzt aber weniger gates und hat keinen "cell state" / internal memory
# Daher von hidden state als Gedächtnis abhängig 
# Aber auch simplere Struktur -> günstiger

# Reset Gate:
    # entscheidet, wie viel vom Kurzzeitgedächtnis übrig bleiben soll
    # Input: hidden state, derzeitiges X, jeweils mit Gewicht + Bias

# Update Gate:
    # verantwortlich für das Langzeitgedächtnis. Vergleichbar mit dem forget gate bei LSTM.
    # Input: hidden state, derzeitiges X, jeweils mit Gewicht + Bias

# Hidden State:
    # In zwei Schritten berechnet:
    # Schritt 1: Zwischen-hidden state wird aus hidden state und derzeitigem X berechnet.
    #            Hier: tanh-Funktion mit Einfluss von Reset-Gate
    # Schritt 2: Zwischen-hidden state und hidden state werden addiert
    # Rolle von Update Gate: Wenn 0 -> hidden state wird ignoriert, Zwischen-hidden state wird neuer hidden state
    #                        Wenn 1 -> Zwischen-hidden state wird ignoriert, hidden state wird neuer hidden state

# Vorteile:
    # simplere Struktur, rechnerisch effizienter und schneller
    # effizienter bei kleineren Sequenzen

# Nachteile:
    # kann nicht so weit in die Vergangenheit schauen wie LSTM
    # gleiches Problem mit Backpropagation (tote RelUs, explodierende Gradienten)

#%% GRU in Keras

# define parameters
n_timesteps, n_features, n_outputs = look_back, X_train.shape[1], 1

# define model
gru_model = Sequential()
gru_model.add(GRU(50, return_sequences=True, dropout=0.0, recurrent_dropout=0.3, input_shape=(n_timesteps, n_features))) # 90 dropout=0.2
gru_model.add(GRU(110, activation="relu", dropout=0.2, recurrent_dropout=0.2, return_sequences=True)) # 150, activation="tanh", dropout=0.2
gru_model.add(GRU(150, activation="relu", dropout=0.0, recurrent_dropout=0.4)) # 60, activation="relu", dropout=0.5
gru_model.add(Dense(n_outputs))

gru_model.compile(loss='mean_squared_error', optimizer=Adam(learning_rate=0.001))

stop_early = EarlyStopping(monitor='val_loss', patience=20)
gru_model.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.2, callbacks=[stop_early])

#%% Predict and Plot

# make predictions
y_train_pred = gru_model.predict(X_train, verbose=0)
y_test_pred = gru_model.predict(X_test, verbose=0)
# invers transform predictions
y_train_pred_it = scaler.inverse_transform(y_train_pred)
y_train_it = scaler.inverse_transform([y_train])
y_test_pred_it = scaler.inverse_transform(y_test_pred)
y_test_it = scaler.inverse_transform([y_test])
# calculate root mean squared error
train_score = np.sqrt(mean_squared_error(y_train_it[0], y_train_pred_it[:,0]))
print('Train Score: %.2f RMSE' % (train_score))
test_score = np.sqrt(mean_squared_error(y_test_it[0], y_test_pred_it[:,0]))
print('Test Score: %.2f RMSE' % (test_score))

# shift train predictions for plotting
train_predict_plot = np.empty_like(dataset_scaled)
train_predict_plot[:, :] = np.nan
train_predict_plot[:len(y_train_pred_it), :] = y_train_pred_it
# shift test predictions for plotting
test_predict_plot = np.empty_like(dataset_scaled)
test_predict_plot[:, :] = np.nan
test_predict_plot[len(y_train_pred_it)+(look_back):(len(dataset_scaled)-(look_back)), :] = y_test_pred_it
# plot baseline and predictions
plt.plot(scaler.inverse_transform(dataset_scaled))
plt.plot(train_predict_plot)
plt.plot(test_predict_plot)
plt.xlabel("Month")
plt.ylabel("Passengers")
plt.title("GRU Performance")
plt.show()

#%% GRU - Hyperparameter Tuning

# Beste Anzahl "Knoten", dropout-Rate, Aktivierungsfunktion finden

# Hypermodell bauen : Gleiches Prinzip wie oben aber mit Suchbereichen für Units/Knoten, Dropout, Aktivierung
def build_GRU_model(hp):
    
    # define parameters
    n_timesteps, n_features, n_outputs = look_back, X_train.shape[1], X_train.shape[2]

    # define model
    gru_model = Sequential()
    gru_model.add(GRU(hp.Int('input_unit', min_value=50,max_value=150,step=20), \
                        dropout = hp.Float('in_dropout',min_value=0,max_value=.5,step=0.1), \
                        recurrent_dropout = hp.Float('in_rec_dropout',min_value=0,max_value=.5,step=0.1), \
                        input_shape = (n_timesteps, n_features), \
                        return_sequences = True))
    gru_model.add(GRU(hp.Int('layer 1',min_value=50,max_value=150,step=20), \
                        activation = hp.Choice("l1_activation", values = ["tanh", "relu", "sigmoid"]), \
                        dropout = hp.Float('l1_dropout',min_value=0,max_value=.5,step=0.1), \
                        recurrent_dropout = hp.Float('l1_rec_dropout',min_value=0,max_value=.5,step=0.1), \
                        return_sequences = True))
    gru_model.add(GRU(hp.Int('layer 2',min_value=50,max_value=150,step=20), \
                        activation = hp.Choice("l2_activation", values = ["tanh", "relu", "sigmoid"]), \
                        dropout = hp.Float('l2_dropout',min_value=0,max_value=.5,step=0.1), \
                        recurrent_dropout = hp.Float('l2_rec_dropout',min_value=0,max_value=.5,step=0.1)))
    
    # output layer
    gru_model.add(Dense(n_outputs))

    gru_model.compile(loss='mean_squared_error', optimizer=Adam(learning_rate=1e-3))

    return gru_model

# Tuner vorbereiten
tuner = kt.Hyperband(build_GRU_model,
                     objective="val_loss", # objective: zu optimierende Größe
                     max_epochs=100, # Epochen etwas höher anlegen als man erwartet
                     factor=3,
                     hyperband_iterations=5, # Wie oft soll über den Algorithmus iteriert werden
                     directory='kt_dir', # Ordner in dem die Ergebnisse gespeichert werden sollen
                     project_name='gru',
                     overwrite=True)

# tuner.search(): Tunen
stop_early = EarlyStopping(monitor='val_loss', patience=20)
tuner.search(X_train, y_train, validation_split=0.2, callbacks=[stop_early])

#get_best_hyperparameters: Ergebnisse ausgeben
best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
print(f"input: {best_hps.get('input_unit')}")
print(f"input dropout: {best_hps.get('in_dropout')}")
print(f"input recurrent dropout: {best_hps.get('in_rec_dropout')}")
print(f"layer 1: {best_hps.get('layer 1')}")
print(f"l1_activation: {best_hps.get('l1_activation')}")
print(f"l1_dropout: {best_hps.get('l1_dropout')}")
print(f"l1_rec_dropout: {best_hps.get('l1_rec_dropout')}")
print(f"layer 2: {best_hps.get('layer 2')}")
print(f"l2_activation: {best_hps.get('l2_activation')}")
print(f"l2_dropout: {best_hps.get('l2_dropout')}")
print(f"l2_rec_dropout: {best_hps.get('l2_rec_dropout')}")

"""
Results:
=======
Best val_loss So Far: 0.0042203618213534355
Total elapsed time: 03h 05m 14s
INFO:tensorflow:Oracle triggered exit
input: 50
input dropout: 0.0
input recurrent dropout: 0.30000000000000004
layer 1: 110
l1_activation: relu
l1_dropout: 0.2
l1_rec_dropout: 0.2
layer 2: 150
l2_activation: relu
l2_dropout: 0.0
l2_rec_dropout: 0.4
"""
