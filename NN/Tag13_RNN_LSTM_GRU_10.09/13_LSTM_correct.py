#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 23 15:52:40 2024

@author: d

Sources: https://towardsdatascience.com/a-brief-introduction-to-recurrent-neural-networks-638f64a61ff4
         https://machinelearningmastery.com/time-series-prediction-lstm-recurrent-neural-networks-python-keras/
         https://medium.com/swlh/hyperparameter-tuning-in-keras-tensorflow-2-with-keras-tuner-randomsearch-hyperband-3e212647778f
"""

import chime
import keras_tuner as kt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.backend import clear_session
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tqdm import tqdm

#%% Settings

# Set plot quality of matplotlib permanently to 300 dpi
plt.rcParams['figure.dpi'] = 300

chime.theme('material')

#%% Datensatz einlesen und anzeigen

dataset_in = pd.read_csv('airline-passengers.csv', engine='python')
print(dataset_in.head())
print()
print(dataset_in.tail())
# Zeitabstände immer gleich -> obsolet -> drop
data = pd.DataFrame(dataset_in["Passengers"])

# Plot
plt.plot(data)
plt.xlabel("Month")
plt.ylabel("Passengers")
plt.show()

#%% Preprocessing

# Transform into np.array + float32
dataset_arr = data.values
dataset = dataset_arr.astype("float32")

# Normalization
scaler = MinMaxScaler(feature_range=(0, 1)) 
data = scaler.fit_transform(dataset)

#%%

# Function to create input and output sequences for the LSTM
def lookbacker(arr: np.array, lookbacks: list, future: int) -> np.array:
    """
    Takes an array and creates new columns with lookbacks,
    returns an array beginning with the first entry where all columns have entries
    and an array with the target that lies {future steps} in the future
    """
    
    temp_arr = np.pad(arr, ((0, 0), (0, len(lookbacks))), mode='constant', constant_values=0)

    for idx, l in enumerate(lookbacks):
        for i in range(len(arr)):
            if i+l < len(arr):
                temp_arr[i+l,idx+1] = arr[i][0]
    
    X = temp_arr[max(lookbacks):-future]
    
    y = arr[max(lookbacks)+future:]
        
    return X, y

# lookbacks = [1,7,14,28] # for daily data
lookbacks = [1,3,6,12] # for monthly data

X, y = lookbacker(data, lookbacks, 1)

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=20, shuffle=False)

# Reshape data for LSTM input: [samples, time steps, features]
X_train = np.reshape(X_train, (X_train.shape[0], len(lookbacks)+1, 1))
X_test = np.reshape(X_test, (X_test.shape[0], len(lookbacks)+1, 1))

#%% Define LSTM model

model = Sequential()
model.add(LSTM(180, dropout=0.1, recurrent_dropout=0.0, return_sequences=True, input_shape=(len(lookbacks)+1, 1)))
model.add(LSTM(100, activation="sigmoid", dropout=0.25, recurrent_dropout=0.3, return_sequences=True))
model.add(LSTM(140, activation="tanh", dropout=0.1, recurrent_dropout=0.0))
model.add(Dense(1))
model.compile(loss='mean_squared_error', optimizer=Adam(learning_rate=0.001))

"""
input: 180
input dropout: 0.1
input recurrent dropout: 0.0
layer 1: 100
l1_activation: sigmoid
l1_dropout: 0.25
l1_rec_dropout: 0.30000000000000004
layer 2: 140
l2_activation: tanh
l2_dropout: 0.1
l2_rec_dropout: 0.0
"""

# Train the model
num_weights = len(X_train)
weights = np.linspace(1, 5, num_weights)
model.fit(X_train, y_train, epochs=100, batch_size=1, sample_weight=weights, \
          validation_data=(X_test,y_test), verbose=1)

# Evaluate the model
loss = model.evaluate(X_test, y_test)
print("Test Loss:", loss)

#%% Improved predictions

predictions = []

for i in tqdm(range(len(X_test))):
    y_pred = model.predict(X_test[i].reshape(1,len(lookbacks)+1,1), verbose=0)
    predictions.append(y_pred[0][0])
    if i < len(X_test) - 1:
        X_test[i+1][-1] = y_pred # X_test correction

#%% Pred and Visualization

# Make Prediction
train_predictions = model.predict(X_train)

# Plot train and test data
plt.figure(figsize=(10, 6))
plt.plot(np.arange(max(lookbacks), len(data) - min(lookbacks) - len(X_test)), y_train, label='Train', color='blue')
plt.plot(np.arange(max(lookbacks) - 1, len(data) - min(lookbacks) - len(X_test) - 1), train_predictions, label='Train_Pred', color='red')
plt.plot(np.arange(len(data) - len(y_test), len(data)), y_test, label='Test', color='green')
plt.plot(np.arange(len(data) - len(y_test) - 1, len(data) - 1), predictions, label='Predictions', color='red')
plt.xlabel('Time')
plt.ylabel('Value')
plt.title('Train and Test Data')
plt.legend()
plt.show()

#%% Hyperparameter Tuning

def build_LSTM_model(hp):
    # clear session
    clear_session()
    # define parameters
    n_timesteps, n_features, n_outputs = len(lookbacks)+1, X_train.shape[2], y_train.shape[1]

    # define model
    lstm_model = Sequential()
    lstm_model.add(LSTM(hp.Int('input_unit', min_value=50,max_value=190,step=10), \
                        dropout = hp.Float('in_dropout',min_value=0,max_value=.5,step=0.05), \
                        recurrent_dropout = hp.Float('in_rec_dropout',min_value=0,max_value=.5,step=0.05), \
                        input_shape = (n_timesteps, n_features), \
                        return_sequences = True))
    lstm_model.add(LSTM(hp.Int('layer 1',min_value=50,max_value=190,step=10), \
                        activation = hp.Choice("l1_activation", values = ["tanh", "relu", "sigmoid"]), \
                        dropout = hp.Float('l1_dropout',min_value=0,max_value=.5,step=0.05), \
                        recurrent_dropout = hp.Float('l1_rec_dropout',min_value=0,max_value=.5,step=0.05), \
                        return_sequences = True))
    lstm_model.add(LSTM(hp.Int('layer 2',min_value=50,max_value=190,step=10), \
                        activation = hp.Choice("l2_activation", values = ["tanh", "relu", "sigmoid"]), \
                        dropout = hp.Float('l2_dropout',min_value=0,max_value=.5,step=0.05), \
                        recurrent_dropout = hp.Float('l2_rec_dropout',min_value=0,max_value=.5,step=0.05)))
    
    # output layer
    lstm_model.add(Dense(n_outputs))

    lstm_model.compile(loss='mean_squared_error', optimizer=Adam(learning_rate=1e-3))

    return lstm_model

# Tuner vorbereiten
# Hyperband
# tuner = kt.Hyperband(build_LSTM_model,
#                      objective="val_loss", # objective: zu optimierende Größe
#                      max_epochs=110, # Epochen etwas höher anlegen als man erwartet
#                      factor=3,
#                      hyperband_iterations=5, # Wie oft soll über den Algorithmus iteriert werden
#                      directory='kt_dir', # Ordner in dem die Ergebnisse gespeichert werden sollen
#                      project_name='lstm',
#                      overwrite=True) # Set to False when loading

# Hyperband II
tuner = kt.Hyperband(build_LSTM_model,
                     objective="val_loss", # objective: zu optimierende Größe
                     factor=3,
                     hyperband_iterations=5, # Wie oft soll über den Algorithmus iteriert werden
                     directory='kt_dir_2', # Ordner in dem die Ergebnisse gespeichert werden sollen
                     project_name='lstm_2',
                     overwrite=True) # Set to False when loading

# BayesianOptimization
# tuner = kt.BayesianOptimization(build_LSTM_model,
#                                 objective="val_loss",
#                                 max_trials=10,
#                                 num_initial_points=None,
#                                 alpha=0.0001,
#                                 beta=2.6,
#                                 directory='kt_bayes',
#                                 project_name='lstm_bayes',
#                                 overwrite=True)

# BayesianOptimization II
# tuner = kt.BayesianOptimization(build_LSTM_model,
#                                 objective="val_loss",
#                                 max_trials=100,
#                                 num_initial_points=None,
#                                 alpha=0.0001,
#                                 beta=2.6,
#                                 directory='kt_bayes_2',
#                                 project_name='lstm_bayes_2',
#                                 overwrite=True)

# Tunen
stop_early = EarlyStopping(monitor='val_loss', patience=20)
num_weights = len(X_train)
weights = np.linspace(1, 5, num_weights)

tuner.search(X_train, y_train, validation_data=(X_test,y_test), shuffle=False, \
             callbacks=[stop_early], sample_weight=weights)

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

chime.success()

"""
# =============================================================================
# Hyperband
# =============================================================================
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

# =============================================================================
# Hyperband 2
# =============================================================================

Best val_loss So Far: 0.015352738089859486
Total elapsed time: 02h 28m 04s
input: 180
input dropout: 0.1
input recurrent dropout: 0.0
layer 1: 100
l1_activation: sigmoid
l1_dropout: 0.25
l1_rec_dropout: 0.30000000000000004
layer 2: 140
l2_activation: tanh
l2_dropout: 0.1
l2_rec_dropout: 0.0

# =============================================================================
# Bayesian Optimization
# =============================================================================

Best val_loss So Far: 0.019190797582268715
Total elapsed time: 02h 51m 10s
input: 150
input_activation: tanh
input dropout: 0.25
input recurrent dropout: 0.35000000000000003
layer 1: 90
l1_activation: sigmoid
l1_dropout: 0.25
l1_rec_dropout: 0.05
layer 2: 100
l2_activation: tanh
l2_dropout: 0.25
l2_rec_dropout: 0.25

# =============================================================================
# without input activation function but with sample weights
# =============================================================================

Best val_loss So Far: 0.018976811319589615
Total elapsed time: 00h 21m 03s
input: 100
input dropout: 0.25
input recurrent dropout: 0.2
layer 1: 180
l1_activation: tanh
l1_dropout: 0.0
l1_rec_dropout: 0.35000000000000003
layer 2: 190
l2_activation: sigmoid
l2_dropout: 0.0
l2_rec_dropout: 0.1

"""
