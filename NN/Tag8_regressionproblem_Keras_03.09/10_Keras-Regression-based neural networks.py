# -*- coding: utf-8 -*-
"""
Created on Mon Nov  7 11:29:52 2022

@author: Louisa
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from tensorflow.python.keras.models import Sequential
from tensorflow.python.keras.layers import Dense
from tensorflow.python.keras.wrappers.scikit_learn import KerasRegressor
#%%
# Einlesen des datasets
dataset = pd.read_csv(r"C:\Users\Louisa\.spyder-py3\educx-Python\NeuronaleNetze\cars.csv")
print(dataset.head())
#%%
# Die Variablen werden in unabhängige und abhängige Variablen unterteilt

x=dataset[["age", "gender", "miles", "debt", "income"]].values
y=dataset[["sales"]].values
print(x[:5])
print(y[:5])
#%%
#y=np.reshape(y, (-1,1))
# Wir skalieren unsere Werte auf Werte zwischen 0 & 1

scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()

print(scaler_x.fit(x))
xscale=scaler_x.transform(x)
print(scaler_y.fit(y))
yscale=scaler_y.transform(y)

print(xscale[:5])
print(yscale[:5])
#%%
# Wir teilen die Werte in test- und train-Daten auf

X_train, X_test, y_train, y_test = train_test_split(xscale, yscale)
#%%
# Wir bestimmen das Model (Sequential) und die Anzahl an nodes in jedem layer
# Sequential ist das Standardmodel in Keras für neuronale Netze
# wir bestimmen willkürlich 2 hidden layers mit 12 und 8 nodes

model = Sequential()
# kernel_initializer = normal: normal distribution is used to initalise weights 
model.add(Dense(12, input_dim=5, kernel_initializer='normal', activation='relu'))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='linear'))
model.summary()
#%%
# mit der compile methode definiert man den loss, optimizer und metrics

# loss: definiert den Fehler währrend des Lernprozesses (msd = costfunction,
#  also der quadrierte, mittlere Abstand)

# optimizer: die Methode nach der die Gewichte angepasst werden 
#  (zB: SGD = Stochastic gradient descent optimizer)

# metrics: evaluieren die performance des models
#  mse = mean squared error
#  mae = mean absolute error
    
model.compile(loss='mse', optimizer='adam', metrics=['mse','mae'])
#%%
# mit der fit methode wird dann das model trainiert

history = model.fit(X_train, y_train, epochs=150, batch_size=50,  verbose=1, validation_split=0.2)
#%%
# plotten den loss (summierten Abstandsquadrate = cost function)
# und den Fehler (Abweichung der Vorhersage vom tatsächlichen Wert)
# Loss und val_loss sollen möglicht klein sein

print(history.history.keys())
# "Loss"
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'validation'], loc='upper left')
plt.show()
#%%
# Jetzt fragen wir den Autokaufpreis für eine Person an:
# ["age", "gender", "miles", "debt", "income"]
Xnew = np.array([[40, 0, 26, 9000, 8000]])
#%%
# Für die Berechnung durch das NN normalisieren wir die Werte
Xnew= scaler_x.transform(Xnew)
ynew= model.predict(Xnew)

# Invertieren die Normalisierung für die korrekte Ausgabe wieder
ynew = scaler_y.inverse_transform(ynew) 
Xnew = scaler_x.inverse_transform(Xnew)
print("X=%s, Predicted=%s" % (Xnew[0], ynew[0]))