# -*- coding: utf-8 -*-
"""
Created on Thu May 22 23:55:21 2025

@author: swett
"""


#%%

#       ============================================================
#       Keras Syntax   
#       ============================================================



import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


df = pd.read_csv('Data/fake_reg.csv')

print(df.head())

sns.pairplot(df)
plt.show()

# Features für Keras aufbereiten
# Es wird kein Dataframe übergeben, nur die values als np array

X = df[['feature1', 'feature2']].values


# Lables (y)

y = df['price'].values

# Train, Test, Seed = 42, Testsize = 30%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

#%%

print(X_train)
print(X_test)
print(X_train.shape)
print(X_test.shape)

print(y_train)
print(y_test)
print(y_train.shape)
print(y_test.shape)

#%%

from sklearn.preprocessing import MinMaxScaler


scaler = MinMaxScaler()
scaler.fit(X_train)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

print(X_train.min())
print(X_test.min())

print(X_train.max())
print(X_test.max())

#%%
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Activation

## Ein Modell erzeugen

# Die TF2 Keras API bietet zwei Methoden zum erzeugen eines Modells. 
# Übergib entweder eine Liste aller Layers auf einmal oder 
# füge sie nacheinander hinzu.

#%%

# Methode: als Liste von Layers
model = Sequential([Dense(units = 2), Dense(units = 1)])

# 2 Layer: 
#    1 Hidden Layer
#    zweite ist die Outputschicht mit einem Ausgabeknoten
# Zielvariable ist stetig; wir lösen ein Regressionsproblem; es wird nur ein Wert ausgegeben - daher units = 1

#%%

# Methode: Layer nacheinander hinzufügen


model = Sequential()
model.add(Dense(4, activation = 'relu'))
model.add(Dense(4, activation = 'relu'))
model.add(Dense(4, activation = 'relu'))

model.add(Dense(1))

# 3 Hidden Layer; eine Outputschicht
# Activation Function ist ReLU, gut geeignet für Regressionsprobleme


#%%
### Optimierer (Optimizer) und loss (Kostenfunktion)

# Beachte, welche Art von Problem du lösen möchtest:

#     # Für multiklassen-Klassifizierungsprobleme
#     model.compile(optimizer='rmsprop',
#                   loss='categorical_crossentropy',
#                   metrics=['accuracy'])

#     # Für binäre Klassifizierungsprobleme
#     model.compile(optimizer='rmsprop',
#                   loss='binary_crossentropy',
#                   metrics=['accuracy'])

#     # Für ein  Regressionsproblem mit gemittelter 
#       quadratischer Abweichung (mean squared error)
#     model.compile(optimizer='rmsprop',
#                   loss='mse')

model.compile(optimizer='rmsprop',loss='mse')


#%%

# Training

# Es folgen einige gebräuchliche Definitionen, die nötig sind zum Verständnis 
# der korrekten Verwendung von Keras:

# *   Sample (Stichprobe): ein Element eines Datensatzes.
#     * Beispiel: 
#         ein Bild ist ein Sample eines Bilderkennungsmodells
#     * Beispiel: 
#         eine Audiodatei ist ein Sample eines Spracherkennungsmodells
# *   Batch (Stapel): 
#     eine Menge von N Samples. Die Samples eines Batch werden unabhängig und prallel prozessiert. Im Training führt ein Batch zu genau einem Update des Modells. Ein Batch bildet die Verteilung der Eingabedaten besser ab als ein einzelnes Bild. Je größer das Batch, desto besser die Abbildung; das Prozessieren des Batches dauert aber entsprechend länger und führt nur zu einem Update. Für die Evaluierung und Vorhersagen ist es empfehlenswert, die maximale vom RAM erlaubte Batchgröße zu wählen (dies ermöglicht eine schnellere Evaluierung und Vorhersage).
# *   Epoche (Epoch): 
#     ein willkürlicher Abschnitt, allgemein definiert als 
#     "ein Durchlauf des gesamten Datensatzes", 
#     wird verwendet um das Training in verschiedene Phasen aufzuteilen, 
#     was hilfreich ist für Logging und periodische Evaluation.
# *   Wenn validation_data oder validation_split mit den Anpassungsmethoden 
#     der Keras-Modelle verwendet werden, wird die Evaluation am Ende jeder 
#     Epoche ausgeführt.
# *   Keras erlaubt es, spezifische  Callbacks zu entwerfen, die am Ende jeder 
#     Epoche ausgeführt werden. Beispiele dafür sind Änderungen der Lernrate und 
#     Modellcheckpoints (speichern).

model.fit(X_train,y_train,epochs=250)

#%%
## Evaluation

    # Die Ergebnisse unsereses Trainings- und Testdatensatzes evaluieren: 
    # Wir vergleichen deren Ergebnisse und überprüfen, 
    # ob ein Overfitting vorliegt.

model.history.history
loss = model.history.history['loss']

sns.lineplot(x=range(len(loss)),y=loss)
plt.title("Training Loss per Epoch")

#%%

### Vergleiche die finale Evaluation (MSE) des Trainings- und Testdatensatzes

#   Diese sollten hoffentlich ziemlich nahe beieinander liegen.

print(model.metrics_names)

training_score = model.evaluate(X_train,y_train,verbose=0)
test_score = model.evaluate(X_test,y_test,verbose=0)

print(f'Training Score: {training_score}')
print(f'Test Score: {test_score}')

#%% weitere Evaluationen
test_predictions = model.predict(X_test)
print(test_predictions)

pred_df = pd.DataFrame(y_test,columns=['Test Y'])
test_predictions = pd.Series(test_predictions.reshape(300,))

pred_df = pd.concat([pred_df,test_predictions],axis=1)
pred_df.columns = ['Test Y','Model Predictions']

sns.scatterplot(x='Test Y',y='Model Predictions',data=pred_df)
plt.show()


pred_df['Error'] = pred_df['Test Y'] - pred_df['Model Predictions']

sns.distplot(pred_df['Error'],bins=50)

from sklearn.metrics import mean_absolute_error,mean_squared_error

mae = mean_absolute_error(pred_df['Test Y'],pred_df['Model Predictions'])
mse = mean_squared_error(pred_df['Test Y'],pred_df['Model Predictions'])
rmse = test_score**0.5

print(f' mae: {mae}')
print(f' mse: {mse}')
print(f' test score: {test_score}')
print(f' rmse: {rmse}')

#%%
# Was ist, wenn wir einen neuen Edelstein ausgraben? 
# Welchen Preis sollte er haben? 
# Dies ist der gleiche Vorgang wie die Vorhersage neuer Testdaten!

# [[Feature1, Feature2]]
new_gem = [[998,1000]]
# Don't forget to scale!
scaler.transform(new_gem)
new_gem = scaler.transform(new_gem)
pred = model.predict(new_gem)

print(pred)

#%%
# Speichern und laden eines Models

from tensorflow.keras.models import load_model
model.save('Keras/my_model.h5')  # creates a HDF5 file 'my_model.h5'

later_model = load_model('Keras/my_model.h5')

pred = later_model.predict(new_gem)

print(f'Das gespeicherte Model kann nun geladen und zur Vorhersage genutzt werden. Der vorhergesagte Preis ist: {pred}')
