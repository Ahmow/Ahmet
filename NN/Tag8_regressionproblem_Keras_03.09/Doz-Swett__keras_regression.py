# -*- coding: utf-8 -*-
"""
Created on Fri May 23 01:07:16 2025

@author: swett
"""

## Der Datensatz

# Wir verwenden Daten aus dem Kaggle-Datensatz:

# https://www.kaggle.com/harlfoxem/housesalesprediction

# #### Featurespalten
    
# * id - Einzigartige ID der verkauften Wohnung
# * date - Datum des Verkaufs
# * price - Preis der verkauften Wohnung
# * bedrooms - Anzahl der Schlafzimmer
# * bathrooms - Anzahl von Badezimmer, wobei 0.5 ein Badezimmer mit Toilette, aber ohne Dusche bezeichnet
# * sqft_living - Quadratfuss des inneren Wohnraums
# * sqft_lot - Quadratfuss Grundstücksgröße
# * floors - Anzahl Etagen
# * waterfront - Bezeichnet ob die Wohnung einen Blick auf eine Wasserfläche hat oder nicht
# * view - Ein Index von 0 bis 4 über die Qualität der Aussicht der Wohnung
# * condition - Ein Index von 1 bis 5 über den Zustand der Wohnung
# * grade - Ein Index von 1 bis 13: 1-3 bedeutet schlechte Konstruktion und Design, 7 durschnittliche Konstruktion und Design und 11-13 exzellente Konstruktion und Design
# * sqft_above - Quadratfuss Wohnfläche überebenerdig 
# * sqft_basement - Quadratfuss Wohnfläche unterebenerdig 
# * yr_built - Baujahr des Hauses
# * yr_renovated - Jahr der letzten Rennovierung
# * zipcode - Postleitzahl des Hauses
# * lat - Breitengrad
# * long - Längengrad
# * sqft_living15 - Quadratfuss der Wohnfläche der 15 nächsten Nachbarn
# * sqft_lot15 - Quadratfuss der Grundstücksgröße der 15 nächsten Nachbarn

#%%

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('Data/kc_house_data.csv')

#%%
# EDA

df.isnull().sum()
df.describe().transpose()

plt.figure(figsize=(12,8))
sns.distplot(df['price'])
sns.countplot(df['bedrooms'])

plt.figure(figsize=(12,8))
sns.scatterplot(x='price',y='sqft_living',data=df)
sns.boxplot(x='bedrooms',y='price',data=df)

plt.figure(figsize=(12,8))
sns.scatterplot(x='price',y='long',data=df)

plt.figure(figsize=(12,8))
sns.scatterplot(x='price',y='lat',data=df)
plt.figure(figsize=(12,8))
sns.scatterplot(x='long',y='lat',data=df,hue='price')

df.sort_values('price',ascending=False).head(20)
#%%
len(df)*(0.01)
non_top_1_perc = df.sort_values('price',ascending=False).iloc[216:]

plt.figure(figsize=(12,8))
sns.scatterplot(x='long',y='lat',
                data=non_top_1_perc,hue='price',
                palette='RdYlGn',edgecolor=None,alpha=0.2)

sns.boxplot(x='waterfront',y='price',data=df)

df.head()
df.info()

df = df.drop('id',axis=1)

#%%

# Feature Erkennung anhand des Datums

df['date'] = pd.to_datetime(df['date'])
df['month'] = df['date'].apply(lambda date:date.month)

df['year'] = df['date'].apply(lambda date:date.year)
sns.boxplot(x='year',y='price',data=df)
sns.boxplot(x='month',y='price',data=df)
df.groupby('month').mean()['price'].plot()
df.groupby('year').mean()['price'].plot()
df = df.drop('date',axis=1)

df.columns

# https://i.pinimg.com/originals/4a/ab/31/4aab31ce95d5b8474fd2cc063f334178.jpg
df['zipcode'].value_counts()

df = df.drop('zipcode',axis=1)
df.head()


df['yr_renovated'].value_counts()

df['sqft_basement'].value_counts()

#%%
## Skalierung und Test-/Trainingaufteilung
X = df.drop('price',axis=1)
y = df['price']


# %%
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3,random_state=101)

# %% 
# ### Skalierung


from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

X_train= scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

X_train.shape

X_test.shape

# %% 
# ## Modell erzeugen

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Activation
from tensorflow.keras.optimizers import Adam

model = Sequential()

model.add(Dense(19,activation='relu'))
model.add(Dense(19,activation='relu'))
model.add(Dense(19,activation='relu'))
model.add(Dense(19,activation='relu'))
model.add(Dense(1))

model.compile(optimizer='adam',loss='mse')

# %% 
# ## Modell trainieren

model.fit(x=X_train,y=y_train.values,
          validation_data=(X_test,y_test.values),
          batch_size=128,epochs=400)

losses = pd.DataFrame(model.history.history)


losses.plot()

# %% 
# # Testdaten evaluieren
# 
# https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics

from sklearn.metrics import mean_squared_error,mean_absolute_error,explained_variance_score


# #### Vorhersage neuer Daten


X_test

predictions = model.predict(X_test)

mean_absolute_error(y_test,predictions)

np.sqrt(mean_squared_error(y_test,predictions))

explained_variance_score(y_test,predictions)

df['price'].mean()

df['price'].median()

# %%
# predictions
plt.scatter(y_test,predictions)

# Perfect predictions
plt.plot(y_test,y_test,'r')


errors = y_test.values.reshape(6480, 1) - predictions

sns.distplot(errors)
plt.show()

# %% 
# ### Vorhersage für neue Wohnungen


single_house = df.drop('price',axis=1).iloc[0]
single_house = scaler.transform(single_house.values.reshape(-1, 19))
single_house
model.predict(single_house)
df.iloc[0]