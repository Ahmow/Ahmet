# -*- coding: utf-8 -*-
"""
Created on Mon May 12 17:15:34 2025

@author: swett
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import os
from statsmodels.formula.api import ols
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, root_mean_squared_error, r2_score



#%%

#%%
df = pd.read_csv('C:/Users/akoca/Desktop/AK/00_Projekte/Python/Einfuerung_Weiterbildung/fork/Python/Ahmet/Maschinelles_Lernen/Tag1/energy_data.csv')

df= df.drop(['Unnamed: 0'], axis = 1)

print(df.head()) #zeigt die ersten Einträge in der Tabelle. gut zum Testen.

print(df.shape) # gibt die zeilen und spalten anzahl wieder

print(df.describe()) #gibt statistische Werte wieder (mean, std, min, count, max, 25%, 50%, 75%)

is_null = df.isnull().sum() # summiert die Anzahl der Null einträge

print(is_null) # gibt die Anzahl der Null'S pro spalte wieder
print(df.columns) # zeigt die Spalten in der Tabelle an
print(df['Building Type'].value_counts()) #alle attribute der Spalte Building Type werden auf ihre Anzahl gezählt.


#%%

sns.histplot(df['Energy Consumption'])
sns.pairplot(df) #führt dazu, dass alle visualisierungen auf einem ganzen block erscheinen

#%%

print(df.groupby(['Day of Week'])[['Energy Consumption']].mean()) # gruppieren nach day of week und dann durchschnitt von engery consumption
print(df.groupby(['Building Type'])[['Energy Consumption']].mean())

#%%

df = pd.get_dummies(df, columns=['Building Type', 'Day of Week'], drop_first=True)
#get_dummies - ändert einträge (nominal variable) in numerische Spalten um. also zu 0 und 1

sns.pairplot(df)

fig = plt.figure(figsize=(10,10))
sns.heatmap(df.corr(), vmin=-1, vmax=1, cmap='coolwarm', annot=True)

print(df.columns)

#%%

# Rename columns(remove space between words)
df.rename(columns={'Square Footage':'Square_Footage', 'Number of Occupants':'Number_of_Occupants', 
                  'Appliances Used':'Appliances_Used','Energy Consumption':'Energy_Consumption',
                  'Building Type_Industrial':'Building_Type_Industrial', 'Building Type_Residential':'Building_Type_Residential',
                  'Day of Week_Weekend':'Day_of_Week_Weekend'}, inplace=True)


print(df.head())
print(df.columns)

#%%
# ===============================================================
# Ordinary Least Squares Regression (OLS)
# Kleinste Quadrate Schätzer
# ===============================================================

ols_formula = 'Energy_Consumption ~ Square_Footage + Number_of_Occupants + Appliances_Used + C(Building_Type_Residential) + C(Building_Type_Industrial)'
# abhängige variable (zielvariable), die ich vorhersagen will ~ unabhängige variablen (features) , die die Änderung
# (verbrauch) erklären soll

print(ols_formula)

OLS = ols(formula=ols_formula, data=df)
model = OLS.fit() # daten werden angepasst an das model
residual = model.resid # kleine residuen -> gute vorhersage. differenz zwischen tatsächliche Werte und vorhergesagten Werten
summary = model.summary() #statistische zusammenfassung
print(summary)


#%%
# ===============================================================
# Histogram 
# Q-Q (Quantile - Quantile) Plot
# ===============================================================


sns.histplot(residual)
plt.title('Distribution of Residuals')
plt.xlabel('Residuals')

sm.qqplot(residual, line='s')
plt.title('Normal Q-Q Plot')
plt.xlabel('Residuals')


#%%

# ==================================================================
# Residuals vs Fitted
# Scatterplot
# ==================================================================

sns.scatterplot(x=model.fittedvalues, y=residual)
plt.title('Fitted values Vs. Residual')
plt.xlabel('Fitted Values')
plt.ylabel('Residual')
plt.axhline(0)
plt.show()



#%%

# =====================================================================
# Lineare Regression - Das Modell
# =====================================================================


X = df.copy()
X = X.drop(columns = ['Energy_Consumption'])# entfernen energyconsuption, weil es unsere Zielvariable ist.
y = df['Energy_Consumption']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
# test und train aber wieso?und wieso teilen wir es auf = 80 - 20 (Testdaten)

lrm = LinearRegression()
lrm.fit(X_train, y_train) # dem Modell wird "beigebracht" bzw. es werden testdaten eingespielt, um vorhersagen zu generieren.

#%%

# =====================================================================
# Lineare Regression  
# Vorhersage mit bereits trainierten Daten
# Evaluation der Modellgüte auf dem Trainingsdatensatz
# =====================================================================
#warum xtrain?
y_train_pred = lrm.predict(X_train) # lrm ist schon die tranierte version und nun möchte ich, dass es meine Energyconsumption(xtrain) vorhersaht
mae = mean_absolute_error(y_train, y_train_pred) # berechnet den durchschnittlichen absoluten Fehler. Wie viel daneben im schnitt
mse = mean_squared_error(y_train,y_train_pred) #durchschnittlichen quadrierten Fehler. wie stark daneben im schnitt, mit berücksichtigung von großen Fehlern. Durch das qua
rmse = np.sqrt(mse) #wurzel von mse, Wie stark daneben (mit Berücksichtigung großer Fehler)
print('Mean Absolute Error=', mae)
print('Mean Square Error=', mse)
print('Root Mean Square Error=', rmse)
print('R squared =',r2_score(y_train, y_train_pred))

#%%
# =====================================================================
# Lineare Regression  
# Vorhersage mit Testdaten
# Evaluation der Modellgüte auf dem Testdatensatz
# =====================================================================

y_pred = lrm.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
print('Mean Absolute Error=', mae)
print('Mean Square Error=', mse)
print('Root Mean Square Error=', rmse)
print('R squared =',r2_score(y_test, y_pred))

#%%


coefficients = lrm.coef_ # enthält die features, es zeigt an wie stark die features die Zielvariable beeinflust.
print(f'Koeffizienten: {coefficients}')

columns = X.columns
print(f'Spalten: {columns}')

#%%
# =====================================================================
# Untersuchung der Einflussgrößen (Features)
# =====================================================================


feature_importance = pd.DataFrame({'Features':columns, 'Importance':np.abs(coefficients)}) #nimmt den absoluten Wert
feature_importance = feature_importance.sort_values(by='Importance', ascending=True)
feature_importance.plot(x='Features', y='Importance', kind='barh')

#%%












































        
        
        
        
        
        
        
        
        
        


























