#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 28 09:49:01 2022

@author: d

Source: https://www.kdnuggets.com/7-essential-data-quality-checks-with-pandas
"""

"""
# =============================================================================
# Preprocessing
# =============================================================================
"""

"""

Dieser Code führt **Datenqualitätsprüfungen** und **Datenvorverarbeitung** mit 
**`pandas`** und **`scikit-learn`** durch. Er enthält verschiedene Methoden zur 
**Datenbereinigung, Skalierung, Transformation und Codierung von Kategorien**.  
---

## **1 Datenqualität prüfen: California Housing Dataset**
Der Code nutzt den **California Housing Dataset** aus `sklearn.datasets`, um 
typische **Datenqualitätsprobleme** zu identifizieren.

### **📌 Wichtige Datenchecks**
✅ **Erster Überblick**:  
- `df.info()`: Überblick über Spalten, Datentypen und fehlende Werte.  
- `df.describe()`: Statistische Zusammenfassung (Mittelwert, Min/Max etc.).  

✅ **Fehlende Werte (`isnull().sum()`)**:  
- Zeigt, ob es Spalten mit fehlenden Daten gibt.  

✅ **Duplikate erkennen (`duplicated()`)**:  
- Identifiziert doppelte Zeilen im DataFrame.  

✅ **Datentypen prüfen (`df.dtypes`)**:  
- Stellt sicher, dass numerische Werte korrekt als `float/int` gespeichert sind.  

✅ **Ausreißer finden (`find_outliers_pandas`)**:  
- Berechnet den **Interquartilsabstand (IQR)** und markiert Werte außerhalb der üblichen Grenzen als Ausreißer.  

✅ **Numerische Werte validieren (`between()`)**:  
- Überprüft, ob Werte in `MedInc` im erwarteten Bereich (0–16) liegen.  

✅ **Logische Datenfehler erkennen**:  
- Falls `AveRooms` (durchschnittliche Zimmerzahl) **kleiner als `AveBedrms` (Schlafzimmerzahl)** ist → Datenproblem.  

✅ **Inkonsistente Datumsformate prüfen**:  
- Nutzt `re.match()`, um zu testen, ob alle Einträge das richtige Format `YYYY-MM-DD` haben.  

---

## **2 Datenvorverarbeitung mit `scikit-learn`**
Nach der Datenprüfung wird die Vorverarbeitung mit `sklearn.preprocessing` durchgeführt.

### **📌 Kategorische Daten codieren**
✅ **`LabelEncoder`**  
- Wandelt **Kategorien** in **numerische Labels** um (z. B. `Paris = 0`, `Tokyo = 1`).  
- **Nachteil**: Werte haben eine Ordnung, die für das Modell problematisch sein kann.  
- Alternative: `OneHotEncoder` für kategorische Features.  

✅ **`OneHotEncoder`**  
- Wandelt **Kategorien in Binärwerte** um (`Male` → `[1, 0]`, `Female` → `[0, 1]`).  
- Setzt `handle_unknown='ignore'`, falls neue Werte auftreten.  

✅ **`OrdinalEncoder`**  
- **Ähnlich wie `LabelEncoder`**, aber für mehrere Spalten gleichzeitig.  
- Gibt Werte **in Rangfolge** aus (z. B. `Low=0, Medium=1, High=2`).  

---

### **📌 Daten skalieren**
✅ **`StandardScaler`**  
- **Mittelwert = 0, Standardabweichung = 1**.  
- Funktioniert gut für **normalverteilte Daten**.  

✅ **`MinMaxScaler`**  
- Skaliert Werte in einen bestimmten Bereich (`0–1` oder `0–2`).  
- Funktioniert gut für **nicht-normalverteilte Daten**.  

✅ **`RobustScaler`**  
- **Robust gegenüber Ausreißern**, da er den **Median** statt Mittelwert verwendet.  

---

## **3 Einordnung des Codes**
| Merkmal | | Dieser Code (Datenprüfung & Preprocessing) |
|---------|-----------------------------------|--------------------------------------------|
| **Fokus** | Modelltraining & Klassifikation | Datenqualität & Vorverarbeitung |
| **Technologien** | Keras, TensorFlow, Scikit-Learn | Pandas, Scikit-Learn |
| **Hauptmethoden** | Neuronale Netze | Skalierung, Codierung, Datenbereinigung |
| **Anwendungsbereich** | Bilderkennung, Klassifikation | Tabellendaten, Machine Learning Preprocessing |

---

## **4 Fazit**
✅ **Bereitet Daten für maschinelles Lernen vor**.  
✅ **Überprüft Datenqualität systematisch**.  
✅ **Anwendbar für tabellarische Daten aus verschiedenen Domänen**.  
✅ **Erweitert die vorherigen neuronalen Netzwerke um Datenvorverarbeitung**. 

"""


#%% Imports

import numpy as np
import pandas as pd
import re
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OrdinalEncoder, \
    OneHotEncoder, RobustScaler, StandardScaler

#%% Settings

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 10)

#%%
"""
# =============================================================================
# Erster Überblick
# =============================================================================
"""

# Daten einlesen
data = fetch_california_housing()

# Daten in Pandas DataFrame umwandeln
df = pd.DataFrame(data.data, columns=data.feature_names)

# Ausgabe Info
print(df.info())

#%% Ausgabe Beschreibung

print(df.describe())

#%% Auf fehlende Werte überprüfen

missing_values = df.isnull().sum()
print("Missing Values:")
print(missing_values)

#%% Duplikate erfassen

duplicate_rows = df[df.duplicated()]
print("Duplicate Rows:")
print(duplicate_rows)

#%% Datentypen erfassen

data_types = df.dtypes
print("Data Types:")
print(data_types)

#%% Ausreißer erfassen

columns_to_check = ['MedInc', 'AveRooms', 'AveBedrms', 'Population']

# Function to find records with outliers
def find_outliers_pandas(data, column):
	Q1 = data[column].quantile(0.25)
	Q3 = data[column].quantile(0.75)
	IQR = Q3 - Q1
	lower_bound = Q1 - 1.5 * IQR
	upper_bound = Q3 + 1.5 * IQR
	outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
	return outliers

# Find records with outliers for each specified column
outliers_dict = {}

for column in columns_to_check:
	outliers_dict[column] = find_outliers_pandas(df, column)

# Print the records with outliers for each column
for column, outliers in outliers_dict.items():
	print(f"Outliers in '{column}':")
	print(outliers)
	print("\n")

#%% Numerische Bereiche validieren (Plausibilität)

# Check numerical value range for the 'MedInc' column
valid_range = (0, 16)  
value_range_check = df[~df['MedInc'].between(*valid_range)]
print("Value Range Check (MedInc):")
print(value_range_check)

#%% Spaltenübergreifende Abhängigkeiten prüfen (Plausibilität)

# AveRooms should not be smaller than AveBedrooms
invalid_data = df[df['AveRooms'] < df['AveBedrms']]
print("Invalid Records (AveRooms < AveBedrms):")
print(invalid_data)

#%% Auf inkonsistente Datenformate überprüfen

data = {'Date': ['2023-10-29', '2023-11-15', '23-10-2023', '2023/10/29', '2023-10-30']}
df = pd.DataFrame(data)

# Define the expected date format
date_format_pattern = r'^\d{4}-\d{2}-\d{2}$'  # YYYY-MM-DD format

# Function to check if a date value matches the expected format
def check_date_format(date_str, date_format_pattern):
	return re.match(date_format_pattern, date_str) is not None

# Apply the format check to the 'Date' column
date_format_check = df['Date'].apply(lambda x: check_date_format(x, date_format_pattern))

# Identify and retrieve entries that do not follow the expected format
non_adherent_dates = df[~date_format_check]

if not non_adherent_dates.empty:
	print("Entries that do not follow the expected format:")
	print(non_adherent_dates)
else:
	print("All dates are in the expected format.")

#%%
"""
# =============================================================================
# Preprocessing
# =============================================================================
"""

# LabelEncoder wandelt Labels in Integer um

le = LabelEncoder()

le.fit(["paris", "paris", "tokyo", "amsterdam"])

print(list(le.classes_))

print(le.transform(["paris", "paris", "tokyo", "amsterdam"]))

print(list(le.inverse_transform([2, 2, 1, 0])))

#%% StandardScaler skaliert mit Mittelwert 0 und Standardabweichung 1

data = [[0, 0], [0, 0], [4, 4], [4, 4]]

scaler = StandardScaler()

scaler.fit(data)

print(scaler.mean_)

transformed_data = scaler.transform(data)

print(transformed_data)

print(scaler.transform([[-1, -1]]))

#%% MinMaxScaler skaliert beliebig, Standard: (0, 1)

data = [[-1, 2],
        [-0.5, 6],
        [0, 10],
        [1, 18]]

scaler = MinMaxScaler() # feature_range=(0, 2)

scaler.fit(data)

# print(scaler.data_max_)

print(scaler.transform(data))

print(scaler.transform([[1, 4]]))

#%% OneHotEncoder codiert in 0 und 1 je nach Kategorie

enc = OneHotEncoder(handle_unknown='ignore')

X = [['Male', "rot"],
     ['Female', "blau"],
     ['Female', "gelb"]]

# X = [['Male', 1], ['Female', 2], ['Female', 3]]

enc.fit(X)

print(enc.categories_)

encoded = enc.transform([['Female', "rot"], ['Male', "grün"]]).toarray()

# encoded = enc.transform([['Female', 1], ['Male', 0]]).toarray()

print(encoded)

inverse = enc.inverse_transform([[0, 1, 1, 0, 0], [0, 0, 0, 1, 0]])

print(inverse)

feature_names = enc.get_feature_names_out(['gender', 'color'])

print(feature_names)

#%% OrdinalEncoder codiert kategoriale Features als Integer Array

enc = OrdinalEncoder()

X = [['Male', 1],
     ['Female', 3],
     ['Female', 2]]

enc.fit(X)

print(enc.categories_)

print(enc.transform([['Female', 3], ['Male', 1]]))

inv = enc.inverse_transform([[1, 0], [0, 1]])

print(inv)

X = [['Male', 1], ['Female', 3], ['Female', np.nan]]

miss = enc.fit_transform(X)

print(miss)

no_miss = enc.set_params(encoded_missing_value=-1).fit_transform(X)

print(no_miss)

#%% RobustScaler skaliert Features mithilfe von Statistiken, die robust gegenüber Ausreißern sind

X = [[ 1., -2.,  2.],
     [-2.,  1.,  3.],
     [ 4.,  1., -2.]]

transformer = RobustScaler()

transformer.fit(X)

robust = transformer.transform(X)

print(robust)
