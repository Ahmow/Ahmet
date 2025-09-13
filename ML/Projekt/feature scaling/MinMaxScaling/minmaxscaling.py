import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


#1. Daten analysieren bzw. erkunden
    # - Was für typen haben die spalten z.B. nummerisch etc?
    # - Hat die spalle NULL's
    # - Wie sehen die Wertebereiche aus? Min, Max,Std, Mittelwert
    # - duplikate erfassen

df = pd.read_csv(r"C:\Users\akoca\Desktop\AK\00_Projekte\Python\Einfuerung_Weiterbildung\fork\Python\Ahmet\ML\Projekt\feature scaling\MinMaxScaling\winequality-red.csv")

#typen der Spalten
print(df.info())

# Wertebereiche wie std,min, max, mean usw.
print(df.describe())

#missing values oder NULL's
missing_values = df.isnull().sum()
print(f"missing_values: {missing_values}" )

#duplikate erfassen
duplicate_rows = df[df.duplicated()]
print(f"duplicate rows: {duplicate_rows}")


#minmax

scaler =MinMaxScaler()
scaled_data= scaler.fit_transform(df)

print(scaled_data)