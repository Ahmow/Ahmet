# -*- coding: utf-8 -*-
"""
Created on Tue May 11 07:20:55 2021

@author: HP
"""

"""Binary classification for Pinguin data set using decision tree from sklean"""

# =============================================================================
# """ Binäre Klassifikation mit dem Decision Tree (Entscheidungsbaum)
# mit Penguins-Datensatz) """ 
# =============================================================================

# Ein Entscheidungsbaum ist ein Tool zur Entscheidungsunterstützung, das ein 
# baumartiges Modell von Entscheidungen und deren moeglichen Konsequenzen
# verwendet, einschliesslich der Ergebnisse zufälliger Ereignisse, der 
# Ressourcenkosten und des Nutzens.

# Entscheidungsbäume gehören aufgrund ihrer Verstaendlichkeit und Einfachheit 
# zu den beliebtesten Algorithmen fuer maschinelles Lernen.

# Binärbäume sind in der Informatik die am haufigsten verwendete Unterart der 
# Bäume. Die Knoten eines Binärbäumes haben höchstens zwei direkte Nachkommen.

# Das Lernen von Entscheidungsbaumen ist einer der prädiktiven 
# Modellierungsansätze für Statistik, Data Mining und maschinelles Lernen. 
# Es verwendet einen Entscheidungsbaum (als Vorhersagemodell), um von 
# Beobachtungen zu einem Element (in den Zweigen dargestellt) zu Schluss-
# folgerungen über den Zielwert des Elements (in den Blättern dargestellt) 
# zu gelangen.

# Baummodelle, bei denen die Zielvariable einen diskreten Satz von Werten 
# annehmen kann, werden als Klassifizierungsbäume bezeichnet. In diesen 
# Baumstrukturen stellen Blätter Klassenbeschriftungen dar und Zweige stellen
# Konjunktionen von Merkmalen dar, die zu diesen Klassenbeschriftungen führen.

# Quelle: Wikipedia

# Für die Schätzung, wie gut unsere Klassifikation ist, werden wir den Gini-
# Index verwenden. Der index hat die Werte 0 bis 1. 

# Gini Index = 1 - (Summe aller Elemente(Pi)^2).

# Bei 0 heisst es, dass die Klassifizierung "Rein" ist (alle Elemente gehören 
# zu spezifischer Klasse oder es gibt nur eine Klasse). 
# Bei 1= die Zufalldistribution der Werte zwischen unterschiedlichen Klassen. 
# 0.5= zeigt eine gleichmäßige Verteilung der Elemente über einige Klassen.

# Quelle: https://medium.com/analytics-steps/understanding-the-gini-index
#-and-information-gain-in-decision-trees-ab4720518ba8

"""Importieren der benötigten Packete"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
       
# Einlesen des Penguins-Datensatzes
penguins=pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\Neuronale Netze\PENGUINS.csv", sep=',')
penguins.head()
penguins.info()
penguins.describe()

""" Describe penguins data set---------------------------------------------"""

# Unetrsuchung nach fehlenden Werten
penguins.isnull().sum()

# Elimienung von Missing NA
penguins.dropna(inplace=True)


# Wie scheuen uns die Verteilung der Variablen 'bill_length_mm,'bill_depth_mm
                                                       #und flipper_length_mm
sns.distplot(a=penguins['bill_length_mm'])

sns.distplot(a=penguins['bill_depth_mm'])

sns.distplot(a=penguins['flipper_length_mm'])


# Kreuztablen für die Variablen species versus island und versus sex
y_is_class = pd.crosstab(index=penguins["island"], 
                             columns=penguins["species"],
                             margins=True,normalize='index')

y_is_class




y_sex_class = pd.crosstab(index=penguins["sex"], 
                             columns=penguins["species"],
                             margins=True,normalize='index')

y_sex_class


# Tortendiagram für die Verteilung der Penguins
plt.pie(penguins["species"].value_counts(),labels = penguins["species"].unique())


"""Binary classification for penguins dataset using Decision Tree Classifier 
                                                            from Scikit-Learn"""

# Binaere Zielvariable definieren
penguins.groupby(['island', 'species']).size().reset_index(name='counts')
all_variable=penguins[penguins.species!="Gentoo"]
binary_taget=all_variable.species

# feature selection definieren
X = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm']
features = all_variable[X]

# data set spliten in test und training data sets
X_train, X_test, y_train, y_test = train_test_split(features, binary_taget, 
                                                    test_size=0.30, 
                                                    random_state=985)

# Create Decision Tree classifier object
penguins_dt = DecisionTreeClassifier(max_depth=5) # Model des Decision trees

# Train Decision Tree Classifer
fit= penguins_dt.fit(X_train, y_train)

#Predict the response for test dataset
y_pred = fit.predict(X_test)

# Model Accuracy, how often is the classifier correct?
print(classification_report(y_test, y_pred))
accuracy_score(y_test, y_pred)

# Train Decision Tree Classifer
model_fit= penguins_dt.fit(features, binary_taget)

from sklearn import tree
fig, axis=plt.subplots(nrows=1, ncols=1, figsize=(4,4), dpi=1000)
tree.plot_tree(model_fit, class_names=True)

    
    
    
    
