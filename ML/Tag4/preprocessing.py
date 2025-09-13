# -*- coding: utf-8 -*-
"""
Created on Mon May 19 12:47:45 2025

@author: swetlana
"""

import seaborn as sns

from IPython.display import display
from matplotlib import pyplot as plt
import matplotlib.image as mpimg
from PIL import Image
from pyod.models.abod import ABOD
from pyod.models.cblof import CBLOF
from PyNomaly import loop
from sklearn.preprocessing import minmax_scale

from alibi_detect.od import IForest

import pandas as pd
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import TomekLinks
from imblearn.under_sampling import NearMiss
from imblearn.over_sampling import SMOTE

from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier

import kagglehub
import seaborn as sns  
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler 
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import LabelEncoder 
from sklearn.feature_selection import RFE 

from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import time

#%%

# ============================================================================
# Outlier Detection
# ============================================================================


#%%


# Load Tips Dataset
df = sns.load_dataset('tips')
print(df.head())

# Plot Tips Dataset
plt.figure(dpi=300)
sns.scatterplot(data = df, x = 'total_bill', y = 'tip')
plt.title("Tips Dataset")
plt.show()

#%%
# ABOD

abod_clf = ABOD(contamination=0.05)
abod_clf.fit(df[['total_bill', 'tip']])


abod_clf.labels_

abod_clf.decision_scores_


df['ABOD_Clf'] = abod_clf.labels_

plt.figure(dpi=300)
sns.scatterplot(data = df, x = 'total_bill', y = 'tip', hue = 'ABOD_Clf')
plt.title("ABOD")
plt.show()

#%%
# CBLOF

cblof_clf = CBLOF(contamination=0.05, random_state=42)
cblof_clf.fit(df[['total_bill', 'tip']])

df['CBLOF_Clf'] = cblof_clf.labels_
cblof_clf.decision_scores_


plt.figure(dpi=300)
sns.scatterplot(data = df, x = 'total_bill', y = 'tip', hue = 'CBLOF_Clf')
plt.title("CBLOF")
plt.show()

#%%
# CBLOF Prob

outlier_prob = minmax_scale(cblof_clf.decision_scores_)
df["CBLOF_prob"] = outlier_prob

df["CBLOF_out"] = df['CBLOF_prob'].apply(lambda x: 1 if x > 0.33 else 0)
plt.figure(dpi=300)
sns.scatterplot(data = df, x = 'total_bill', y = 'tip', hue = 'CBLOF_out')
plt.title("CBLOF_prob")
plt.show()

#%%

# LooP

m = loop.LocalOutlierProbability(df[['total_bill', 'tip']], progress_bar=True).fit()
scores = m.local_outlier_probabilities

df['loop_score'] = scores
df['loop_label'] = df['loop_score'].apply(lambda x: 1 if x > 0.50 else 0)

plt.figure(dpi=300)
sns.scatterplot(data = df, x = 'total_bill', y = 'tip', hue = 'loop_label')
plt.title("Loop")
plt.show()

#%%

# ============================================================================
# Imbalanced Data
# ============================================================================

#%%

# Dataset

path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")

print("Path to dataset files:", path)

data = pd.read_csv(path + "/creditcard.csv")
data.columns = data.columns.str.strip()

print(data.head())
print(data.shape)
#%%

data_0 = data[data['Class'] == 0]
data_1 = data[data['Class'] == 1]

data_0 = data_0.sample(n=9000)
data = pd.concat([data_1, data_0])
print(data.Class.value_counts())
#%%

class_count_0, class_count_1 = data['Class'].value_counts()

class_0 = data[data['Class'] == 0] 
class_1 = data[data['Class'] == 1] 


print('class 0:', class_0.shape)
print('class 1:', class_1.shape)

#%%
# Undersampling


class_0_under = class_0.sample(class_count_1)
test_under = pd.concat([class_0_under, class_1], axis=0)


print("total class of 1 and0:",test_under['Class'].value_counts())
test_under['Class'].value_counts().plot(kind='bar', title='count (target)')

#%%
# Undersampling with imblearn

x = data.iloc[:, 0:-1].values

# y-Daten letzte Spalte
y = data.iloc[:, -1].values

rus = RandomUnderSampler(random_state=42, replacement=True)# fit predictor and target variable
x_rus, y_rus = rus.fit_resample(x, y)

print('original dataset shape:', Counter(y))
print('Resample dataset shape', Counter(y_rus))


# %%        NearMiss

# NearMiss ist eine Technik der under-sampling. Anstatt die minority class neu
# zu erfassen, wird die majority class durch die Verwendung eines Abstands mit
# der minority class gleichgesetzt.

nm = NearMiss()

x_nm, y_nm = nm.fit_resample(x, y)

print('Original dataset shape:', Counter(y))
print('Resample dataset shape:', Counter(y_nm))


# %%        Under-Sampling: Tomek Links


tl = TomekLinks(sampling_strategy='majority')

x_tl, y_tl = tl.fit_resample(x, y)

print('Original dataset shape', Counter(y))
print('Resample dataset shape', Counter(y_tl))


#%%

# Oversampling
class_1_over = class_1.sample(class_count_0, replace=True)

test_over = pd.concat([class_1_over, class_0], axis=0)

print("total class of 1 and 0:",test_under['Class'].value_counts())

test_over['Class'].value_counts().plot(kind='bar', title='count (target)')

#%%

# Oversamping with imblearn
ros = RandomOverSampler(random_state=42)

x_ros, y_ros = ros.fit_resample(x, y)
print('Original dataset shape', Counter(y))
print('Resample dataset shape', Counter(y_ros))

#%%
#   Synthetic Minority Oversampling Technique (SMOTE)

# SMOTE algorithm works in 4 simple steps:
#   - a minority class as the input vector.
#   - finde k-neighbors (k_neighbors is specified as an argument in the SMOTE() function).
#   - platzieren einen synthetischen Punkt an einer beliebigen Stelle auf der Linie
#        zwischen dem betrachteten Punkt und seinem gewählten Nachbarn
#   - Wiederholen die Schritte, bis die Daten ausgeglichen sind.


smote = SMOTE()

# fit predictor and target variable
x_smote, y_smote = smote.fit_resample(x, y)

print('Original dataset shape', Counter(y))
print('Resample dataset shape', Counter(y_smote))

#%% Penalize Algorithms (Cost-Sensitive Training)

data_0_svc = data[data['Class'] == 0]
data_1_svc = data[data['Class'] == 1]

# take only 3000 0's sample
data_0_svc = data_0_svc.sample(n=3000)
data_svc = pd.concat([data_1_svc, data_0_svc])

# X_test-Daten bis zu letzten Spalten
x_test = data_svc.iloc[:, 0:-1].values

# y_test-Daten letzte Spalte
y_test = data_svc.iloc[:, -1].values

svc_model = SVC(class_weight='balanced', probability=True)

# x, y sind von 9000 sample data
svc_model.fit(x, y)

svc_predict = svc_model.predict(x_test)# check performance
print('ROCAUC score:',roc_auc_score(y_test, svc_predict))
print('Accuracy score:',accuracy_score(y_test, svc_predict))
print('F1 score:',f1_score(y_test, svc_predict))


# %%        Plotten ROC Curve

# Predict the probabilities for the test set
y_probs = svc_model.predict_proba(x_test)[:, 1]

# Predict the classes for the test set
y_pred = svc_model.predict(x_test)

# Plotting the ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_probs)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.show()


# %%       Random Forest

# Entscheidungsbäume schneiden bei unausgewogenen Daten häufig gut ab.
# Beim modernen maschinellen Lernen übertreffen Baum-Ensembles
# (Random Forests, Gradient Boosted Trees usw.) fast immer einzelne Entscheidungsbäume

rfc = RandomForestClassifier()

# fit the predictor and target
rfc.fit(x, y)

# predict
rfc_predict = rfc.predict(x_test)# check performance
print('ROCAUC score:',roc_auc_score(y_test, rfc_predict))
print('Accuracy score:',accuracy_score(y_test, rfc_predict))
print('F1 score:',f1_score(y_test, rfc_predict))


#%%
# ============================================================================
# PCA
# ============================================================================

#%%

# Dataset
penguins_in = sns.load_dataset("penguins")
print('Head:')
print(penguins_in.head())
print('=====================================================')
print('Columns:')
print(penguins_in.columns)
print('=====================================================')
print('Info:')
print(penguins_in.info())
print('=====================================================')
print('Describe:')
print(penguins_in.describe())
print('=====================================================')
print('NA Werte:')
print(penguins_in.isna().sum())
print('=====================================================')
print('NA 2:')
penguins_na = penguins_in[penguins_in.isna().any(axis=1)]
print(penguins_na)


#%%
# PLot
color_dict = {'Adelie': 'r', 'Chinstrap': 'g', 'Gentoo': 'b'}

colors = np.array(list(map(lambda x: color_dict[x], penguins_in.species)))
fig = plt.figure(dpi=300)
ax = fig.add_subplot(projection='3d')
ax.scatter(xs=penguins_in.bill_length_mm, ys=penguins_in.flipper_length_mm,
           zs=penguins_in.body_mass_g,
           c=colors)

ax.set_xlabel('bill_length_mm')
ax.set_ylabel('flipper_length_mm')
ax.set_zlabel('body_mass_g')
plt.show()

#%%
penguins = penguins_in.dropna()


le = LabelEncoder()
for column in penguins.columns:
    if penguins[column].dtype.name == "object":
        penguins.loc[:,column] = le.fit_transform(penguins[column])

print(penguins.info())
features = list(penguins.columns)   # Holt sich alle Spaltennamen aus dem DataFrame penguins.
                                    # Speichert diese als Liste in der Variable features
targets = features.pop(0)           # pop(0) entfernt das erste Element der Liste features 
                                    # und speichert es in targets (erste Spalte enthält die Zielvariable (species))
print(features)
print(targets)

#%%

X = penguins[features]
y = penguins[targets]

X = StandardScaler().fit_transform(X)

pca = PCA(n_components=2) # .95 for the amount of variance
pc = pca.fit_transform(X)

pcdf = pd.DataFrame(data = pc,
                    columns = ['principal component 1',
                               'principal component 2'])

print(pcdf)

color_dict = {0: 'r', 1: 'g', 2: 'b'}

colors = np.array(list(map(lambda x: color_dict[x], y)))
fig = plt.figure(dpi=300)
pcdf.plot.scatter(x='principal component 1',y='principal component 2',
                  c=colors, ax = plt.gca())
plt.show()

#%%

var_expl = pca.explained_variance_
var = pca.explained_variance_ratio_
print(var_expl)
print(var)










































