#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct 18 10:07:58 2023

@author: d
"""

"""
# =============================================================================
# Handling Missing Values in Python
# =============================================================================

Sources: 
    https://scikit-learn.org/stable/modules/impute.html
    https://www.analyticsvidhya.com/blog/2022/05/handling-missing-values-with-random-forest/
    https://www.kaggle.com/code/parulpandey/a-guide-to-handling-missing-values-in-python?scriptVersionId=38521662
"""

#%% Intro

# Real world data is messy and often contains a lot of missing values.
# There could be multiple reasons for the missing values but primarily
# the reason for missingness can be attributed to

# Reason for missing Data
# - Data doesn't exist
# - Data not collected due to human error
# - Data deleted accidently

# Either way we need to address this issue before we proceed with the
# modeling stuff. It is also important to note that some algorithms like
# XGBoost and LightGBM can treat missing data without any preprocessing.

#%% Imports

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import miceforest as mf
import missingno as msno # install with pip, then conda install scikit-learn
import numpy as np # version < 2.0
import pandas as pd
import random
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer

# temporarily hack sklearn to make missingpy work
import sklearn.neighbors._base
import sys
sys.modules['sklearn.neighbors.base'] = sklearn.neighbors._base
sys.modules['sklearn.neighbors._base._check_weights'] = sklearn.neighbors._base._get_weights

from missingpy import MissForest # pip install missingpy

#%% Missing value treatment

img = mpimg.imread('missing_value_treatment.png')
plt.figure(dpi=300)
imgplot = plt.imshow(img)
plt.gca().set_xticks([])
plt.gca().set_yticks([])
plt.show()

#%% Load data

titanic = sns.load_dataset("titanic")
print(titanic.shape)
print(titanic.head())

#%% Check distribution of target column

print(titanic['survived'].value_counts())

plt.figure(dpi=300)
s = sns.countplot(x = 'survived', data = titanic)
sizes=[]
for p in s.patches:
    height = p.get_height()
    sizes.append(height)
    s.text(p.get_x()+p.get_width()/2.,
            height + 4,
            f"{height/len(titanic)*100:.2f}%",
            ha="center", fontsize=12)
plt.ylim(0, 600)
plt.show()

#%%
"""
# =============================================================================
# Detecting Missing values
# =============================================================================
"""

# Credit: https://www.kaggle.com/willkoehrsen/start-here-a-gentle-introduction

def missing_values_table(df):
    # Total missing values
    mis_val = df.isnull().sum()
    
    # Percentage of missing values
    mis_val_percent = 100 * df.isnull().sum() / len(df)
    
    # Make a table with the results
    mis_val_table = pd.concat([mis_val, mis_val_percent], axis=1)
    
    # Rename the columns
    mis_val_table_ren_columns = mis_val_table.rename(
    columns = {0 : 'Missing Values', 1 : '% of Total Values'})
    
    # Sort the table by percentage of missing descending
    mis_val_table_ren_columns = mis_val_table_ren_columns[
        mis_val_table_ren_columns.iloc[:,1] != 0].sort_values(
    '% of Total Values', ascending=False).round(1)
    
    # Print some summary information
    print("Your selected dataframe has "
          + str(df.shape[1]) + " columns.\n"      
          "There are " + str(mis_val_table_ren_columns.shape[0])
          + " columns that have missing values.")
    
    # Return the dataframe with missing information
    return mis_val_table_ren_columns

titanic_missing = missing_values_table(titanic)

print(titanic_missing)

#%% Detecting missing data visually using Missingno library

msno.bar(titanic)
plt.show()

#%% Visualizing the locations of the missing data

msno.matrix(titanic)
plt.show()

#%% Visualizing data sample

msno.matrix(titanic.sample(100))
plt.show()

#%% Reasons for Missing Values

img = mpimg.imread('missing_data_mechanisms.jpeg')
plt.figure(dpi=300)
imgplot = plt.imshow(img)
plt.gca().set_xticks([])
plt.gca().set_yticks([])
plt.show()

#%% Finding reason for missing data using matrix plot

msno.matrix(titanic)
plt.show()

# The embarked column has very few missing values that do not seem to be
# correlated with any other column, Hence, the missingness in embarked
# column can be attributed as missing completely at random.

# Both the age and the deck columns have a lot of missing values.
# This could be a case of MAR as we cannot directly observe the reason
# for missingness of data in these columns.

#%% Sorting values by age to see if there is a pattern

# sorted by Age
srtd = titanic.sort_values('age')
msno.matrix(srtd)
plt.show()

#%% Sorting values by deck to see if there is a pattern

# sorted by Age
srtd = titanic.sort_values('deck')
msno.matrix(srtd)
plt.show()

# Hence it is clear that here is no relation between the missingness
# in age and deck column.To cement this conclusion further we can
# also draw a heatmap among the different variables in the dataset.

#%% Finding reasons for missing data using a Heatmap

msno.heatmap(titanic)
plt.show()

# The heatmap function shows that there are no strong correlations between
# missing values of different features. This is good; low correlations
# further indicate that missing data is MAR.

#%% Finding reasons for missing data using Dendrogram

# A dendogram is a tree diagram of missingness.
# It groups the highly correlated variables together.

msno.dendrogram(titanic)
plt.show()

# Let's read the above dendrogram from a top-down perspective:

# - Cluster leaves which linked together at a distance of zero fully predict
#   one another's presence — one variable might always be empty when another
#   is filled, or they might always both be filled or both empty, and so
#   on (missingno documentation)

# - the missingness of embarked tends to be more similar to age than to
#   deck and so on. However, in this particluar case, the correlation is
#   high since embarked column has very few missing values.

# This dataset doesn't have much missing values but if you use the same
# methodology on datasets having a lot of missing values, some interesting
# pattern will definitely emerge.

#%%
"""
# =============================================================================
# Treating Missing values
# =============================================================================
"""

# =============================================================================
# Deletion
# =============================================================================

# Deletion means to delete the missing values from a dataset.
# This is however not recommended as it might result in loss of
# information from the dataset. We should only delete the missing
# values from a dataset if their proportion is very small.
# Deletions are further of three types:

img = mpimg.imread('deletions.png')
plt.figure(dpi=300)
imgplot = plt.imshow(img)
plt.gca().set_xticks([])
plt.gca().set_yticks([])
plt.show()

#%% Pairwise Deletion

# Parwise Deletion is used when values are missing completely at random
# i.e MCAR. During pairwise deletion, only the missing values are deleted.
# All operations in pandas like mean, sum etc intrinsically skip missing values.

print(titanic.isnull().sum())

titanic_1 = titanic.copy()

# pandas skips the missing values and calculates mean of the remaining values
print("Mean age:", titanic_1['age'].mean().round(1))

#%% Listwise Deletion / Dropping rows

# During Listwise deletion complete rows (which contain the missing values)
# are deleted. As a result, it is also called complete case deletion. Like
# pairwise deletion, listwise deletions are also only used for MCAR values.

# Drop rows which contains any NaN or missing value for age column
titanic_1.dropna(subset=['age', 'deck'], how='any', inplace=True)
print(titanic_1[['age', 'deck']].isnull().sum())
print(titanic_1.shape)

# The age/deck column now doesn't have any missing values. A major disadvantage
# of listwise deletion is that a major chunk of data and hence a lot of
# information is lost. Hence, it is advisable to use it only when the
# number of missing values is very small.

#%% Dropping complete columns

# If a column contains a lot of missing values, say more than 80%, and
# the feature is not significant, you might want to delete that feature.
# However, again, it is not a good methodology to delete data.

#%%
# =============================================================================
# Imputations Techniques for non Time Series Problems
# =============================================================================

img = mpimg.imread('imputations.png')
plt.figure(dpi=300)
imgplot = plt.imshow(img)
plt.gca().set_xticks([])
plt.gca().set_yticks([])
plt.show()

# Imputation refers to replacing missing data with substituted values.
# There are a lot of ways in which the missing values can be imputed
# depending upon the nature of the problem and data. Dependng upon the
# nature of the problem, imputation techniques can be broadly they can
# be classified as follows:

# - Imputating with a constant value
# - Imputation using the statistics (mean, median or most frequent) of
#   each column in which the missing values are located

#%% Imputing with a constant

titanic_constant = titanic.copy()
# setting strategy to 'constant' 
const_imputer = SimpleImputer(strategy='constant', fill_value=0) # imputing using constant value
titanic_constant.iloc[:,:] = const_imputer.fit_transform(titanic_constant)

print(titanic_constant.isnull().sum())

#%% Setting strategy to 'most_frequent' to impute by the most frequent value

titanic_most_frequent = titanic.copy()
most_imputer = SimpleImputer(strategy='most_frequent') # strategy can also be mean or median 
titanic_most_frequent.iloc[:,:] = most_imputer.fit_transform(titanic_most_frequent)

print(titanic_most_frequent.isnull().sum())

#%%
# =============================================================================
# Imputations Techniques for Time Series Problems
# =============================================================================

# Now let's look at ways to impute data in a typical time series problem.
# Tackling missing values in time Series problem is a bit different.
# The fillna() method is used for imputing missing values in such problems.

# Basic Imputation Techniques
# - 'ffill' or 'pad' - Replace NaN s with last observed value
# - 'bfill' or 'backfill' - Replace NaN s with next observed value
# - Linear interpolation method

# Time Series dataset
# The dataset is called Air Quality Data in India (2015 - 2020) and it
# contains air quality data and AQI (Air Quality Index) at hourly and
# daily level of various stations across multiple cities in India.
# The dataset has a lot of missing values and and is a classic Time
# series problem.

city_day = pd.read_csv('city_day.csv', parse_dates=True, index_col='Date')
city_day1 = city_day.copy(deep=True)
print(city_day.head())

#%% Check for missing values

city_day_missing = missing_values_table(city_day)
print(city_day_missing)

#%% Show Xylene column

print(city_day['Xylene'][50:65])

#%% Imputing using ffill

city_day.ffill(inplace=True)
print(city_day['Xylene'][50:65])

#%% Show AQI column

print(city_day['AQI'][20:30])

#%% Imputing using bfill

city_day.bfill(inplace=True)
print(city_day['AQI'][20:30])

#%% Imputation using Linear Interpolation method

# Time series data has a lot of variations against time. Hence, imputing
# using backfill and forward fill isn't the best possible solution to
# address the missing value problem. A better alternative would be to
# use interpolation methods, where the values are filled with incrementing
# or decrementing values.

# Linear interpolation is an imputation technique that assumes a linear
# relationship between data points and utilises non-missing values from
# adjacent data points to compute a value for a missing data point.

# Refer to the official documentation for a complete list of interpolation
# strategies here: https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.interpolate.html

#%% Show Xylene column

print(city_day1['Xylene'][50:65])

#%% Interpolate using the linear method

city_day1['Xylene'] = city_day1['Xylene'].interpolate(limit_direction="both")
print(city_day1['Xylene'][50:65].round(2))

#%%
# =============================================================================
# Advanced Imputation Techniques
# =============================================================================

# Advanced imputation techniques uses machine learning algorithms to
# impute the missing values in a dataset unlike the previous techniques
# where we used other column values to predict the missing values.
# We shall look at the following two techniques:

# - Nearest neighbors imputation
# - Multivariate feature imputation

#%% K-Nearest Neighbor Imputation

# The KNNImputer class provides imputation for filling in missing values
# using the k-Nearest Neighbors approach.Each missing feature is imputed
# using values from n_neighbors nearest neighbors that have a value for
# the feature. The feature of the neighbors are averaged uniformly or
# weighted by distance to each neighbor.

print("Missing values before:", titanic['age'].isnull().sum())

titanic_knn = titanic.copy(deep=True)

knn_imputer = KNNImputer(n_neighbors=2, weights="uniform")
titanic_knn['age'] = knn_imputer.fit_transform(titanic_knn[['age']])

print("Missing values after:", titanic_knn['age'].isnull().sum())

#%% Multivariate Imputation by Chained Equations (MICE)

# A strategy for imputing missing values by modeling each feature with
# missing values as a function of other features in a round-robin fashion.
# It performns multiple regressions over random sample of the data, then
# takes the average of the multiple regression values and uses that value
# to impute the missing value. In sklearn, it is implemented as follows:

titanic_mice = titanic.copy(deep=True)

mice_imputer = IterativeImputer()
titanic_mice['age'] = mice_imputer.fit_transform(titanic_mice[['age']])

print("Missing values after:", titanic_mice['age'].isnull().sum())

#%% Mice Forest

titanic_mf = titanic.copy(deep=True)

# Create kernels  
kernel = mf.ImputationKernel(
  data=titanic_mf[["survived", "pclass", "age", "sibsp", "parch", "fare"]],
  random_state=1234
)

# Run the MICE algorithm for 3 iterations on each of the datasets
kernel.mice(3)
# print(kernel)
titanic_mf[["survived", "pclass", "age", "sibsp", "parch", "fare"]] = kernel.complete_data(dataset=0, inplace=False)

print("Missing values after:", titanic_mf[["survived", "pclass", "age", "sibsp", "parch", "fare"]].isnull().sum())

#%% MissForest

# Assuming titanic_miss is your dataframe with missing values
titanic_miss = titanic.copy(deep=True)

# Create the MissForest imputer
miss_imputer = MissForest(criterion="squared_error", max_features=.8)

# Fit and transform the dataset to impute missing values
titanic_miss[["survived", "pclass", "age", "sibsp", "parch", "fare"]] = miss_imputer.fit_transform(titanic_miss[["survived", "pclass", "age", "sibsp", "parch", "fare"]])

# Check for missing values after imputation
print("Missing values after:", titanic_miss[["survived", "pclass", "age", "sibsp", "parch", "fare"]].isnull().sum())

#%%
# =============================================================================
# Algorithms which can handle missing values
# =============================================================================

# XGBoost: https://xgboost.readthedocs.io/en/latest/python/python_api.html#module-xgboost.sklearn
img = mpimg.imread('xgboost.png')
plt.figure(dpi=300)
imgplot = plt.imshow(img)
plt.gca().set_xticks([])
plt.gca().set_yticks([])
plt.show()

#%% LightGBM: https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html

img = mpimg.imread('lightgbm.png')
plt.figure(dpi=300)
imgplot = plt.imshow(img)
plt.gca().set_xticks([])
plt.gca().set_yticks([])
plt.show()

#%%
"""
# =============================================================================
# Comparison
# =============================================================================
"""

# Load california house dataset
data = pd.concat(fetch_california_housing(return_X_y=True, as_frame=True),axis=1)
print(data.head())

#%% Add random NaNs

df2 = data.copy()
r1 = random.sample(range(len(df2)),36)
r2 = random.sample(range(len(df2)),34)
r3 = random.sample(range(len(df2)),37)
r4 = random.sample(range(len(df2)),30)
df2['AveRooms'] = [val if i not in r1 else np.nan for i, val in enumerate(df2['AveRooms'])]
df2['HouseAge'] = [val if i not in r2 else np.nan for i, val in enumerate(df2['HouseAge'])]
df2['MedHouseVal'] = [val if i not in r3 else np.nan for i, val in enumerate(df2['MedHouseVal'])]
df2['Latitude'] =    [val if i not in r4 else np.nan for i, val in enumerate(df2['Latitude'])]

#%% Fit algorithms and impute data

# Constant Imputation
const_imputer = SimpleImputer(strategy='constant', fill_value=0) # imputing using constant value
df2_const = const_imputer.fit_transform(df2)
df2_const = pd.DataFrame(df2_const, columns = df2.columns).round(1)

# Most frequent Imputation
most_imputer = SimpleImputer(strategy='most_frequent') # strategy can also be mean or median 
df2_most = most_imputer.fit_transform(df2)
df2_most = pd.DataFrame(df2_most, columns = df2.columns).round(1)

# Mean Imputation
mean_imputer = SimpleImputer(strategy='mean') # strategy can also be mean or median 
df2_mean = mean_imputer.fit_transform(df2)
df2_mean = pd.DataFrame(df2_mean, columns = df2.columns).round(1)

# Median Imputation
median_imputer = SimpleImputer(strategy='median') # strategy can also be mean or median 
df2_median = median_imputer.fit_transform(df2)
df2_median = pd.DataFrame(df2_median, columns = df2.columns).round(1)

# Mice Imputation
mice_imputer = IterativeImputer()
df2_mice = mice_imputer.fit_transform(df2)
df2_mice = pd.DataFrame(df2_mice, columns = df2.columns).round(1)

# Mice Forest
# Create kernel
kernel = mf.ImputationKernel(
  data=df2,
  random_state=1343
)
# Run the MICE algorithm for 3 iterations on each of the datasets
kernel.mice(3, verbose=False)
# print(kernel)
df2_mf = kernel.complete_data(dataset=0, inplace=False)

# Miss Forest
miss_imputer = MissForest(criterion="squared_error", max_features=.8, verbose=False) # verbose not working
df2_miss = miss_imputer.fit_transform(df2)
df2_miss = pd.DataFrame(df2_miss, columns = df2.columns).round(1)

# KNN Imputation
knn_imputer = KNNImputer()
df2_knn = knn_imputer.fit_transform(df2)
df2_knn = pd.DataFrame(df2_knn, columns = df2.columns).round(1)

#%% Evaluation

const =  np.sum(np.abs(df2_const[df2.isnull().any(axis=1)] - data[df2.isnull().any(axis=1)]), axis=0)
most =   np.sum(np.abs(df2_most[df2.isnull().any(axis=1)] - data[df2.isnull().any(axis=1)]), axis=0)
mean =   np.sum(np.abs(df2_mean[df2.isnull().any(axis=1)] - data[df2.isnull().any(axis=1)]), axis=0)
median = np.sum(np.abs(df2_median[df2.isnull().any(axis=1)] - data[df2.isnull().any(axis=1)]), axis=0)
mice =   np.sum(np.abs(df2_mice[df2.isnull().any(axis=1)] - data[df2.isnull().any(axis=1)]), axis=0)
mf =     np.sum(np.abs(df2_mf[df2.isnull().any(axis=1)] - data[df2.isnull().any(axis=1)]), axis=0)
miss =   np.sum(np.abs(df2_miss[df2.isnull().any(axis=1)] - data[df2.isnull().any(axis=1)]), axis=0)
knn =    np.sum(np.abs(df2_knn[df2.isnull().any(axis=1)] - data[df2.isnull().any(axis=1)]), axis=0)

# for i in [const, most, mean, median, mice, mf, miss, knn]:
#     print([name for name, value in globals().items() if value is i][0], np.sum(i))

for i in [const, most, mean, median, mice, mf, miss, knn]:
    var_name = [name for name, value in globals().items() if value is i][0]
    print(f"{var_name:<7} {np.sum(i):.2f}")

#%% Plot Comparison

sns.set(style='darkgrid', palette='bright')
for col in ['AveRooms','HouseAge', 'Latitude','MedHouseVal']:
    fig, ax = plt.subplots(dpi=300)
    sns.kdeplot(x = data[col][df2.isnull().any(axis=1)], label= 'Original')
    sns.kdeplot(x = df2_const[col][df2.isnull().any(axis=1)], label = 'Constant')
    sns.kdeplot(x = df2_most[col][df2.isnull().any(axis=1)], label = 'Most')
    sns.kdeplot(x = df2_mean[col][df2.isnull().any(axis=1)], label = 'Mean')
    sns.kdeplot(x = df2_median[col][df2.isnull().any(axis=1)], label = 'Median')
    sns.kdeplot(x = df2_mice[col][df2.isnull().any(axis=1)], label = 'Mice')
    sns.kdeplot(x = df2_mf[col][df2.isnull().any(axis=1)], label = 'Mice Forest')
    sns.kdeplot(x = df2_miss[col][df2.isnull().any(axis=1)], label = 'MissForest')
    sns.kdeplot(x = df2_knn[col][df2.isnull().any(axis=1)], label='KNN')
    ax.legend()
    if col == 'Latitude':
        plt.xlim([25, 50])
    plt.title("All Algorithms Compared")
    plt.show()

#%% Plot Worst

sns.set(style='darkgrid', palette='bright')
for col in ['AveRooms','HouseAge', 'Latitude','MedHouseVal']:
    fig, ax = plt.subplots(dpi=300)
    sns.kdeplot(x = data[col][df2.isnull().any(axis=1)], label= 'Original')
    sns.kdeplot(x = df2_const[col][df2.isnull().any(axis=1)], label = 'Constant')
    sns.kdeplot(x = df2_most[col][df2.isnull().any(axis=1)], label = 'Most')
    sns.kdeplot(x = df2_mean[col][df2.isnull().any(axis=1)], label = 'Mean')
    sns.kdeplot(x = df2_median[col][df2.isnull().any(axis=1)], label = 'Median')
    ax.legend()
    if col == 'Latitude':
        plt.xlim([25, 50])
    plt.title("Worst Performance")
    plt.show()

#%% Plot Best

sns.set(style='darkgrid', palette='bright')
for col in ['AveRooms','HouseAge', 'Latitude','MedHouseVal']:
    fig, ax = plt.subplots(dpi=300)
    sns.kdeplot(x = data[col][df2.isnull().any(axis=1)], label= 'Original')
    sns.kdeplot(x = df2_mice[col][df2.isnull().any(axis=1)], label = 'Mice')
    sns.kdeplot(x = df2_mf[col][df2.isnull().any(axis=1)], label = 'Mice Forest')
    sns.kdeplot(x = df2_miss[col][df2.isnull().any(axis=1)], label = 'MissForest')
    sns.kdeplot(x = df2_knn[col][df2.isnull().any(axis=1)], label='KNN')
    ax.legend()
    if col == 'Latitude':
        plt.xlim([25, 50])
    plt.title("Best Performance")
    plt.show()
