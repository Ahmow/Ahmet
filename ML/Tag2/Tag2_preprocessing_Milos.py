# -*- coding: utf-8 -*-
"""
Created on Fri Nov 15 08:18:19 2024

@author: milos
"""

# Feature scaling and encoding

#%%

"""
Exercise 1: Robust Scaling and Skewness Correction
Task:
    Load the California Housing dataset.
    Apply log transformation or Box-Cox transformation to correct skewed features.
    Use RobustScaler to scale features, which minimizes the effect of outliers.
    Compare the distribution of the original and scaled features using box plots and histograms.
"""

# Load the California Housing dataset
from sklearn.datasets import fetch_california_housing
import pandas as pd
import numpy as np
from scipy.stats import boxcox
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split


data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
target = data.target



#%%

"""
Exercise 3: Feature Scaling for Tree-based Models vs Linear Models
Task:
    Choose a dataset with a mixture of categorical and continuous features (e.g., Titanic dataset).
    Preprocess the data:
        Apply StandardScaler to continuous features.
        Use OneHotEncoding or OrdinalEncoding for categorical features.
    Train two models: Logistic Regression (a linear model) and Random Forest (a tree-based model).
"""

import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = sns.load_dataset('titanic').dropna()  # For simplicity, dropping NaN values
target = df['survived']
df = df.drop(columns=['survived'])





#%%
"""
Exercise 4: Feature Scaling and Polynomial Feature Transformation
Task:
    Use a regression dataset (e.g., Boston Housing or Energy Efficiency Dataset) and select several continuous features.
    Scale the features using MinMaxScaler and StandardScaler.
    Create polynomial features (up to degree 3) using PolynomialFeatures.
    Apply scaling both before and after polynomial feature generation.
    Train a Ridge Regression or Lasso Regression model and compare the performance with and without scaling, observing the difference in the behavior of polynomial terms after scaling.
"""

from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

# Load dataset
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
target = data.target



#%%
"""
Exercise 5: Encoding Techniques for High Cardinality Categorical Features
Task:
    Choose a dataset with at least one categorical feature having high cardinality (e.g., customer behavior dataset, e-commerce data).
    Apply different encoding techniques to handle high cardinality:
        Hashing Encoding
        Frequency Encoding
        Mean Target Encoding
"""

import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

df = pd.DataFrame({
    'user_id': ['A1', 'A2', 'A3', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6'],
    'city': ['New York', 'Los Angeles', 'San Francisco', 'New York', 'Los Angeles', 'San Diego', 'San Diego', 'San Jose', 'San Francisco'],
    'purchase': [100, 200, 150, 300, 400, 500, 100, 200, 250]
})
target = [0, 1, 1, 0, 1, 0, 1, 1, 0]




