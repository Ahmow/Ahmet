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

# Check skewness
skewness = df.skew().sort_values(ascending=False)
print(skewness)
# AveOccup, AveBedrms, AveRooms, Population, Medinc - high positive skew

# Apply log transformation on features with high skewness (absolute skewness > 1)
skewed_features = skewness[abs(skewness) > 1].index

# Log transform positively skewed features
for feature in skewed_features:
    df[feature] = np.log1p(df[feature])  # log(1 + x) to avoid issues with zero values
    
# Scale using RobustScaler
scaler = RobustScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)

# Visualize 
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

df[['AveOccup', 'AveBedrms', 'Population', 'MedInc', 'AveRooms']].boxplot(ax=axes[0], rot=90)
axes[0].set_title('Before Scaling')

df_scaled[['AveOccup', 'AveBedrms', 'Population', 'MedInc', 'AveRooms']].boxplot(ax=axes[1], rot=90)
axes[1].set_title('After Robust Scaling')

plt.show()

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


# Apply OneHotEncoding to categorical features
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), ['age', 'fare']),
    ('cat', OneHotEncoder(), ['sex', 'embarked', 'class']),
])

df_preprocessed = preprocessor.fit_transform(df)


# Split data
X_train, X_test, y_train, y_test = train_test_split(df_preprocessed, target, test_size=0.3, random_state=42)

# Logistic Regression
log_model = LogisticRegression()
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_log))

# Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))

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

# First scale then polynomial
scaler = MinMaxScaler()
df_scaled = scaler.fit_transform(df)

# Polynomial
poly = PolynomialFeatures(degree=3)
df_poly = poly.fit_transform(df_scaled)

# Ridge Regression
X_train, X_test, y_train, y_test = train_test_split(df_poly, target, test_size=0.3, random_state=42)

ridge_model = Ridge()
ridge_model.fit(X_train, y_train)
y_pred = ridge_model.predict(X_test)
print("RMSE after MinMax scaling and polynomial transformation:", np.sqrt(mean_squared_error(y_test, y_pred)))

# First polynomial then scale  
poly = PolynomialFeatures(degree=3)
df_poly = poly.fit_transform(df)

scaler = MinMaxScaler()
df_scaled = scaler.fit_transform(df_poly)

# Ridge Regression
X_train, X_test, y_train, y_test = train_test_split(df_scaled, target, test_size=0.3, random_state=42)

ridge_model = Ridge()
ridge_model.fit(X_train, y_train)
y_pred = ridge_model.predict(X_test)
print("RMSE after polynomial transformation and MinMax scaling:", np.sqrt(mean_squared_error(y_test, y_pred)))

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


# HashingVectorizer
# Create the HashingVectorizer - each city name will be represented as a vector of 10 features.
hasher = HashingVectorizer(n_features=5, norm=None, binary=True)

# Convert the 'city' column to a list of strings
df_hashed = hasher.transform(df['city'].astype(str))

# Convert the result back into a DataFrame
df_hashed = pd.DataFrame(df_hashed.toarray())


# Frequency Encoding
df['city_freq'] = df['city'].map(df['city'].value_counts())


# Mean Target Encoding:
city_means = df.groupby('city')['purchase'].mean()
df['city_mean_target'] = df['city'].map(city_means)

