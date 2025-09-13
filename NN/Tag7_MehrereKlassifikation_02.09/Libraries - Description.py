# -*- coding: utf-8 -*-
"""
Created on Tue Mar 25 15:38:30 2025

@author: miroz
"""

# 1. import pandas as pd
# Purpose: Pandas is used for handling and manipulating structured data (tables, CSVs, etc.).

# Why? Helps load, preprocess, and analyze datasets before feeding them into a machine learning model.

# 2. from tensorflow.keras.models import Sequential
# Purpose: This imports the Sequential model, which is a linear stack of layers in TensorFlow's Keras API.

# Why? Used to define and build deep learning models layer by layer.

# 3. from tensorflow.keras.layers import Dense
# Purpose: Imports the Dense layer, which is a fully connected (or "dense") layer in a neural network.

# Why? Used to create neural network layers where each neuron is connected to all neurons in the previous layer.

# 4. from scikeras.wrappers import KerasClassifier
# Purpose: SciKeras provides a wrapper (KerasClassifier) that allows Keras models to be used like Scikit-learn estimators.

# Why? Enables Keras models to work with Scikit-learn's tools like cross-validation and hyperparameter tuning.

# 5. from tensorflow.keras.utils import to_categorical
# Purpose: Converts categorical labels (e.g., classes) into a one-hot encoded format.

# Why? Neural networks often work better with one-hot encoded labels rather than raw class numbers.

# 6. from sklearn.model_selection import KFold
# Purpose: Imports the K-Fold cross-validation technique from Scikit-learn.

# Why? Helps evaluate model performance by splitting the dataset into multiple training/testing sets.

# 7. from sklearn.preprocessing import LabelEncoder
# Purpose: Converts categorical labels into numerical format.

# Why? Many machine learning models (including neural networks) require numeric input instead of text labels.

# 8. import numpy as np
# Purpose: NumPy is used for numerical computing and handling arrays efficiently.

# Why? TensorFlow and Scikit-learn models expect NumPy arrays as input.

# 9. from sklearn.metrics import accuracy_score
# Purpose: Imports the accuracy score metric from Scikit-learn.

# Why? Used to measure how well the model's predictions match the actual labels.

# Summary of Their Roles
# Library	Purpose
# pandas	Load and preprocess structured data
# tensorflow.keras.models.Sequential	Define deep learning models
# tensorflow.keras.layers.Dense	Create fully connected neural network layers
# scikeras.wrappers.KerasClassifier	Use Keras models with Scikit-learn
# tensorflow.keras.utils.to_categorical	Convert categorical labels to one-hot encoding
# sklearn.model_selection.KFold	Perform cross-validation
# sklearn.preprocessing.LabelEncoder	Convert categorical labels to numeric values
# numpy	Handle numerical arrays efficiently
# sklearn.metrics.accuracy_score	Measure model accuracy
# Let me know if you need further clarification! 🚀


2/2








