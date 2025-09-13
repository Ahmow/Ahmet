# -*- coding: utf-8 -*-
"""
Created on Mon Mar 24 15:16:54 2025

@author: miroz
"""

# %%


# Run the cleaning
# Code in the Book did not work
# RUN!


#           Added what was cleaned and comparison of original and cleaned sets


import pandas as pd
import numpy as np

# Step 1: Load the dataset from the given file path, specifying semicolon delimiter
file_path = r"C:\Users\miroz\OneDrive\Documents\Miro\Miro\Python\Neural Networks\NN Presentations\NN - Iris\iris  - raw Data.csv"
df = pd.read_csv(file_path, sep=';')

# Step 2: Print the first few rows and inspect the dataset
print("Original DataFrame:")
print(df.head())



# Step 3: Replace 'N/A', 'NaN', 'NULL', empty strings (""), or any other suspicious values with actual NaN
df.replace(['N/A', 'NaN', 'NULL', 'none', 'None', ''], np.nan, inplace=True)

# Step 4: Identify rows with missing values (before dropping)
rows_with_missing = df[df.isnull().any(axis=1)]

# Print rows with missing data
print("\nRows with Missing Data (before cleaning):")
print(rows_with_missing)

# Step 5: Remove rows with missing values
df_cleaned = df.dropna()

# Step 6: Print the first few rows of the cleaned dataset
print("\nCleaned DataFrame (Rows with N/A removed):")
print(df_cleaned.head())

# Step 7: Compare the number of rows in original and cleaned dataset
original_row_count = df.shape[0]
cleaned_row_count = df_cleaned.shape[0]
removed_row_count = original_row_count - cleaned_row_count

print(f"\nOriginal DataFrame row count: {original_row_count}")
print(f"Cleaned DataFrame row count: {cleaned_row_count}")
print(f"Number of rows removed: {removed_row_count}")

# Step 8: Optionally, save the cleaned data to a new CSV file
cleaned_file_path = r"C:\Users\miroz\OneDrive\Documents\Miro\Miro\Python\Neural Networks\NN Presentations\NN - Iris\iris_cleaned.csv"
df_cleaned.to_csv(cleaned_file_path, index=False)
print(f"\nCleaned data saved to: {cleaned_file_path}")













# %%



# Code in the Book did not work
# RUN!
# Timer

           # Was werden wir lernen:
# How to load data and make it available to Keras
# How to prepare multi-class classification data for modeling using one-hot encoding
# How to use Keras neural network models with scikit-learn
# How to define a neural network using Keras for multi-class classification
# How to evaluate a Keras neural network model using scikit-learn with k-fold cross validation

import time
import threading  # For running a live timer
import sys  # For flushing output - in this case for "live timer"
import pandas as pd  # For handling the dataset
import numpy as np  # For numerical operations
from tensorflow.keras.models import Sequential  # For building the neural network
from tensorflow.keras.layers import Dense, Input  # Neural network layers
from tensorflow.keras.utils import to_categorical  # Converts labels to one-hot encoding
from sklearn.preprocessing import LabelEncoder  # For encoding categorical labels # Converts labels to one-hot encoding
from sklearn.model_selection import KFold  # For K-Fold cross-validation
#from sklearn.preprocessing import LabelEncoder  # For encoding categorical labels
from sklearn.metrics import accuracy_score  # To evaluate the model's performance
import tensorflow as tf  # Import TensorFlow

# Suppress TensorFlow logging messages (including the oneDNN messages)
tf.get_logger().setLevel('ERROR')

# Global flag to stop the timer when processing is complete
running = True  # Ensure timer runs properly

def show_timer():
    start_time = time.time()
    while running:
        elapsed_time = time.time() - start_time
        # Clear the previous line and print the updated elapsed time
        print(f"\rElapsed time: {elapsed_time:.2f} seconds", end="")
        sys.stdout.flush()  # Ensure print updates immediately
        time.sleep(1)  # Updates the timer every second

# Start the live timer in a separate thread
timer_thread = threading.Thread(target=show_timer, daemon=True)  # Daemon to ensure it stops with main thread
timer_thread.start()

# Step 1: Load the dataset
data_path = r"C:\Users\miroz\OneDrive\Documents\Miro\Miro\Python\Neural Networks\NN Presentations\NN - Iris\iris_cleaned.csv"
data = pd.read_csv(data_path, header=0)  # Load dataset with column headers

# Step 2: Preprocess the data
X = data.iloc[:, 0:4].values  # Extract feature columns (sepal & petal measurements)
X = X.astype(float)  # Convert all values to float to avoid dtype issues
Y = data.iloc[:, 4].values  # Extract class labels (species)

# Encode the target labels (converting categorical species names into numbers)
encoder = LabelEncoder()
Y_encoded = encoder.fit_transform(Y)
Y_onehot = to_categorical(Y_encoded)  # Convert encoded labels to one-hot vectors

# Step 3: Define a function to build the neural network model
def create_model():
    model = Sequential([
        Input(shape=(4,)),  # Input layer with 4 features
        Dense(10, activation='relu'),  # Hidden layer with 10 neurons, ReLU activation
        Dense(3, activation='softmax')  # Output layer with 3 neurons (one per class), softmax for classification
    ])
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])  # Compile the model
    return model

# Create an initial model and store its weights to reset later
base_model = create_model()
initial_weights = base_model.get_weights()

# Step 4: Perform K-Fold Cross-Validation
kfold = KFold(n_splits=10, shuffle=True, random_state=42)  # Split dataset into 10 folds
accuracies = []  # Store accuracy for each fold

for fold, (train_idx, test_idx) in enumerate(kfold.split(X), 1):
    # Split the data into training and testing sets for the current fold
    X_train, X_test = X[train_idx], X[test_idx]
    Y_train, Y_test = Y_onehot[train_idx], Y_onehot[test_idx]

    # Reset the model instead of creating a new one
    base_model.set_weights(initial_weights)

    # Train the model
    base_model.fit(X_train, Y_train, epochs=200, batch_size=5, verbose=0)

    # Make predictions on the test set
    Y_pred = base_model.predict(X_test, verbose=0)
    Y_pred_classes = np.argmax(Y_pred, axis=1)  # Convert probability outputs to class labels
    Y_test_classes = np.argmax(Y_test, axis=1)  # Convert one-hot labels to class labels

    # Calculate accuracy for the current fold
    accuracy = accuracy_score(Y_test_classes, Y_pred_classes)
    accuracies.append(accuracy)

    # Print intermediate accuracy after each fold
    print(f"Fold {fold} - Accuracy: {accuracy * 100:.2f}%")
    sys.stdout.flush()  # Ensure output is flushed after each print

# Stop the timer after training is complete
running = False

# Wait for the timer thread to finish before printing final results
timer_thread.join()

# Print final accuracy results with mean and standard deviation
print(f"\nFinal Accuracy: {np.mean(accuracies) * 100:.2f}% (+/- {np.std(accuracies) * 100:.2f}%)")
