# -*- coding: utf-8 -*-
"""
Created on Fri Nov 22 15:03:26 2024

@author: milos
"""

# Multiclass classification on Wine dataset with Pytorch

#%% Import Classes and Functions

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

#%% Reading in the dataset

# Load wine dataset directly if from UCI repository
wine_url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data'

# Names of columns based on the dataset's description
column_names = ['Class', 'Alcohol', 'Malic_acid', 'Ash', 'Alcalinity_of_ash',
                'Magnesium', 'Total_phenols', 'Flavanoids', 'Nonflavanoid_phenols',
                'Proanthocyanins', 'Color_intensity', 'Hue', 'OD280/OD315_of_diluted_wines', 'Proline']

# Reading the data directly into a DataFrame
dataset = pd.read_csv(wine_url, header=None, names=column_names)

#%% Examine dataset

dataset.info() # float64 or int64
dataset.shape
dataset.describe()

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
        print ("Your selected dataframe has " + str(df.shape[1]) + " columns.\n"      
            "There are " + str(mis_val_table_ren_columns.shape[0]) +
              " columns that have missing values.")
        
        # Return the dataframe with missing information
        return mis_val_table_ren_columns
    
missing_values_table(dataset)

#%% Plot

fig, ax = plt.subplots(figsize=(12, 9))

# Boxplot for the original dataset
sns.boxplot(x='variable', y='value', hue='variable', data=pd.melt(dataset[dataset.columns]), ax=ax)
ax.set_title('Original')
ax.set_xlabel('')
ax.set_ylabel('')

plt.tight_layout()
plt.show()

#%% Prepare data - encoding target

# Split X and y
X = dataset.drop('Class', axis=1)  # Features
y = dataset['Class']  # Target
np.unique(y)

# Initialize LabelEncoder
label_encoder = LabelEncoder()
# Fit and transform the target variable (Segmentation) to encode the labels
y = label_encoder.fit_transform(y)

#%% Split data 

# train-test-validation split
X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(X, y, train_size=0.7, shuffle=True)
X_val_raw, X_test_raw, y_val, y_test = train_test_split(X_temp_raw, y_temp, train_size=0.5, shuffle=True)

scaler = StandardScaler()
scaler.fit(X_train_raw)
X_train = scaler.transform(X_train_raw)
X_val = scaler.transform(X_val_raw)
X_test = scaler.transform(X_test_raw)

X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)
X_val = torch.FloatTensor(X_val)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)
y_val = torch.LongTensor(y_val)

#%% Define the neural network model
 
class BaselineModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(BaselineModel, self).__init__()
        # Define layers
        self.fc1 = nn.Linear(input_dim, 32)
        self.dropout1 = nn.Dropout(0.35)
        self.fc2 = nn.Linear(32, 16)
        self.dropout2 = nn.Dropout(0.25)
        self.fc3 = nn.Linear(16, output_dim)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x

# Define the training function
def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=200):
    train_losses, val_losses, val_accuracies = [], [], []
    
    for epoch in range(epochs):
        model.train()  # Set model to training mode
        running_loss = 0.0
        
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_losses.append(running_loss / len(train_loader))
        
        # Validation phase
        model.eval()  # Set model to evaluation mode
        val_loss, correct, total = 0.0, 0, 0
        
        with torch.no_grad():
            for X_val_batch, y_val_batch in val_loader:
                val_outputs = model(X_val_batch)
                loss = criterion(val_outputs, y_val_batch)
                val_loss += loss.item()
                
                # Calculate accuracy
                _, predicted = torch.max(val_outputs, 1)
                total += y_val_batch.size(0)
                correct += (predicted == y_val_batch).sum().item()

        val_losses.append(val_loss / len(val_loader))
        val_accuracies.append(correct / total)

        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}, Val Acc: {val_accuracies[-1]:.4f}")
    
    return train_losses, val_losses, val_accuracies

# Create data loaders
batch_size = 5
train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
val_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)

# Initialize the model, loss function, and optimizer
input_dim = X.shape[1]  # Number of features
output_dim = 3  # Number of classes for multiclass classification

model = BaselineModel(input_dim, output_dim)
criterion = nn.CrossEntropyLoss()  # For multiclass classification
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train the model
epochs = 300
train_losses, val_losses, val_accuracies = train_model(model, train_loader, val_loader, criterion, optimizer, epochs=epochs)

# After training, calculate mean loss and accuracy
final_train_loss = train_losses[-1]
final_val_loss = val_losses[-1]
final_val_accuracy = val_accuracies[-1]

print(f"Final Training Loss: {final_train_loss:.4f}")
print(f"Final Validation Loss: {final_val_loss:.4f}")
print(f"Final Validation Accuracy: {final_val_accuracy:.4f}")

# Plot training and validation loss
epochs_range = range(epochs)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, train_losses, label='Training Loss')
plt.plot(epochs_range, val_losses, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()

# Plot validation accuracy
plt.subplot(1, 2, 2)
plt.plot(epochs_range, val_accuracies, label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Validation Accuracy')
plt.legend()

plt.tight_layout()
plt.show()

# Final Training Loss: 0.0012
# Final Validation Loss: 0.0000
# Final Validation Accuracy: 1.0000

#%% Evaluate the model on the test data

def evaluate_test_data(model, test_loader, criterion):
    model.eval()  # Set model to evaluation mode
    test_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for X_test_batch, y_test_batch in test_loader:
            outputs = model(X_test_batch)
            loss = criterion(outputs, y_test_batch)
            test_loss += loss.item()

            # Calculate accuracy
            _, predicted = torch.max(outputs, 1)
            total += y_test_batch.size(0)
            correct += (predicted == y_test_batch).sum().item()

    avg_test_loss = test_loss / len(test_loader)
    test_accuracy = correct / total
    return avg_test_loss, test_accuracy

# Evaluate on test data
test_loss, test_accuracy = evaluate_test_data(model, test_loader, criterion)

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

# Test Loss: 0.7786
# Test Accuracy: 0.9259