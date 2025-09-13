# -*- coding: utf-8 -*-
"""
Created on Tue Nov 26 11:13:07 2024

@author: milos
"""

import copy
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tqdm
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler

# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")  # Will print 'cuda' if using GPU, otherwise 'cpu'

#%% Read data
data = fetch_california_housing()
X, y = data.data, data.target

# Median house value for California districts. 
# Each data sample is a census block group. 
# The target variable is the median house value in USD 100,000 in 1990 and there are 8 input features:

    # MedInc: median income in block group
    # HouseAge: median house age in block group
    # AveRooms: average number of rooms per household
    # AveBedrms: average number of bedrooms per household
    # Population: block group population
    # AveOccup: average number of household members
    # Latitude: block group centroid latitude
    # Longitude: block group centroid longitude


#%% Prepare data

# train-test-validation split
X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(X, y, train_size=0.7, shuffle=True)
X_val_raw, X_test_raw, y_val, y_test = train_test_split(X_temp_raw, y_temp, train_size=0.5, shuffle=True)

# Standardizing data
scaler = StandardScaler()
scaler.fit(X_train_raw)
X_train = scaler.transform(X_train_raw)
X_val = scaler.transform(X_val_raw)
X_test = scaler.transform(X_test_raw)
"""
Standard scaler is applied after train-test split. 
The StandardScaler above is fitted on the training set but applied on both the training and test set. 
You must not apply the standard scaler to all data because nothing from the test set should be hinted to the model. 
Otherwise you are introducing data leakage.
"""

# Convert to 2D PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1).to(device)
X_val = torch.tensor(X_val, dtype=torch.float32).to(device)
y_val = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1).to(device)
X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1).to(device)

#%% Define the model 

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.fc1 = nn.Linear(8, 24)
        self.fc2 = nn.Linear(24, 12)
        self.fc3 = nn.Linear(12, 6)
        self.fc4 = nn.Linear(6, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x)) 
        x = torch.relu(self.fc2(x))  
        x = torch.relu(self.fc3(x)) 
        x = self.fc4(x)  # No activation for the output layer
        return x
    
model = MyModel().to(device)  # Move the model to GPU if available

# Loss function: MAPE (Mean Absolute Percentage Error)
def loss_fn(output, target):
    return torch.mean(torch.abs((target - output) / target))

# Optimizer with L2 Regularization (weight decay)
optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-5)  # Add L2 regularization

n_epochs = 100   # Number of epochs to run
batch_size = 10  # Size of each batch
batch_start = torch.arange(0, len(X_train), batch_size)

# Hold the best model (based on validation performance)
best_val_mape = np.inf
best_weights = None
train_history = []
val_history = []

# Early stopping parameters
patience = 10  # How many epochs to wait before stopping when validation loss doesn't improve
early_stop_counter = 0

for epoch in range(n_epochs):
    model.train()
    with tqdm.tqdm(batch_start, unit="batch", mininterval=0, disable=False) as bar:
        bar.set_description(f"Epoch {epoch}")
        for start in bar:
            # Take a batch
            X_batch = X_train[start:start + batch_size]
            y_batch = y_train[start:start + batch_size]
            
            # Forward pass
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Print progress
            bar.set_postfix(mape=float(loss))

    # Evaluate accuracy at the end of each epoch (on validation set)
    model.eval()
    with torch.no_grad():
        y_val_pred = model(X_val)
        val_mape = float(loss_fn(y_val_pred, y_val).item())
        val_history.append(val_mape)
        
        if val_mape < best_val_mape:
            best_val_mape = val_mape
            best_weights = copy.deepcopy(model.state_dict())
            early_stop_counter = 0  # Reset counter if validation improves
        else:
            early_stop_counter += 1

    # Append train loss for the current epoch
    train_history.append(loss.item())

    # Early stopping condition
    if early_stop_counter >= patience:
        print(f"Early stopping at epoch {epoch}")
        break

# Restore best weights (based on validation performance)
model.load_state_dict(best_weights)
print("Best Validation MAPE: %.2f" % best_val_mape)

# Plot training and validation loss history
plt.plot(train_history, label='Train MAPE')
plt.plot(val_history, label='Validation MAPE')
plt.xlabel('Epoch')
plt.ylabel('MAPE')
plt.legend()
plt.show()

# Evaluate on the test set
model.eval()
with torch.no_grad():
    y_test_pred = model(X_test)
    test_mape = loss_fn(y_test_pred, y_test).item()
    print("Test MAPE: %.2f" % test_mape)

# Test out inference with 5 samples
with torch.no_grad():
    for i in range(5):
        X_sample = X_test_raw[i:i + 1]
        X_sample = scaler.transform(X_sample)
        X_sample = torch.tensor(X_sample, dtype=torch.float32).to(device)
        y_pred = model(X_sample)
        print(f"{X_test_raw[i]} -> {y_pred[0].cpu().numpy()} (expected {y_test[i].cpu().numpy()})")

# Train MAPE: 0.18
# Best Validation MAPE: 0.18
# Test MAPE: 0.18
# Train and validation loss similar!