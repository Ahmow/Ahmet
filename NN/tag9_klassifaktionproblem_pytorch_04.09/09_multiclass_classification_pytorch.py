#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 11 09:01:10 2022

@author: d

Source: https://medium.com/@sachith.prasanna90/simple-neural-network-for-classification-problem-with-pytorch-9ace5f98cdc9
"""

#%% Load libraries

import matplotlib.pyplot as plt
import seaborn as sns
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

#%% Load data

df = sns.load_dataset("penguins")
print(df.info())

#%% Preprocessing

column_list = ['species','island','sex']

for column in column_list:
    le = LabelEncoder()
    df[column + '_category'] = le.fit_transform(df[column])

df.dropna(inplace=True)

#%% First plot

colormap = {'Adelie':"red", 'Chinstrap':"blue", 'Gentoo':"green"}
markers = [plt.Line2D([0,0],[0,0],color=color,marker='o',linestyle='') \
           for color in colormap.values()]

plt.figure(figsize=(7, 5), dpi=300)
plt.scatter(df['bill_length_mm'], 
            df['flipper_length_mm'],
            c=df['species'].map(colormap))
plt.title("Penguins Visualization")
plt.xlabel('Bill Length(mm)')
plt.ylabel('Flipper Length(mm)')
plt.legend(markers, colormap.keys(), numpoints=1) # loc="best"
plt.tight_layout()
plt.show()

#%% X-y-split

X = df.iloc[:, [2,3,4,5,8,9]].values  # Input values.
y = df.iloc[:, 7].values              # Output values (species categories)

#%% Train-test-split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
    )

#%% Standardization

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#%% Conversion to tensors

X_train = torch.FloatTensor(X_train_scaled)
X_test = torch.FloatTensor(X_test_scaled)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

#%% Definition of NN-class

class NeuralNet(torch.nn.Module):
    
    def __init__(self, in_features=6, out_features=3):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_features=in_features,
                                   out_features=120)
        self.fc2 = torch.nn.Linear(in_features=120,
                                   out_features=84)
        self.fc3 = torch.nn.Linear(in_features=84,
                                   out_features=out_features)
        
    def forward(self, X):
        X = torch.nn.functional.relu(self.fc1(X))
        X = torch.nn.functional.relu(self.fc2(X))
        return self.fc3(X)

#%% Creation of class instance

model = NeuralNet()

#%% Hyperparameters

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

#%% Training

epochs = 50
losses = []

for i in range(epochs):
    i += 1
    
    y_pred = model(X_train)
    
    loss = criterion(y_pred, y_train)
    
    losses.append(loss)
    
    if i % 10 == 0:
        print(f'epoch: {i} -> loss: {loss}')
        
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

#%% Plot learning curve

plt.figure(figsize=(7, 5), dpi=300)
plt.plot([loss.detach().numpy() for loss in losses])
plt.title('Loss Curve')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()

#%% Validation

with torch.no_grad(): # no_grad() -> kein Lernvorgang
    
    y_pred = model(X_test)
    preds = torch.max(y_pred, dim=1)[1]
    correct = (preds == y_test).sum()
    
print(f'{correct} out of {y_test.shape[0]} are correct : {correct.item() / y_test.shape[0] * 100}%')

#%% Validation Version II

with torch.no_grad():
    
    correct = 0
    
    for i, X in enumerate(X_test):
        
        y_pred = model(X)
        
        if y_pred.argmax().item() == y_test[i]:
            correct += 1
            
print(f'{correct} out of {y_test.shape[0]} are correct : {correct / y_test.shape[0] * 100}%')

#%% Prediction

labels = ['Adelie', 'Chinstrap', 'Gentoo']

@torch.no_grad()
def predict_unknown(X_unknown):
    
    y_pred = model(X_unknown)
    print(labels[y_pred.argmax()])
    
unknown_penguin = [[35, 18, 180, 3100, 1, 0]]
unknown_penguin_scaled = scaler.transform(unknown_penguin)
unknown_penguin_tensor = torch.tensor(unknown_penguin_scaled, dtype=torch.float32)

predict_unknown(unknown_penguin_tensor)

#%% Plot unknown

plt.figure(figsize=(7, 5), dpi=300)
plt.scatter(df['bill_length_mm'].values, 
            df['flipper_length_mm'].values,
            c=df['species_category'].values)
plt.colorbar(ticks=[0, 1, 2], 
             format=plt.FuncFormatter(lambda i, *args: labels[i]))
plt.scatter(unknown_penguin[0][0], unknown_penguin[0][2],
            c="red")
plt.arrow(x=unknown_penguin[0][0]+1, y=unknown_penguin[0][2]-2, dx=-.75, dy=1.4, \
          width=.04, facecolor='red', edgecolor='none')
plt.annotate("Unknown Penguin", xy = (32.5, 175), \
             c="red", size=13, fontweight='bold')
plt.xlabel('Bill Length(mm)')
plt.ylabel('Flipper Length(mm)')
plt.tight_layout()
plt.title("Penguins")
plt.show()
