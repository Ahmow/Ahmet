# -*- coding: utf-8 -*-
"""
Created on Thu Sep 23 11:54:38 2021

@author: admin
"""

#%%

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets

#%%

class Perceptron():

    def __init__(self, epochs, lr):
        self.epochs = epochs
        self.w = []
        self.lr = lr    
        
    def train(self, X, y):
      
        N, dim = X.shape #
        # Initialisiere Modell mit zufälligen Gewichten. Wegen Bias dim+1
        self.w = np.random.uniform(-1, 1, (dim+1,1))
        # Training
        totalerrors = 0.0
        for epoch in range(self.epochs):
            error=0
            for i, x_j in enumerate(X):
                y_j=y[i]
                y_hat = self.predict(x_j)
                # Prüfung auf Fehler
                if y_hat != y_j:
                    error += 1
                    totalerrors += 1
                    x_j=np.append(1,x_j)
                    self.w += (self.lr * (y_j - y_hat) * x_j).reshape((dim+1,1))
            if error==0:
                break
        print("Number of errors during training: ", totalerrors)

    # Aktivierungsfunktion bzw. hier Unit Step. 
    def activation(self, signal):
        return 1.0 if (signal>0) else 0

    def predict(self, x_j):
        # Bias wird als "input feature" betrachtet. 
        # Gewichtung verschiebt Threshold der Unit Step Funktion
        x_j = np.append(1,x_j)
        input_signal = np.dot(self.w.T, x_j)
        output_signal = self.activation(input_signal)
        return output_signal    
    
    def test(self, X, y):
        y_pred = np.array([self.predict(x_j) for x_j in X])
        acc = sum(1 for y_p, y_j in zip(y_pred, y) if y_p == y_j) / y.shape[0]
        print("Test Acc: ", acc)
    
    def get_decision_boundary(self,X):
        # Die Grenze ist bei w.X = 0, also
        # w0x0 + w1x1 + w2x2 = 0 mit x0=1
        # w0 + w1x1 + w2x2 = 0, Vergleich mit Geradengleichung y=mx+c
        # x2 = -w1/w2*x1 - w0/w2
        xy=np.zeros((2,2))
        xrange=[min(X[:,0])-max(X[:,0]), 2*max(X[:,0])]                        
        xy[:,0]=[min(X[:,0])-max(X[:,0]), 2*max(X[:,0])]#np.linspace(xrange[0],xrange[1],2)                         
        xy[:,1]=-self.w[1]/self.w[2]*xy[:,0]-self.w[0]/self.w[2]
        return xy

#%%

lr = 0.1
epochs = int(1e3)

X, y = datasets.make_blobs(n_samples=150,n_features=2,
                           centers=2,cluster_std=2.35,
                           random_state=2)

p = Perceptron(epochs=epochs, lr=lr)
p.train(X, y)
p.test(X, y)
xy = p.get_decision_boundary(X)
plt.figure(figsize=(6,4), dpi=300)
plt.plot(xy[:,0],xy[:,1])
plt.gca().set_title("Linear Classifier")
plt.scatter(X[:,0],X[:,1],facecolor=["k" if i==1 else "w" for i in y],edgecolor="k")
plt.gca().set_xlabel("$x_1$")
plt.gca().set_ylabel("$x_2$")

#%%

def get_nor():
    X = np.array([[0,0], [1,0], [0,1], [1,1]])
    y = np.array([1, 0, 0, 0])
    return X, y

def get_or():
    X = np.array([[0,0], [1,0], [0,1], [1,1]])
    y = np.array([0, 1, 1, 1])
    return X, y

def get_and():
    X = np.array([[0,0], [1,0], [0,1], [1,1]])
    y = np.array([0, 0, 0, 1])
    return X, y

def get_xor():
    X = np.array([[0,0], [1,0], [0,1], [1,1]])
    y = np.array([0, 1, 1, 0])
    return X, y

#%%

fig, axs = plt.subplots(2,2,figsize=(6,6),dpi=300)
bool_input=[get_nor(),get_or(),get_and(),get_xor()]
bool_titles=["nor","or","and","xor"]

lr = 0.2
epochs = int(1e3)

for i, ax in enumerate(axs.flatten()):
    X,y=bool_input[i]
    ax.set_title(bool_titles[i])
    p = Perceptron(epochs=epochs, lr=lr)
    p.train(X,y)
    p.test(X, y)
    xy=p.get_decision_boundary(X)
    ax.scatter(X[:,0],X[:,1],facecolor=["k" if i==1 else "w" for i in y],edgecolor="k")
    ax.plot(xy[:,0],xy[:,1])
    ax.axis([-0.4,1.4,-0.4,1.4])
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    
plt.tight_layout()
plt.show()
