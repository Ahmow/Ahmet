#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 27 10:11:24 2022

@author: d

Sources:
    https://maviccprp.github.io/a-perceptron-in-just-a-few-lines-of-python-code/
    https://www.youtube.com/watch?v=vMh0zPT0tLI&ab_channel=StatQuestwithJoshStarmer
    https://de.wikipedia.org/wiki/Perzeptron
    https://de.wikipedia.org/wiki/Skalarprodukt
    https://neuromant.de/2018/12/16/Tutorial_Das-Perzeptron-Teil-3/
"""

# =============================================================================
# Bibiotheken
# =============================================================================

import numpy as np
from matplotlib import pyplot as plt

# =============================================================================
# Beschreibende Variablen (2 Dimensionen + Bias)
# =============================================================================

X = np.array([
    [-2, 4, -1],
    [ 4, 1, -1],
    [ 1, 6, -1],
    [ 2, 4, -1],
    [ 6, 2, -1],
])

# =============================================================================
# Zielvariable (Kategorien -1 und 1 für vereinfachtes Gewichtsupdate)
# =============================================================================

y = np.array([-1,-1,1,1,1])

# =============================================================================
# Perzeptron-Funktion
# =============================================================================

def perceptron_sgd(X, Y):
    w = np.zeros(len(X[0]))
    eta = 1
    epochs = 20
    update = False
    
    for t in range(epochs):
        print("=============== Neue Epoche ===============")
        for i, x in enumerate(X):
            # if update == False: #!!!
            #     print(f"Gewicht w: {w}") #!!!
            # print(f"Skalarprodukt: {np.dot(X[i], w)}") #!!!
            y_pred = np.dot(X[i], w)
            if np.dot(y_pred, Y[i]) <= 0: # ist True, wenn die Vektoren y_pred und Y[i] nicht in die gleiche Richtung zeigen, also eine Fehlklassifikation vorliegt
                # print(f"##### Fehler bei X[{i}], w = {w}, Y[{i}] = {Y[i]} #####") #!!!
                w = w + eta*X[i]*Y[i]
                # print(f"##### Neues Gewicht: {w}") #!!!
                update = True
            else:
                update = False
            
            _, ax = plt.subplots(dpi=300)
            for d, sample in enumerate(X):
                # Plot the negative samples
                if d < 2:
                    ax.scatter(sample[0], sample[1], s=120, marker='_', c="r", linewidths=2)
                # Plot the positive samples
                else:
                    ax.scatter(sample[0], sample[1], s=120, marker='+', c="blue", linewidths=2)
            
            # Print the hyperplane calculated by perceptron_sgd()
            x2 = [w[0],w[1],-w[1],w[0]]
            x3 = [w[0],w[1],w[1],-w[0]]

            x2x3 = np.array([x2,x3])
            X_,Y_,U_,V_ = zip(*x2x3)
            ax = plt.gca()
            ax.set_title(f"Epoch {t}")
            ax.quiver(X_,Y_,U_,V_, scale=1, color='blue')
            plt.show()
            
        # input("Weiter?") #!!!
            
    return w

w = perceptron_sgd(X,y)

print(f"Finales Gewicht: {w}")

#%% Plot Data

_, ax = plt.subplots(dpi=300)
for d, sample in enumerate(X):
    # Plot the negative samples
    if d < 2:
        ax.scatter(sample[0], sample[1], s=120, marker='_', c="r", linewidths=2)
    # Plot the positive samples
    else:
        ax.scatter(sample[0], sample[1], s=120, marker='+', c="blue", linewidths=2)

# Print a possible hyperplane, that is seperating the two classes.
ax.plot([-2,6],[6,0.5])
ax.annotate("gesuchte Gerade",
            xy=(w[0],w[1]),  xycoords='data',
            xytext=(0.3, 0.15), textcoords='axes fraction',
            arrowprops=dict(facecolor='black', shrink=0.05),
            horizontalalignment='right', verticalalignment='top')

#%% Plot Learning Curve

def perceptron_sgd_plot(X, Y):
    '''
    train perceptron and plot the total loss in each epoch.
    
    :param X: data samples
    :param Y: data labels
    :return: weight vector as a numpy array
    '''
    w = np.zeros(len(X[0]))
    eta = 1
    n = 30
    errors = []

    for t in range(n):
        total_error = 0
        for i, x in enumerate(X):
            if (np.dot(X[i], w)*Y[i]) <= 0:
                total_error += (np.dot(X[i], w)*Y[i])
                w = w + eta*X[i]*Y[i]
        errors.append(total_error*-1)
    
    plt.figure(figsize=(6,4), dpi=300)
    plt.plot(errors)
    plt.title("Loss Curve")
    plt.xlabel('Epoch')
    plt.ylabel('Total Loss')
    
    return w

print(f"Finales Gewicht: {perceptron_sgd_plot(X,y)}")

#%% Plot Detailed Learning Curve

def perceptron_sgd_plot(X, Y):
    '''
    train perceptron and plot the total loss in each step.
    
    :param X: data samples
    :param Y: data labels
    :return: weight vector as a numpy array
    '''
    w = np.zeros(len(X[0]))
    eta = 1
    n = 30
    errors = []

    for t in range(n):
        for i, x in enumerate(X):
            if (np.dot(X[i], w)*Y[i]) <= 0:
                errors.append((np.dot(X[i], w)*Y[i])*-1)
                w = w + eta*X[i]*Y[i]
            else:
                errors.append(0)
    
    plt.figure(figsize=(6,4), dpi=300)
    plt.plot(errors)
    plt.title("Loss Curve")
    plt.xlabel('Step')
    plt.ylabel('Step Loss')
    
    return w

print(f"Finales Gewicht: {perceptron_sgd_plot(X,y)}")

#%% Evaluation

plt.figure(figsize=(6,4), dpi=300)

for d, sample in enumerate(X):
    # Plot the negative samples
    if d < 2:
        plt.scatter(sample[0], sample[1], s=120, marker='_', c="red", linewidths=2)
    # Plot the positive samples
    else:
        plt.scatter(sample[0], sample[1], s=120, marker='+', c="blue", linewidths=2)

# Add our test samples

plt.scatter(2,2, s=120, marker='*', linewidths=2, color='red')
plt.scatter(4,3, s=120, marker='x', linewidths=2, color='blue')

# Print the hyperplane calculated by perceptron_sgd()
x2 = [w[0],w[1],-w[1],w[0]]
x3 = [w[0],w[1],w[1],-w[0]]

x2x3 = np.array([x2,x3])
X_,Y_,U_,V_ = zip(*x2x3)
ax = plt.gca()
ax.quiver(X_,Y_,U_,V_, scale=1, color='blue')
plt.show()
