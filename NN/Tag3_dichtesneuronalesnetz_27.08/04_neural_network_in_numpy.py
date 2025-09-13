#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 13 13:17:37 2023

@author: d
"""

"""
# =============================================================================
#             ##### Neural Networks with Python #####
# =============================================================================

Sources: https://github.com/makeyourownneuralnetwork/makeyourownneuralnetwork
         https://dev.to/salmank/decoding-deep-learning-an-introductory-guide-to-neural-networks-3j9h
"""

"""
Starting small, then growing, is a wise approach to building computer code 
of even moderate complexity.
""" 

#%% Imports

import matplotlib.image as img
import matplotlib.pyplot as plt
import numpy as np
import scipy.special
from tqdm import tqdm

#%% Basic Structure

im = img.imread('nn_struct.png')
plt.figure(dpi=600)
plt.axis("off")
plt.imshow(im)
plt.show()

#%% Neural network class:

class NeuralNetwork:
    # initialize neural network 
    def __init__():
        pass
    # train the neural network
    def train():
        pass
    # query the neural network
    def query():
        pass

#%% Initialization:
    # Nodes (neurons)
    # Learning rate

class NeuralNetwork:
   # initialize neural network 
    def __init__(self, inputnodes, hiddennodes, outputnodes, learningrate):
        # set number of nodes in each layer
        self.inodes = inputnodes
        self.hnodes = hiddennodes
        self.onodes = outputnodes
        # learning rate
        self.lr = learningrate
    
    # train the neural network
    def train():
        pass
    # query the neural network
    def query():
        pass
    
#%%
# create instance of neural network
# set number of input, hidden and output nodes
# 3 input_nodes
# 3 hidden_nodes
# 3 output nodes
# learning rate is 0.3

nn = NeuralNetwork(3, 3, 3, 0.3)

#%% The Weights of the Neural Network

class NeuralNetwork:
   # initilaize neural network 
    def __init__(self, inputnodes, hiddennodes, outputnodes, learningrate):
        # set number of nodes in each layer
        self.inodes = inputnodes
        self.hnodes = hiddennodes
        self.onodes = outputnodes
        
        # weights (w) between input (i) and hidden (h) nodes
        self.wih = np.random.normal(0.0, pow(self.hnodes, -0.5), (self.hnodes, self.inodes))
        # weights (w) between hidden (h) and output (o) nodes
        self.who = np.random.normal(0.0, pow(self.onodes, -0.5), (self.onodes, self.hnodes))
        
        # learning rate
        self.lr = learningrate
        
    # train the neural network
    def train():
        pass
    
    # query the neural network
    def query():
        pass


nn = NeuralNetwork(3, 3, 3, 0.3)

print(nn.wih)
print()
print(nn.who)

#%% Query visualized

im = img.imread('query.png')
plt.figure(dpi=600)
plt.axis("off")
plt.imshow(im)
plt.show()

#%% Query method

class NeuralNetwork:
    # initialize neural network 
    def __init__(self, inputnodes, hiddennodes, outputnodes, learningrate):
        # set number of nodes in each layer
        self.inodes = inputnodes
        self.hnodes = hiddennodes
        self.onodes = outputnodes
        
        # weights (w) between input (i) and hidden (h) nodes
        self.wih = np.random.normal(0.0, pow(self.hnodes, -0.5),(self.hnodes, self.inodes))
        # weights (w) between hidden (h) and output (o) nodes
        self.who = np.random.normal(0.0 , pow(self.onodes, -0.5), (self.onodes, self.hnodes))
    
        # learning rate
        self.lr = learningrate
        
        # activation function: 
        self.activation_function = lambda x: scipy.special.expit(x)

    
    # train the neural network
    def train():
        pass
    
    def query(self, inputs_list):
        
        # Activation function:
        # Sigmoid(W * Input)
        
        # transformation to a 2D array
        inputs = np.array(inputs_list, ndmin=2).T
        # calculation of the hidden nodes' input
        hidden_inputs = np.dot(self.wih, inputs)
        # calculation of the hidden nodes' output
        hidden_outputs = self.activation_function(hidden_inputs)
        
        # calculation of the output nodes' input
        final_inputs = np.dot(self.who, hidden_outputs)
        # calculation of the output nodes' output
        final_outputs = self.activation_function(final_inputs)
        
        return final_outputs
    
#%% Apply query method

nn = NeuralNetwork(3, 3, 3, 0.3)

nn.query([11.0, 12.1, 14.3])

#%% Training visualized

im = img.imread('train.png')
plt.figure(dpi=600)
plt.axis("off")
plt.imshow(im)
plt.show()

#%% Train method

class NeuralNetwork:
   # initilaize neural network 
    def __init__(self, inputnodes, hiddennodes, outputnodes, learningrate):
        # # set number of nodes in each input, hidden, output layer
        self.inodes = inputnodes
        self.hnodes = hiddennodes
        self.onodes = outputnodes
         
        # weights (w) between input (i) and hidden (h) nodes
        self.wih = np.random.normal(0.0, pow(self.hnodes, -0.5),(self.hnodes, self.inodes))
        # weights (w) between hidden (h) and output (o) nodes
        self.who = np.random.normal(0.0 , pow(self.onodes, -0.5), (self.onodes, self.hnodes))
    
        # learning rate
        self.lr = learningrate
        
        # activation function: 
        self.activation_function = lambda x: scipy.special.expit(x)

    
    def train(self, inputs_list, targets_list):
        # define inputs (inputs_list) and corresponding outputs (targets_list)
        # conversion to a 2D array
        # Identical procedure as in .query, but targets_list is
        # specified as "desired outputs"
        inputs = np.array(inputs_list, ndmin=2).T   # inputs
        targets = np.array(targets_list, ndmin=2).T # outputs
        
        # calculation of output (like in .query())
        
        # calculation of the hidden nodes' input
        hidden_inputs = np.dot(self.wih, inputs)
        # calculation of the hidden nodes' output
        hidden_outputs = self.activation_function(hidden_inputs)
        
        # calculation of the output nodes' input
        final_inputs = np.dot(self.who, hidden_outputs)
        # calculation of the output nodes' output
        final_outputs = self.activation_function(final_inputs)
        
        # calculate error
        output_errors = targets - final_outputs
        hidden_errors = np.dot(self.who.T, output_errors)
        
        # Backpropagation:
        # adjust output weights according to the update rule
        self.who += self.lr * np.dot((output_errors * final_outputs * (1.0 - final_outputs)), np.transpose(hidden_outputs))
        # Explanation:
            # Formula of Backward Pass (Backpropagation):
            #   Gradient of Error with Respect to Output:
            #       ∂output_errors/∂final_outputs
            #           This represents how much the error changes concerning the network's output.
            #           It guides the distribution of the error backward through the network.
            
            #    Gradient of Output with Respect to Weighted Sum:
            #    for a sigmoid activation function:
            #       ∂final_outputs/∂final_inputs = final_outputs * (1.0 - final_outputs)
            
            #    Gradient of Weighted Sum with Respect to Weight:
            #       ∂final_inputs/∂who
            #       This is the output of the last hidden layer neuron connected to the output neuron.
            
            # output_errors: The error in the output layer, which is the
            # difference between the target values and the actual output values.
            # final_outputs * (1.0 - final_outputs): The derivative of the sigmoid activation -> σ'(x)=σ(x)⋅(1−σ(x))
            # function applied to the final outputs. This is part of the
            # gradient descent update rule for the weights.
            # hidden_outputs: The output values from the hidden layer.
            # np.transpose(hidden_outputs): Transposing the hidden layer
            # outputs for matrix multiplication.
            # So, the expression inside np.dot computes the gradient of the
            # error with respect to the weights connecting the hidden layer to
            # the output layer. The learning rate (self.lr) scales the step
            # size of the weight updates.
            
        # adjust input weights according to the update rule
        self.wih += self.lr * np.dot((hidden_errors * hidden_outputs * (1.0 - hidden_outputs)), np.transpose(inputs))
        # Explanation:
            # hidden_errors: The error in the hidden layer, which is a
            # weighted sum of the output errors in the output layer.
            # hidden_outputs: The output values from the hidden layer.
            # (1.0 - hidden_outputs): The derivative of the sigmoid activation
            # function applied to the hidden layer outputs. This is part of
            # the gradient descent update rule for the weights.
            # inputs: The input values to the network.
            # np.transpose(inputs): Transposing the input values for
            # matrix multiplication.
            # Similar to the output weights update, this expression inside
            # np.dot computes the gradient of the error with respect to the
            # weights connecting the input layer to the hidden layer.
            # The learning rate (self.lr) again scales the step size of
            # the weight updates.
        
        return output_errors
        
    def query(self, inputs_list):
        # query the neural network
        # Takes the input of the neural network and assigns it its output.
        # Based on the input, a number is calculated for each hidden node.
        # Weights are multiplied by input signals and the result is
        # passed to the activation function.
        
        # Sigma(W * Input)
        
        # conversion to a 2D array
        inputs = np.array(inputs_list, ndmin=2).T
        
        # calculation of the hidden nodes' input
        hidden_inputs = np.dot(self.wih, inputs)
        # calculation of the hidden nodes' output
        hidden_outputs = self.activation_function(hidden_inputs)
       
        # calculation of the output nodes' input
        final_inputs = np.dot(self.who, hidden_outputs)
        # calculation of the output nodes' output
        final_outputs = self.activation_function(final_inputs)
        
        return final_outputs
    
#%% Training

nn = NeuralNetwork(3, 3, 3, 0.3)

# define training data

# Inputs: 80 arrays with 3 random numbers
tr_inpts = [np.random.rand(3) for _ in range(80)]
print(tr_inpts[:5])

# Targets: 80 arrays with the following schema:
    # (0, (first number of the training array) * 0.2, 0)
tr_tar = [np.array([0,x[0]*0.2, 0]) for x in tr_inpts]
print(tr_tar[:5])

# epochs: how often backpropagation is applied to the complete dataset
epochs = 250

errors = []

# 250 epochs -> training data is passed to the NN 250 times
for e in tqdm(range(epochs)):
# go through all records in the training data set
    abs_errors = []
    for x,y in list(zip(tr_inpts, tr_tar)):
        error = nn.train(tr_inpts, tr_tar)
        abs_errors.append(np.abs(error))
    errors.append(np.mean(abs_errors))

fig, ax = plt.subplots(dpi=300)
ax.plot(errors)
plt.show()

#%% Test

X_test = [[0.5, 0.3, 0.4],
          [0.8, 0.2, 0.3],
          [0.1, 0.1, 0.1],
          [0.4, 0.5, 0.6]]

y_test = [[0, 0.1, 0],
          [0, 0.16, 0],
          [0, 0.02, 0],
          [0, 0.08, 0]]

y_test_formatted = [[[float(item)] for item in row] for row in y_test]

pred = []

for i in range(4):
    # print(nn.query(test_array[i]))
    pred.append(nn.query(X_test[i]).tolist())

print(pred)

# -> [0, 0.1, 0]
# -> [0, 0.16, 0]
# -> [0, 0.02, 0]
# -> [0, 0.08, 0]

#%% Calculate Error

# Flatten the lists
flat_list1 = np.array(y_test_formatted).flatten()
flat_list2 = np.array(pred).flatten()

# Calculate the absolute differences between corresponding elements
error = np.abs(flat_list1 - flat_list2)

# Calculate the mean difference
mean_error = np.mean(error)

print("\nMean absolute error:", mean_error)
