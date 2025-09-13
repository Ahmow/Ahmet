#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 11 15:31:20 2022

@author: d
"""

# =============================================================================
# Simple network with Pytorch
# =============================================================================

import torch
# default function packge like relu, sigmoid
# https://pytorch.org/docs/stable/nn.functional.html
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from PIL import Image

#%% Check for CUDA or MPS availability

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
print(device)

#%% Data Creation and Plot

# allows to set seed for torch pseudorandomnumber manually
# pseudorandom means the generated numbers are randomly distributed but the sequence is fixed for a given seed
# so it can be repeated, this is handy to check if an observed behavior of a neural network is due to random input or intrinsic  
# to the code and provided data
torch.manual_seed(1)    # reproducible

# Build the axis values
# linspace creates a one-dimensional tensor of size steps whose values are evenly spaced from start to end
# Example: torch.linspace(-10, 10, steps=5) => tensor([-10.,  -5.,   0.,   5.,  10.])
# unsqueeze with dim = 1 packs the values into anther tensor vertically
# Example:torch.unsqueeze(x, 1) =>
# tensor([[ 1],
#         [ 2],
#         [ 3],
#         [ 4]]) 
# x-axis: 100 steps between - 1 and 1
x = torch.unsqueeze(torch.linspace(-1, 1, 100), dim=1).to(device)  # x data (tensor), shape=(100, 1)
# y-axis: the power function of the x value plus a random offset for each x
y = x.pow(2) + 0.2*torch.rand(x.size()).to(device)                 # noisy y data (tensor), shape=(100, 1)

# To observe the sin, the axis must be adjusted to
# x = torch.unsqueeze(torch.linspace(-10, 10, 1000), dim=1)
# y-axis sinus
# y = torch.sin(x) + 0.2*torch.rand(x.size()) 


# This is deprecated in newer torch versions: https://pytorch.org/docs/stable/autograd.html#variable-deprecated
# Not needed anymore: torch can only train on Variable, so convert them to Variable
# x, y = Variable(x), Variable(y)

# view data
plt.figure(figsize=(10,4))
#convert to numpy arrays to plot data with matplotlib
plt.scatter(x.cpu().data.numpy(), y.cpu().data.numpy(), color = "orange")
plt.title('Regression Analysis')
plt.xlabel('Independent varible')
plt.ylabel('Dependent varible')
plt.show()

#%% The actual network Class

# this is one way to define a network
class Net(torch.nn.Module):
    def __init__(self, n_feature, n_hidden, n_output):
        super(Net, self).__init__()
        # Linear => use linear regression 
        self.hidden = torch.nn.Linear(n_feature, n_hidden)   # hidden layer
        self.predict = torch.nn.Linear(n_hidden, n_output)   # output layer

    def forward(self, x):
        x = F.relu(self.hidden(x))      # activation function for hidden layer
        x = self.predict(x)             # linear output
        return x

# Network with 10 hidden nodes, one in and one out node
net = Net(n_feature=1, n_hidden=10, n_output=1).to(device)     # define the network
print(net)  # net architecture

#%% SGD stochastic gradient descent - Gradientenverfahren

optimizer = torch.optim.SGD(net.parameters(), lr=0.2)
# MSELoss - mean squared error implementation - mittlerer Quadratischer Fehler
loss_func = torch.nn.MSELoss()  # this is for regression mean squared loss

# List to collect images
my_images = []
fig, ax = plt.subplots(figsize=(12,7))

# train the network
for t in tqdm(range(200)):
  
    # Feed it the tensors defined earlier
    prediction = net(x)     # input x and predict based on x

    loss = loss_func(prediction, y)     # must be (1. nn output, 2. target)

    # Reset the gradient function
    optimizer.zero_grad()   # clear gradients for next train
    loss.backward()         # backpropagation, compute gradients
    optimizer.step()        # apply gradients
    
    # plot and show learning process
    plt.cla()
    ax.set_title('Regression Analysis', fontsize=35)
    ax.set_xlabel('Independent variable', fontsize=24)
    ax.set_ylabel('Dependent variable', fontsize=24)
    ax.set_xlim(-1.05, 1.5)
    ax.set_ylim(-0.25, 1.25)
    ax.scatter(x.cpu().data.numpy(), y.cpu().data.numpy(), color = "orange")
    ax.plot(x.cpu().data.numpy(), prediction.cpu().data.numpy(), 'g-', lw=3)
    ax.text(0.75, 0.1, 'Step = %d' % t, fontdict={'size': 24, 'color':  'red'})
    ax.text(0.75, 0, 'Loss = %.4f' % loss.cpu().data.numpy(),
            fontdict={'size': 24, 'color':  'red'})

    # The below code is not required for the network to run, but really cool to visualizue what happens inside
    # Used to return the plot as an image array 
    # (https://ndres.me/post/matplotlib-animated-gifs-easily/)
    fig.canvas.draw()       # draw the canvas, cache the renderer
    image = np.frombuffer(fig.canvas.buffer_rgba(), dtype='uint8')
    image = image.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    image = image[:, :, :3]

    # Convert numpy array to PIL Image and append to the list
    my_images.append(Image.fromarray(image))

# Save images as a gif
my_images[0].save('./simple_net_curve_1.gif', save_all=True, append_images=my_images, duration=10)
