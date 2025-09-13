# -*- coding: utf-8 -*-
"""
Created on Fri Nov 29 12:14:01 2024

@author: Daria
"""
''' Ein einfaches RNN Model als Texerkennung, env: tf'''

import numpy as np

from tensorflow.keras.layers import Dense, GRU, LSTM, SimpleRNN, Input
from tensorflow.keras import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.text import Tokenizer

import tensorflow as tf

# %% Daten vorbereiten

with open('romeo.txt', 'r', encoding='utf-8') as file:
    # Dateiinhalt lesen 
    text = file.read() 
    print(text)

num_characters = 27 # 26 Buchstaben + Leerzeichen
# Tokenizer initialisieren und fitten
tokenizer = Tokenizer(num_words = num_characters, char_level = True)
tokenizer.fit_on_texts([text])   
print(tokenizer.word_index)
# {' ': 1, 'i': 2, 't': 3, 'e': 4, 's': 5, 'a': 6, 'h': 7, 'n': 8, 'o': 9, 
# 'r': 10, 'u': 11, 'l': 12, 'd': 13, 'w': 14, 'f': 15, 'g': 16, 'k': 17, 
# '\n': 18, 'b': 19, 'y': 20, 'j': 21, 'v': 22, 'm': 23, 'c': 24, 'p': 25}

inp_chars = 6
# Textdaten in eine Matrixdarstellung konvertieren
data = tokenizer.texts_to_matrix(text) 
print(data.shape)

n = data.shape[0] - inp_chars
# Eingabedaten X erzeugen
# data[i:i + inp_chars, :] nimmt ein Segment der Länge inp_chars ab dem Index i
X = np.array([data[i:i + inp_chars, :] for i in range(n)])

# Ausgabedaten Y erzeugen
Y = data[inp_chars:] 

# Überprüfe die Form der Arrays 
print(f"x shape: {X.shape}") 
print(f"y shape: {Y.shape}")

# %% RNN Modell

model = Sequential()
model.add(Input((inp_chars, num_characters)))
model.add(SimpleRNN(128, activation='tanh'))
model.add(Dense(num_characters, activation='softmax'))
model.summary()

model.compile(loss='categorical_crossentropy',
              metrics=['accuracy'],
              optimizer='adam')

history = model.fit(X, Y, batch_size=32, epochs=100)

# %%

def buildPhrase(inp_str, str_len=50):
    for i in range(str_len):
        x = []
        for j in range(i, i + inp_chars):
            x.append(tokenizer.texts_to_matrix(inp_str[j])) # One-Hot-encoding
        
        x = np.array(x)
        inp = x.reshape(1, inp_chars, num_characters)
        
        pred = model.predict(inp)
        d =tokenizer.index_word[pred.argmax(axis=1)[0]]
        
        inp_str += d # Schreibzeile ergänzen
        
    return inp_str
    
res = buildPhrase("But soft what light throu")
print('result: ', res)

# result:  But soft what light throuft what light through yost light through yonder ah

'''Original text: But soft what light through yonder window breaks
                  It is the east and Juliet is the sun
                  Arise fair sun and kill the envious moon
                  Who is already sick and pale with grief'''
                                    
# %%









