############ IMPORT #############
import tensorflow as tf
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import Dense, Embedding, GlobalAveragePooling1D
from tensorflow.keras.datasets import imdb
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc



#load dataset
(train_data, train_labels), (test_data, test_labels) = imdb.load_data(num_words=10000)
#imdb.load_data(…): Load the dataset, which stores training and test data with their respective labels, limited to 10,000 unique words.

#print the number of the samples in the training dataset
print(f'Training data sample count:{len(train_data)}')

#print the number of the samples in the testing dataset
print(f'Testing data sample count:{len(test_data)}')


#tf.keras.preprocessing.sequence.pad_sequences: To prepare the data, both the training and testing datasets are padded using a sequence length of 256, and any missing values are filled with zeros.

train_data=tf.keras.preprocessing.sequence.pad_sequences(train_data, value=0, padding='post', maxlen=256)
test_data=tf.keras.preprocessing.sequence.pad_sequences(test_data, value=0, padding='post', maxlen=256)

#print the number of the samples in the padded draining dataset
print(f'Padded training data sample count:{len(train_data)}')

#print the number of the samples in the padded testing dataset
print(f'Padded testing data sample count:{len(test_data)}')

# Display the word indices from the first sample in the training dataset
print(train_data[0])

# Retrieve a dictionary mapping words to their index numbers
word_index = imdb.get_word_index()

# Offset 3 from each index because the first three numbers (0, 1, and 2) are reserved for special markers: 
# "padding (<PAD>)," "start of sequence (<START>)," and "unknown (<UNK>)."
index_word = {v +3: k for k, v in word_index.items()}

# The mapping of indices to words from the index_word dictionary
print(index_word)

# Set the first index to 1 to indicate the beginning of a sequence and include reserved words in the dictionary
index_word[0] = '<PAD>'
index_word[1] = '<START>'
index_word[2] = '<UNK>'


#print(index_word)

# Create a dictionary to convert numeric indices back to words
index = 0
print(" ".join([index_word.get(idx, '?')for idx in train_data[index]]))

# Map output 'positive' if the training label at the given index is 1, otherwise output 'negative'
print("positive" if train_labels[index] == 1 else "negative")

#Build the model 
model = Sequential([
    Embedding(10000, 16),
    GlobalAveragePooling1D(), # It simply compresses the sequence of data into a single vector (per sample) by averaging
    Dense(16, activation='relu'),# 2 Hidden Layers
    Dense(1, activation ='sigmoid')# 1 Output Layer
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

#train the model
history = model.fit(train_data, train_labels, epochs=30, batch_size=512, validation_data=(test_data, test_labels), verbose=1)

#visualizing the training history
acc=history.history['accuracy']
val_acc=history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs = range(1, len(acc) +1)

# Plot training & validation accuracy values
plt.plot(epochs, acc, 'bo', label='Training accuracy')
plt.plot(epochs, val_acc, 'b', label='Validation accuracy')
plt.title('Training and validation accuracy')
plt.legend()
plt.figure()

# Plot training & validation loss values
plt.plot(epochs, loss, 'bo', label='Training loss')
plt.plot(epochs, val_loss, 'b', label='Validation loss')
plt.title('Training and validation loss')
plt.legend()
plt.show()

#making predictions
predicitons = model.predict(test_data)

#calculate ROC curve from predicitons

fpr,tpr,_ =roc_curve(test_labels, predicitons)

roc_auc=auc(fpr,tpr)


# Plot ROC curve
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver operating characteristic example')
plt.legend(loc="lower right")
plt.show()