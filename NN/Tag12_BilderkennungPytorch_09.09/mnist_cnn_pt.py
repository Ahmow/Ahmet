#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  1 09:28:51 2025

@author: Wyv3rn

# =============================================================================
# Convolutional Neural Networks for MNIST Data Using PyTorch
# =============================================================================
"""

# Linear Layer LL (Vollständig verbundene Schicht): 
    # Ein Linear Layer ist eine traditionelle Schicht in neuronalen Netzen, die mit jedem 
    # Eingabewert (z. B. einem Pixelwert) eine Gewichtung berechnet. Hierbei wird der 
    # Eingabewert mit einem Gewicht multipliziert, und ein Bias-Wert wird hinzugefügt.

# Convolutional Layer CL (Faltungsschicht): 
    # Ein Convolutional Layer führt eine Faltung durch, bei der ein kleiner Filter (Kernel) über das 
    # Bild gleitet. Dieser Filter extrahiert lokale Merkmale wie Kanten, Ecken oder Texturen. Bei jeder 
    # Faltung wird eine Matrixoperation auf das Bild angewendet, die es ermöglicht, Merkmale wie Muster 
    # und Strukturen zu erkennen. Durch das Training lernt der Filter, welche Merkmale am wichtigsten 
    # sind. Diese Schichten sind besonders gut geeignet, um räumliche Abhängigkeiten in Bildern zu erfassen.

# Kombination:
    # Der Linear Layer ist für die finale Klassifikation verantwortlich, nachdem die Convolutional Layers die 
    # Merkmale extrahiert haben.

    # Das folgende Beispiel hat zwei CL und drei LL.
    

#%%

# =============================================================================
# Import Bibliotheken und Klassen
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import torch as T

from torchsummary import summary

T.set_num_threads(1) 
    # Zusatz: wenn threads > 1 --> Laufzeitfehler "The Kernal died"
device = T.device('cuda')

# Bild Flussdiagramm CNN
img = mpimg.imread("cnn.png")  # Lade das Bild
plt.imshow(img)                
plt.axis("off")                # Verstecke die Achsen
plt.show()                     # Zeige das Bild im Plot-Fenster

#%%
# =============================================================================
# Daten laden und vorbereiten
# =============================================================================

class MNIST_Dataset(T.utils.data.Dataset):
    # Lädt die MNIST-Daten aus einer Textdatei, normalisiert die Pixelwerte und bereitet die Daten für 
    # das Modell vor.
    
    def __init__(self, src_file):
        
        # Laden der MNIST-Daten aus der Textdatei und speichern in einem Numpy-Array:
        all_xy = np.loadtxt(src_file, usecols=range(785), delimiter="\t", comments="#", dtype=np.float32)
            # Die MNIST-Daten werden aus einer tab-getrennten Textdatei (src_file) eingelesen.
            # Alle 785 Spalten (784 Pixelwerte + 1 Label) werden geladen.
            # Falls es Kommentarzeilen (#) gibt, werden sie ignoriert.
            # Die Werte werden als float32-Arrays gespeichert.
     
        # Extrahiert die Pixelwerte (erste 784 Spalten)
        tmp_x = all_xy[:, 0:784]
        
        # Normalisiert die Pixelwerte auf den Bereich [0, 1] (ursprünglich von 0 bis 255)
        tmp_x /= 255
        
        # Reshaped die Pixelwerte in die Form, die für Convolutional Neural Networks (CNN) benötigt wird
        # Format: [Batchgröße, Kanäle (1 Kanal für Graustufenbilder), Höhe (28px), Breite (28px)]
        tmp_x = tmp_x.reshape(-1, 1, 28, 28)
        
        # Extrahiert die Labels (die letzte Spalte)
        tmp_y = all_xy[:, 784]

        # Speichert die Daten als Tensoren und lädt sie auf das Gerät (CPU oder GPU)
        self.x_data = T.tensor(tmp_x, dtype=T.float32).to(device)
        self.y_data = T.tensor(tmp_y, dtype=T.int64).to(device)

    def __len__(self):
        # Gibt die Anzahl der Bilder im Dataset zurück.       
        return len(self.x_data)

    def __getitem__(self, idx):
        # Gibt das Bild und das zugehörige Label für einen bestimmten Index im Dataset zurück.    
        lbl = self.y_data[idx]      # Holt das Label für das Bild
        pixels = self.x_data[idx]   # Holt die Pixelwerte für das Bild
        return (pixels, lbl)        # Gibt das Bild und das Label als Tupel zurück

#%%

# =============================================================================
# Initialisierung und Defination des Modells
# =============================================================================

class Net(T.nn.Module):
    # Definiert das Neuronale Netzwerk Modell
  
    def __init__(self):
        # Initialisierung des Basis-Moduls super() 
        super(Net, self).__init__()  

        # Definierung von Convolutional Layern (Faltungsschichten):
        self.conv1 = T.nn.Conv2d(1, 32, 5)   # Erster  CL: 1 Eingabekanal (Graustufenbilder), 32 Ausgabekanäle, 5x5 Filter
        self.conv2 = T.nn.Conv2d(32, 64, 5)  # Zweiter CL: 32 Eingabekanäle, 64 Ausgabekanäle, 5x5 Filter

        # Definierung von Linear Layern (dichte Schichten)
        self.fc1 = T.nn.Linear(1024, 512)   # Erster  LL: 1024 Eingabewerte (aus der Faltungsschicht), 512 Ausgabewerte
        self.fc2 = T.nn.Linear(512, 256)    # Zweiter LL: 512 Eingabewerte, 256 Ausgabewerte
        self.fc3 = T.nn.Linear(256, 10)     # Dritter LL: 256 Eingabewerte, 10 Ausgabewerte (eine für jede Klasse)

        # MaxPooling-Schichten zum Reduzieren der Dimensionen:
        self.pool1 = T.nn.MaxPool2d(2, stride=2)  # Pooling mit 2x2 Filter und Schrittweite 2
        self.pool2 = T.nn.MaxPool2d(2, stride=2)  # Ein weiteres MaxPooling

        # Dropout-Schichten, um Überanpassung (Overfitting) zu verhindern:
        self.drop1 = T.nn.Dropout(0.25)  # 25% Dropout für die erste Dropout-Schicht
        self.drop2 = T.nn.Dropout(0.50)  # 50% Dropout für die zweite Dropout-Schicht

    def forward(self, x):
        # (Definiert den Forward-Pass des Netzwerks, der die Daten durch die Schichten leitet.)
        
        # Convolutional Layer Phase:
        z = T.relu(self.conv1(x))   # Anwenden der ersten Convolutional-Schicht und der ReLU-Aktivierungsfunktion
        z = self.pool1(z)           # Anwenden der ersten Pooling-Schicht (verkleinert das Bild)
        z = self.drop1(z)           # Anwenden des Dropout
        z = T.relu(self.conv2(z))   # Anwenden der zweiten Convolutional-Schicht und der ReLU-Aktivierungsfunktion
        z = self.pool2(z)           # Anwenden der zweiten Pooling-Schicht

        # Linear Layer Phase
        z = z.reshape(-1, 1024)     # Umwandlung der Daten in eine flache Form (von [batch_size, 64, 4, 4] auf [batch_size, 1024])
        z = T.relu(self.fc1(z))     # Anwenden der ersten Fully Connected-Schicht und ReLU-Aktivierung
        z = self.drop2(z)           # Anwenden des Dropout
        z = T.relu(self.fc2(z))     # Anwenden der zweiten Fully Connected-Schicht und ReLU-Aktivierung
        z = self.fc3(z)             # Anwenden der letzten Fully Connected-Schicht (gibt die Klassenwahrscheinlichkeiten)

        return z  # Gibt die Ausgabe des Netzwerks zurück (10 Werte für jede Klasse)

# Zusammenfassung:
# Das Modell besteht aus zwei Convolutional-Schichten (conv1, conv2), MaxPooling-Schichten (pool1, pool2), Linear Layern
# (fc1, fc2, fc3) und Dropout-Schichten (drop1, drop2), um die Leistung zu verbessern und Overfitting zu vermeiden. Die 
# forward() Funktion beschreibt, wie die Eingabedaten durch diese Schichten verarbeitet werden.

#%%

# =============================================================================
# Berechnung der Vorhersagegenauigkeit des Modells
# =============================================================================

# Diese Funktion berechnet die Genauigkeit des Modells, indem sie die Vorhersagen des Modells mit den 
# tatsächlichen Labeln vergleicht.

def accuracy(model, ds):    
    
    ldr = T.utils.data.DataLoader(ds, batch_size=len(ds), shuffle=False)  
        # Ein DataLoader wird erstellt, der das gesamte Dataset auf einmal lädt.
        # Die Reihenfolge der Daten bleibt gleich (shuffle=False).
        # Dies wird für die Berechnung der Vorhersagegenauigkeit genutzt, um alle Testdaten 
        # ohne Batching auf einmal durch das Modell zu schicken.
        
    n_correct = 0  
        # Zähler für die korrekt klassifizierten Bilder
    
    # Durchlauf aller Daten im DataLoader
    for data in ldr:
        (pixels, labels) = data             # Bilddaten und die zugehörigen Labels
        with T.no_grad():                   # Keine Gradientenberechnung während der Vorhersage
            oupts = model(pixels)           # Modellvorhersagen für das Bild
        (_, predicteds) = T.max(oupts, 1)   # Bestimme die Klasse mit der höchsten Wahrscheinlichkeit
        n_correct += (predicteds == labels).sum().item()  
                                            # Zähle korrekt klassifizierte Bilder

    acc = (n_correct * 1.0) / len(ds)       # Berechne die Genauigkeit
    return acc                              # Gibt die Genauigkeit zurück

#%%

# =============================================================================
# Hauptteil
# =============================================================================

# Führt das Training des CNN durch, bewertet die Genauigkeit, macht eine Beispielvorhersage und 
# speichert das Modell.

def main():
    # -------------------------------------
    # 0. Setup:
    # -------------------------------------
    # Der Zufallszahlengenerator wird mit einem definierten seed gesetzt, 
    # um reproduzierbare Ergebnisse zu gewährleisten:
    
    print("\nBegin MNIST with CNN demo ")  # Startmeldung
    np.random.seed(1)  
        # Setzt den Zufallszahlengenerator von NumPy, um reproduzierbare Ergebnisse zu gewährleisten
    T.manual_seed(1)   
        # Setzt den Zufallszahlengenerator von PyTorch für Konsistenz
       
    # ------------------------------------
    # 1. Dataset erstellen:
    # -------------------------------------
    # Das Dataset wird aus einer Textdatei geladen und in einen DataLoader für das 
    # Batch-Verfahren umgewandelt.
    
    print("\nCreating 1000-item train Dataset from text file ")  
    train_file = "mnist_train_1000.txt"  
    train_ds = MNIST_Dataset(train_file)  
        # Lädt das Dataset aus der Datei mit der zuvor definierten MNIST_Dataset-Klasse

    bat_size = 10  
        # Definiert die Batchgröße (wie viele Bilder werdenvgleichzeitig im Training verwendet)
    train_ldr = T.utils.data.DataLoader(train_ds, batch_size=bat_size, shuffle=True)
        # DataLoader, der das Dataset in Batches von `bat_size` lädt und mischt (shuffle=True)
   
    # -------------------------------------
    # 2. Netzwerk erstellen:
    # -------------------------------------
    # Ein Convolutional Neural Network (CNN) wird instanziiert.
    
    print("\nCreating CNN network with 2 conv and 3 linear ")  
    net = Net().to(device)  
        # Erstellt das CNN-Modell unter Verwendung der Klasse Net() 

    # -------------------------------------
    # Ausgabe des Netzwerks:
    # -------------------------------------
    print(net)
    print()
    
    summary(net, (1, 28, 28))
    print()

    # -------------------------------------
    # 3. # Training des Modells: 
    # -------------------------------------
    # Das Modell wird für eine bestimmte Anzahl von Epochen mit einer angegebenen Lernrate 
    # trainiert. In jeder Epoche werden die Batches durchlaufen, der Verlust wird berechnet 
    # und die Gradienten werden optimiert.
    
    # Hyperparameter
    max_epochs = 50      # Anzahl der maximalen Epochen für das Training (> könnten bessere Ergebnisse liefern)
    ep_log_interval = 5  # Wie oft der Verlust (loss) während des Trainings angezeigt wird.
    lrn_rate = 0.005     # Lernrate für den Optimierer

    # Verlustfunktion und Optimierer definieren
    loss_func = T.nn.CrossEntropyLoss()                     
        # Verlustfunktion (Cross-Entropy Loss für Klassifikation)
    optimizer = T.optim.SGD(net.parameters(), lr=lrn_rate)  
        # Optimierer (Stochastic Gradient Descent)

    # Drucke die Hyperparameter
    print("\nbat_size = %3d " % bat_size)
    print("loss = " + str(loss_func))
    print("optimizer = SGD")
    print("max_epochs = %3d " % max_epochs)
    print("lrn_rate = %0.3f " % lrn_rate)

    print("\nStarting training")            # Beginn des Trainings
    net.train()                             # Setzt das Modell in den Trainingsmodus
    for epoch in range(0, max_epochs):      # Schleife über alle Epochen
        ep_loss = 0                         # Initialisiere den Verlust für die aktuelle Epoche
        for (batch_idx, batch) in enumerate(train_ldr):  # Schleife über alle Batches im DataLoader
            (X, y) = batch                  # X = Eingabebilder, y = Ziel-Labels (Klassen)
            optimizer.zero_grad()           # Setzt die Gradienten des Optimierers auf Null, bevor der Gradientenabstieg durchgeführt wird
            oupt = net(X)                   # Durchführt den Vorwärtsdurchgang durch das Netzwerk
            loss_val = loss_func(oupt, y)   # Berechnet den Verlust zwischen den Vorhersagen und den tatsächlichen Labels
            ep_loss += loss_val.item()      # Addiere den Verlust der aktuellen Batch zum Gesamtergebnis der Epoche
            loss_val.backward()             # Berechnet die Gradienten des Verlusts
            optimizer.step()                # Führt einen Schritt des Optimierungsprozesses aus (aktualisiert die Netzwerkgewichte)
        if epoch % ep_log_interval == 0:    # Alle `ep_log_interval` Epochen wird der Verlust angezeigt
            print("epoch = %4d   loss = %0.4f" % (epoch, ep_loss))
    print("Done ")  

    # ------------------------------------------
    # 4. Evaluierung der Genauigkeit des Modells
    # ------------------------------------------
    # Die Genauigkeit des Modells wird für das Trainings- und Testset berechnet und ausgegeben.

    # Evaluierung der Trainingsdaten:
    print("\nComputing model accuracy") 
    net.eval()                          
        # Setzt das Modell in den Evaluierungsmodus (deaktiviert Dropout und BatchNorm)
    acc_train = accuracy(net, train_ds) 
        # Berechnet die Genauigkeit auf den Trainingsdaten (alle auf einmal) Funktion accuracy
    print("Accuracy on training data = %0.4f" % acc_train)  
        # Gibt die Genauigkeit auf den Trainingsdaten aus
        
    # Evaluierung der Testdaten:
    test_file = "mnist_test_100.txt"  
    test_ds = MNIST_Dataset(test_file)  
        # Lädt den Testdatensatz
    net.eval()                          
        # Setzt das Modell in den Evaluierungsmodus
    acc_test = accuracy(net, test_ds)   
        # Berechnet die Genauigkeit auf den Testdaten
    print("Accuracy on test data = %0.4f" % acc_test)  
        # Gibt die Genauigkeit auf den Testdaten aus

    # ------------------------------------------   
    # 5. Vorhersage
    # ------------------------------------------
    # Ein künstliches "Fake"-Bild wird erstellt und als Input für das Modell verwendet, 
    # um eine Vorhersage zu treffen. Die vorhergesagte Klasse wird ausgegeben.

    print("\nMaking prediction for fake image: ")  
        # Meldung, dass eine Vorhersage für ein Fake-Bild gemacht wird
    
    # Erstellen eines künstlichen "Fake"-Bildes
    x = np.zeros(shape=(28,28), dtype=np.float32)  
                            # Erzeugt ein leeres Bild mit der Größe 28x28
    for row in range(5,23): # Vertikale Linie im Bild erstellen
        x[row][9] = 180     # Setzt Pixelwerte für die vertikale Linie
    for rc in range(9,19):  # Diagonale Linie im Bild erstellen
        x[rc][rc] = 250     # Setzt Pixelwerte für die Diagonale
    for col in range(5,15): # Horizontale Linie im Bild erstellen
        x[14][col] = 200    # Setzt Pixelwerte für die horizontale Linie
    x /= 255.0              # Normalisiert die Pixelwerte auf den Bereich [0, 1]
    
    # Zeigt das erzeugte Fake-Bild an
    plt.tight_layout()      
        # Verhindert, dass das Bild zu eng angezeigt wird
    plt.imshow(x, cmap=plt.get_cmap('gray_r'))  
        # Zeigt das Bild in Graustufen an
    plt.show()             
        
    # Vorbereitung des Bildes für die Vorhersage
    digits = ['zero', 'one', 'two', 'three', 'four', 'five', 
              'six', 'seven', 'eight', 'nine' ]  # Liste der Klassennamen
    x = x.reshape(1, 1, 28, 28)  
        # Formt das Bild um: 1 Bild, 1 Kanal (28x28)
    x = T.tensor(x, dtype=T.float32).to(device)  
        # Wandelt das Bild in einen Tensor und schickt es an die gewählte Device
    with T.no_grad():    # Deaktiviert das Berechnen der Gradienten während der Vorhersage
        oupt = net(x)    # Führt die Vorhersage durch.
    am = T.argmax(oupt)  # Gibt die Indexposition des größten Werts im Output-Tensor zurück (Vorhersage)
    print("\nPredicted class is \'" + digits[am] + "\'")  

    # ------------------------------------------
    # 6. save model
    # ------------------------------------------
    # Das trainierte Modell wird in einer Datei gespeichert, um es später wiederverwenden zu können.

    print("\nSaving trained model state")  
    fn = "mnist_model.pt"  
        # Definiert den Dateinamen, unter dem das Modell gespeichert wird
    T.save(net.state_dict(), fn)  
        # Speichert die Modellparameter in einer Datei
    
    print("\nEnd MNIST CNN demo ")  # Abschlussmeldung der Demo

if __name__ == "__main__":  # Überprüft, ob dieses Skript direkt ausgeführt wird
    main()                  # Führt die main-Funktion aus

# Wenn das Skript direkt gestartet wird (python mnist_cnn.py), wird main() ausgeführt.
# Falls das Skript jedoch in einem anderen Skript importiert wird (import mnist_cnn), 
# wird main() nicht automatisch ausgeführt. Dadurch kann man z. B. einzelne Funktionen 
# oder Klassen aus dem Skript nutzen, ohne dass das gesamte Training erneut startet.

# Das ist ein gängiges Python-Pattern für Skripte, die sowohl direkt ausführbar als auch 
# als Module wiederverwendbar sein sollen.


#%%

# ------------------------------------------
# Aufgabe:
# ------------------------------------------

# Eigene Bilder erzeugen und mit dem Modell evaluieren.


