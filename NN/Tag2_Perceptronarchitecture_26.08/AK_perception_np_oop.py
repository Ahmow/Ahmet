import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets

class perceptron()
    
    def __init__(self, epochs, lr): #__init__ : konstruktor, es lässt das ganze program starten, alles was unter dieser def aufgezählt wird, wird einmalig durchgeführt. 
        #wenn p= perceptron(epochs=100, lr=0.1) dann wird im Hintergrund sozusagen p.__init__(100,0.1) durchgeführt.
        #self = das konkrete object, also in diesem Falle __init__
        self.epochs= epochs # wie oft wird über die Daten gegangen (Iteration)
        #heißt soviel wie, speichere  die übergebene Zahl epochs im objekt selbst, damit kann man self.epochs später benutzen und das Program erinnerst sich daran, dass es vorher schon definiert wurde
        #ohne self wäre die variable nur innerhalb der Funktion sichtbar und ginge danachverloren
        #mit self bleibt sie am OBJEKT hängen und ist überall in der KLASSE nutzbar.
        self.w = []         # Gewicht
        self.lr = lr        # Lernrate

    def train(self, X, y): #Beispiel : X = 1000 E-Mails und 10 Merkmale und Y= output? die Wahrheit im Sinne von, es ist eine E-Mail oder keine
        
        N,dim = X.shape
        self.w = np.random.uniform(-1,1,(dim+1,1))
        #Es wird RANDOM zahlen zwischen -1 und 1 gewählt
        #dim = Anzahl der Merkmale bei dem make_classification Befehl in NN_ak.py. Im Beispiel waren es 10
        # +1 ist das Bias, was ist das Bias? aus dem internet "Das Bias-Neuron wird dazu verwendet, den Schwellwert einer Aktivierungsfunktion zu verändern, ohne die Aktivierungsfunktion zu verändern"
        # 1 Spaltenvektor
        #Wir müssen Random zahlen wählen, damit die Gewichte nicht alle gleich sind. Wenn alle Gewichte gleich sind lernt das Perceptron nicht. 
        
    
        # Zweck = Zählt, wie viele Fehler das Modell insgesamt gemacht und korrigiert hat.
        totalerrors= 0.0
        #EIN DURCHLAUF IST EINE EPOCHE
        for epoch in range(self.epochs):# range--> gibt eine Zahl von 0 - self.epochs aus.
            error=0 #Error nur in einem Durchlauf
            for i,x_j in enumerate(X): #enumerate(a) liefert während der Iteration sowohl den Index (i) als auch das Element (name).
            #Beispiel:X = [[2,3],
                        #[1,5],
                        #[4,2]]
            #Bei enumerate(X) passiert Folgendes:
            # Beim 1. Durchlauf: i=0, x_j=[2,3]
            # Beim 2. Durchlauf: i=1, x_j=[1,5]
            # Beim 3. Durchlauf: i=2, x_j=[4,2]

                y_j=y[i] #y= die Merkmale, beispiel 10 merkmale für eine E-Mail.
                y_hat = self.predict(x_j) # vorhersage ob perzeptron 0 pder 1 ist. 
                #x_j und y_j sind das aktuelle beispiel, was gerde im Loop genutzt wird.
                if y_hat != y_j
                    error += 1
                    totalerrors += 1
                    y_j = np.append(1, x_j)# x_j=[2,3] wird zu x_j=[1,2,3]= y_j #TAG 5 ANSCHAUEN
                    #dadurch hängen wir den Bias an, also w0. Dadurch verschiebt sich die Trennlinie?
                    self.w += (self.lr * (y_j -y_hat)* x_j).reshape((dim+1,1))
                    #Das ist die GEWICHTSAKTUALISIERUNG
                    #Lernrate *(Wahrer Merkmal - vorhergesagter Merkmal) * Eingabevektor). reshape(Anzahl der Merkmale + Bias, 1[Spaltenvektor])
                    #Beispiel self.lr =0.1, y_j= 1, y_hat= -1. x_j=[1,2,3]
                    # 0.1 *(1-1)*[1,2,3]
                    #0.1 * 2 =0.2 *[1,2,3] = [0.2,0.4,0.6]. reshape((dim+1,1)) 
                    #Ergebnis =
                    #[0.2,
                    #0.4,
                    #0.6]
                    #weil self.w += wird das Ergebnis auf die alte Gewicht dazu gerechnet, damit das Modell beim nächsten Mal besser vorhersagen kann
            if error == 0
                break
        print("number of errors during training:", totalerrors)

    def activation(self,signal):# self, weil die Funktion zu einem objekt gehört. Aber was bringt uns Signal? Trennlinie?
        return 1.0 if (signal<0) else 0
    #mit activation wird wird der Wert binär also 1 oder 0
    #activation ist eine Trennlinie aber nur Lokal , also für einen Punkt
    #get_decision_boundary ist ebenfalls eine Trennlinie aber im Raum , geometrische linie
    # wieso macht man das aber? wie kann ich mir das vorstellen?
    
    def predict(self, x_j):
        x_j = np.append(1, x_j)
        input_signal = np.dot(self.w.T, x_j) #self.w.T,T= Transpose(transponiert), spiegelung der Matrix, np.dot= Matrixmultiplikation
        # Beispiel= [w0​,w1​,w2​]⋅[1,x1​,x2​]T=w0​⋅1+w1​⋅x1​+w2​⋅x2​  
        output_signal = self.activation(input_signal) #übergibt die Formel mit den richtigen Gewichten an def activation, um binäre Entscheidung zu generieren.
        return output_signal #gibt den Wert nach außen zurück.also ausserhalb der funktion.
    
    #die Genauigkeit des Modells soll berechnet werden, um zu überprüfen wie gut das Modell ist. 
    def test(self, X,y):
        y_pred = np.array([self.predict(x_j) for x_j in X])
        #for x_j in X = x_j wird wieder zu einem eingabevektor als [(1),2,5]
        #self.predict(x_j) = das Modell berechnet die vorhersage, Beispiel 
        #[1,5,10] = 1 (E-Mail)
        #[1,10,50] = 0 (Spam)
        #Das Ergebnis ist somit eine Liste der Vorhersagen --> [ 1,0,0,1,1,1] = y_pred
        #np.array = wandelt die Liste in einen NumpyArray um. Eine  optimierte Liste für nummerische Berechnungen
        acc = sum(1 for y_p, y_j in zip(y_pred,y)if y_p == y_j)/ y.shape[0]
        #zip(y_pred,y) = verbindet Vorhersage und die echten Werte
        #y_pred= [1,1,0,0] und y= [1,1,0,0] =[(1,1), (1,1), (0,0), (0,0)]
        # Diese Werte werden in y_p und y_j gespeichert und miteinander verglichen, Beispiel (1,1) = y_p=1 und y_j=1
        #wenn, Vorhersage und echter Wert übereinstimmen gibt die Funktion eine 1 zurück und diese werden summiert. 
        # y.shape = Anzahl der kontrollierten Daten und Anzahl der richtigen Vorhersagen werden dividiert, somit erhält man eine Rate der richtigen Vorhersagen
        # beispiel: 4 von 4 = 100% , 2 von 4 = 50% Genauigkeit
        print("Test Acc:", acc)

    def get_decision_boundary(self,X):
        # Die Grenze ist bei w.X = 0, also
        # w0x0 + w1x1 + w2x2 = 0 mit x0=1
        # w0 + w1x1 + w2x2 = 0, Vergleich mit Geradengleichung y=mx+c
        # y=mx+c = x2 = -w1/w2*x1 - w0/w2 = Steigung m=  -w1/w2 , Achsenabschnitt c = - w0/w2
        #somit bestimmten die Gewichte die Trennlinien
        xy = np.zeros((2,2)) # Erstellt eine 2x2 matrix mit 0 als Inhalt
        xrange = [min(X[:,0])-max(X[:,0]), 2*max(X[:,0])]
        #(X[:,0]) = nimmt die erste Spalte von X und davon wird der kleinse (min) und der höchste(max) wert genommen
        #daraufhin wird der höchste Wert von der ersten spalte X mal 2 genommen
        #Beispiel: X = [[1,2],
        #               [2,3],
        #               [3,5]]  = 1-3, 2*3 = (-2,6)

        xy[:,0]=[min(X[:,0])-max(X[:,0]), 2*max(X[:,0])]#np.linspace(xrange[0],xrange[1],2)
        # in die erste Spalte von xy wird das Ergebniss von oben eingetragen [-2,6].
        #xy ist eine 2x2 matrix mit 0 befüllt. Somit sieht die Matrix so aus:
        # [-2,0]
        # [6,0]
        xy[:,1] = -self.w[1] / self.w[2] * xy[:,0] - self.w[0] / self.w[2] #das ist die gleiche gleichng wie  y=mx+c = x2 = -w1/w2*x1 - w0/w2 = Steigung m=  -w1/w2 , Achsenabschnitt c = - w0/w2
        #als X werte wird das Ergebnis oben eingefügt. Die optimalen Gewichte werden oben im Code identifiziert.Somit erhalten wir die zweite spalte in xy
        #Beispiel, wenn w= [1,2,-1] dann x2=-2/-1 * (-2) -1/-1 = 2*(-2)+1 = -3 , das gleiche wird auch mit x1=6 berechnet. Ergeniss =13
        #Ergebniss, xy = [2,-3]
        #                 [6, 13]
        return xy



# Eigentliche Ausführung?
lr=0.1
epochs = int(1e3) #1e3 = 10^3

X , y = datasets.make_blobs(m_samples = 150, n_features = 2,
                           centers= 2, cluster_std=2.35,
                            random_state=2)
# datasets.make_blobs = es wird ein künstliches Datenset erschaffen. In diesem Fall 2 Cluster von Datenpunkten
#m_samoles = 150 =150 Datenpunkte
#n_features = 2 = jeder Punkt hat 2 Werte  x1 und x2
#center = 2 = wir haben 2 Klassen(cluster)
#cluster_std = 2.35 = streuung

p = perceptron(epochs=epochs, lr=lr) # unser Modell
p.train(X,y)
#geht alle 150 Punkte durch
# berechnet Vorhersage
# vergleicht mit y
# passt Gewichte an
#passiert 1000 Mal, weil epochs=1000
p.test(X, y)
# macht Vorhersagen für alle X
# vergleicht mit den echten y
# berechnet die Accuracy (Anteil der korrekten Vorhersagen).

xy= p.get_decision_boundary(X)
#Berechnung der Trennlinie , die das Modell gelernt hat. 
plt.figure(figsize=(6,4), dpi=300)
plt.plot(xy[:,0],xy[:,1])
plt.gca().set_title("Linear Classifier")
plt.scatter(X[:,0],X[:,1],facecolor=["k" if i==1 else "w" for i in y],edgecolor="k")
plt.gca().set_xlabel("$x_1$")
plt.gca().set_ylabel("$x_2$")



#Wieso machen wir das?
def get_nor():
    X = np.array([[0,0], [1,0], [0,1], [1,1]])
    y = np.array([1, 0, 0, 0])
    return X,y

def get_or():
    X = np.array([[0,0], [1,0], [0,1], [1,1]])
    y = np.array([0, 0, 0, 1])
    return X, y

def get_and():
    X = np.array([[0,0], [1,0], [0,1], [1,1]])
    y = np.array([0, 0, 0, 1])
    return X, y

def get_xor():
    X = np.array([[0,0], [1,0], [0,1], [1,1]])
    y = np.array([0, 1, 1, 0])
    return X, y


fig, axs = plt.subplots(2,2,figsize=(6,6),dpi=300)
bool_input=[get_nor(),get_or(),get_and(),get_xor()]
bool_titles=["nor","or","and","xor"]

lr = 0.2
epochs = int(1e3)

for i, ax in enumerate(axs.flatten()): # von 2x2 wird 1x4 ?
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