# Pythonscript zu Jupytext 
jupytext --to notebook <name_of_script_file>.py


#VISUALISIERUNG IN JUPYTER
#%matplotlib inline: IPython-Magic (kein Standard-Python). Sorgt in Jupyter dafür, dass Plots direkt unter der Zelle erscheinen.
#%config InlineBackend.figure_formats = ['svg']: Stellt das Plot-Ausgabeformat auf SVG (vektorbasiert, scharf skalierbar).
%matplotlib inline
%config InlineBackend.figure_formats = ['svg']



#LIBRARYS
import numpy as np  # Vektor-/Matrix-Rechnen, Zufallszahlen, Log/Exp usw.
import matplotlib
import matplotlib.pyplot as plt  # Plotten (Figuren, Achsen, Linien…).
from matplotlib import cm # Farbkarten (colormaps)
from matplotlib.colors import colorConverter, ListedColormap #Farben manipulieren bzw. eigene Colormaps bauen.
import seaborn as sns  # Styling/Komfort fürs Plotten.
import torch as T #pytorch für deep learning



################################# NUMPY #########################################################################
#es werden random zahlen von der anzahl nb_of_samples_per_class generiert. 
# erzeugt zufalls zahlen einer Standardnormalverteilung, meistens von -2 zu 2 , weil µ = 0 ist µ=mittelwert
#Beispiel nb_of_samples_per_class =2
#   (0,1)
#   (1,1)
#red_mean kann den vektor verschieben. 
x_red = np.random.randn(nb_of_samples_per_class, 2) + red_mean

#Einträge werden vertikal zusammengebracht, "untereinander geklebt", Wenn wir nun das Beispiel von oben nehmen und zwei Matritzen haben je 20x2 
# wird mit vstack die Matritzen zusammen geklebt zu einer 40x2 Matrix.
np.vstack()

#somit kann man einen Vektor/matrix etc zu 1 oder 0 klassifizieren
np.zeros
np.ones

#Exponentialfunktion
np.exp

#.dot = Skalarprodukt (Matrixmultiplikation).
x.dot()

#gleichmäßig verteilte Zahlen in einem bestimmten Intervall zu erzeugen.
np.linspace(-4, 4, num=100)#erzeugt 100 gleichmäßig verteilte Werte von –4 bis 4

# 2D- oder mehrdimensionale Gitterpunkte aus zwei oder mehr 1D-Arrays zu erzeugen. Sie wird häufig für mathematische Funktionen, Visualisierung und Simulationen verwendet.
np.meshgrid()

#die volle Länger variable entlang , n= 20 , range(n) -> heißt 0,1,2 usw. 
range()

#wird zu einer matrix
np.asmatrix()

#lädt Datei aus einer Textdaeit
np.loadtxt()
#Beispiel
all_xy = np.loadtxt(src_file, usecols=range(785),
      delimiter="\t", comments="#", dtype=np.float32)

#src_file ist der Dateiname, z. B. "mnist_train_1000.txt".
#np.loadtxt liest die Datei ein:
# usecols=range(785) → Spalten 0–784 (784 Pixel + 1 Label).
# delimiter="\t" → Spalten sind durch Tab getrennt.
# comments="#" → Zeilen, die mit # anfangen, werden ignoriert.
# dtype=np.float32 → Werte als 32-bit Floats.

# Basisklasse von pytorch, Sie verlang zwei Methoden __len__ (wie viele Elemente im Datensatz sind) und __getitem__ (wie man ein einzelnes element erhaltet)
class MNIST_Dataset(T.utils.data.Dataset): 
    

#f-String in Python (fügt Werte in einen String ein).
f'' 
#=sagt Matplotlib: „Zeichne den Text im LaTeX-Mathematikstil“.
'$..$'