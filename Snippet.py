



###############################################################################################################################################
###########################################   PYTHON ##########################################################################################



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








###############################################################################################################################################
#############################################################  POSTGRESQL #####################################################################



'ARRAY_AGG' 

job_id	Employees ID
AC_ACCOUNT	206
AC_MGR	205
AD_ASST	200
AD_PRES	100
AD_VP	101 ,102
FI_ACCOUNT	110 ,113 ,111 ,109 ,112 #<----- ARRAY_AGG hilft dir dabei mehrere Attribute in eine Spalte zu aggregieren. 

'update and set'

#Updating the employees table
UPDATE employees 
#Setting the phone_number column to replace '124' with '999' where phone_number contains '124'
SET phone_number = REPLACE(phone_number, '124', '999') 
#Applying the update only to rows where phone_number contains '124'
WHERE phone_number LIKE '%124%';


'LPAD'
#This SQL query retrieves job IDs along with formatted maximum and minimum salaries from the jobs table.

SELECT job_id, # Selects the job_id column
LPAD(trim(to_char(max_salary,'9999999')),7,'*') "Max Salary", #Formats the maximum salary column with padding and asterisks
LPAD(trim(to_char(min_salary,'9999999')),7,'*') "Min Salary" #Formats the minimum salary column with padding and asterisks
FROM jobs; #Specifies the table from which to retrieve data, in this case, the jobs table

# Explanation:

# This SQL query retrieves job IDs along with formatted maximum and minimum salaries from the jobs table.
# The SELECT statement selects the job_id column along with formatted maximum and minimum salaries.
# The LPAD() function left-pads the formatted salary values with asterisks to a total width of 7 characters.
# The trim() function removes leading and trailing spaces from the formatted salary values.
# The to_char() function converts the numeric salary values to character strings with the specified format '9999999'.
# max_salary and min_salary are assumed to be numeric columns storing salary values.
# The result set will contain the job ID, maximum salary, and minimum salary for each job from the jobs table, with the salaries formatted and padded with asterisks.


'To_char' 
#To Character
to_char(hire_date,'yyyy mm dd')


'UPPER'
#Beispiel
WHERE first_name = UPPER(first_name); # Es werden nur die first_name gesucht, die komplett großgeschrieben sind


'RIGHT'
# This SQL query retrieves the last 4 digits of the phone numbers of employees and labels the column as "Ph.No.".
#Damit kann man zumBeispiel sagen, dass das Program rechts anfangen soll zu zählen und je nach angegebener Nummer die Zahl oder den string abschneidet
#Beispiel in diesem Falle 4. Die Telefonnummer ist 123456789. Das Ergebnis ist = 6789
SELECT 
RIGHT(phone_number, 4) as "Ph.No." #Retrieves the last 4 digits of the phone numbers and labels the column as "Ph.No."
FROM employees; ä Specifies the table from which to retrieve data, in this case, the employees table



'length'
min(length(street_address)) # die minimum Länge einer spalte. In diesem Fall street_adress. Kann man benutzen falls etwas nicht länger als die minimum länge sein soll







