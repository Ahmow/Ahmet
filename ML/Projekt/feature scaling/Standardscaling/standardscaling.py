


import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, auc, accuracy_score, f1_score


#1. Daten analysieren bzw. erkunden
    # - Was für typen haben die spalten z.B. nummerisch etc?
    # - Hat die spalle NULL's
    # - Wie sehen die Wertebereiche aus? Min, Max,Std, Mittelwert
    # - duplikate erfassen

df = pd.read_csv(r"C:\Users\akoca\Desktop\AK\00_Projekte\Python\Einfuerung_Weiterbildung\fork\Python\Ahmet\ML\Projekt\feature scaling\Standardscaling\diabetes.csv")

#typen der Spalten
print(df.info())

# Wertebereiche wie std,min, max, mean usw.
print(df.describe())

#missing values oder NULL's
missing_values = df.isnull().sum()
print(f"missing_values: {missing_values}" )

#duplikate erfassen
duplicate_rows = df[df.duplicated()]
print(f"duplicate rows: {duplicate_rows}")

#2.Ziel definieren. In diesem Fall möchte ich diabetes vorhersagen
#das heißt, y=Ziel, x=parameter, die mir dabei helfen die vorhersage festzustellen

x = df.drop("Outcome", axis=1)
y= df["Outcome"]


#3 . Aufteilen der Test- und Trainingsdaten

x_train,x_test,y_train, y_test = train_test_split(x,y, test_size=0.20,random_state=42)

#4. standardscaler anwenden

scaler= StandardScaler()
#möglichkeiten
#scaler.fit() =Schaut sich nur die Daten an, um Mittelwert und Standardabweichung zu merken (aber verändert nichts!)
#sclaer.tranform() =Nutzt die gemerkten Werte aus fit() und skaliert damit die Daten.
#sclaer.fit_trasnform() =Kombiniert beides in einem Schritt: fit() + transform() auf denselben Daten

##################  WICHTIG  !!!!! = Testdaten NUR transformieren!!! #################################

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)



#5. Ein Modell aussuchen, in diesem Fall = linieale regression

lrm = LogisticRegression()
lrm.fit(x_train_scaled,y_train)


#prediction

y_predict = lrm.predict(x_test_scaled)



print(confusion_matrix(y_test, y_predict))
print(classification_report(y_test, y_predict))
print("Accuracy:", accuracy_score(y_test, y_predict))


ConfusionMatrixDisplay.from_estimator(lrm, x_test_scaled, y_test, cmap="Blues")
plt.text(0, -0.2, 'TN\n(kein Diabetes, korrekt)', ha='center', va='top', color='black')
plt.text(0, 1.2, 'FP\n(Modell sagt Diabetes)', ha='center', va='top', color='black')
plt.text(1, -0.2, 'FN\n(Modell sagt kein Diabetes)', ha='center', va='top', color='black')
plt.text(1, 1.2, 'TP\n(Diabetes, korrekt)', ha='center', va='top', color='black')

plt.title("Confusion Matrix")
plt.show()


# Plotting the ROC Curve

print('ROCAUC score:',roc_auc_score(y_test, y_predict)) # <0,5= schlechter als Raten, 0,5 = reines Raten, 1.0=perfekt 
print('Accuracy score:',accuracy_score(y_test, y_predict)) #Gibt an, wie viele Vorhersagen insgesamt korrekt, Beispiel: 80 von 100 richtig → Accuracy = 0.80
print('F1 score:',f1_score(y_test, y_predict)) #F1-Score ist der harmonische Mittelwert von Precision und Recall 1.0 =sehr gut, <0,5 sehr schwach
#bei seltenen Klassen ( z.B. nur 10% haben Diabetes), kann ein F1-Score von 0,65 schon recht gut sein. 

y_probs = lrm.predict_proba(x_test_scaled)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_probs)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.show()
