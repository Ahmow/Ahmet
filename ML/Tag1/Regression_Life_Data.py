# -*- coding: utf-8 -*-
"""
Created on Mon May 12 19:19:19 2025

@author: swett
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split #teilt daten in test und train auf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer#Füllt fehlende Werte (z. B. NaNs) mit z. B. dem Mittelwert auf
from sklearn.preprocessing import LabelEncoder #Wandelt Textdaten in Zahlen um

from sklearn.linear_model import Ridge, Lasso, LinearRegression #Modelle zur vorhersage
from sklearn.ensemble import RandomForestRegressor #Ein Modell, das viele Entscheidungsbäume kombiniert (Ensemble-Methode)
from sklearn.metrics import mean_squared_error, r2_score #RMSE (Root Mean Squared Error) , R² Score

from xgboost import XGBRegressor #Modell für strukturierte Daten (Boosting-Algorithmus)
import shap #Zeigt welche Features (Spalten) das Modell beeinflussen

from sklearn.model_selection import RandomizedSearchCV #Probiert viele Kombinationen von Modell-Einstellungen (Hyperparametern) aus und sucht die beste



#%%
# =====================================================================
# Lineare Regression  
# Preprocessing
# 
# =====================================================================

df = pd.read_csv(r"C:\Users\akoca\Desktop\AK\00_Projekte\Python\Einfuerung_Weiterbildung\fork\Python\Ahmet\Maschinelles_Lernen\Life_Data.csv")
df.head() # die ersten 5 Zeilen der Tabelle

total_missing = df.isnull().sum().sum()
#es wird zweimal summiert, 1. sum = wie viele Null pro spalte, 2. sum = wie viele Null insgesamt in im df
print(f"Total missing values in dataset: {total_missing}\n")

missing_per_column = df.isnull().sum().sort_values(ascending=False)
print("Missing values per column:")
print(missing_per_column)

#%%

# =====================================================================
# Lineare Regression  
# Correlation Matrix
# 
# =====================================================================

# Drop non-informative or non-numeric columns
df = df.drop(['Country', 'Year'], axis=1) #axis=1 bedeutet entferne spalten 0 wäre zeilen

# Encode categorical column 'Status'
le = LabelEncoder() #text zu zahlen
df['Status'] = le.fit_transform(df['Status']) #Maschinen können nicht mit Text rechnen, also müssen wir Text in Zahlen übersetzen.

# Impute missing values with mean
imputer = SimpleImputer(strategy='mean') #Maschinen können nicht mit leeren Feldern rechnen/ Mittelwert der Spalte
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
#fit_Transform = Mittelwert pro spalte + fülle NaN's mit dem Mittelwert pro spalte

# Correlation matrix
plt.figure(figsize=(14, 10))
corr = df_imputed.corr() # korrelation berechnen und Korrelationsmatrix erstellen.
sns.heatmap(corr, cmap='coolwarm', square=True)
plt.title("Correlation Heatmap")
plt.show()

# Top correlations with Life Expectancy
life_corr = corr['Life expectancy '].sort_values(ascending=False)
print("Top features affecting Life Expectancy:\n", life_corr)

#%%
# =====================================================================
# Lineare Regression  
# Multiple Regression Models  
# Evaluation
# 
# =====================================================================


X = df_imputed.drop("Life expectancy ", axis=1)
y = df_imputed["Life expectancy "]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#randome_State immer gleich , weil die Zufallsaufteilung immer gleich bleiben soll.

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(),
    "Lasso Regression": Lasso(),
    "Random Forest": RandomForestRegressor(random_state=42),
    "XGBoost": XGBRegressor(random_state=42, verbosity=0)
}
#Das Model (models) ist sozusagen unsere Maschine die Lernen soll, die einzelnen attribute sind die verschiedenen
# Methoden oder Maschin- learning-Modelle, die wir in den nächsten schritten "trainieren" müssen.

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    results.append({
        "Model": name,
        "RMSE": round(rmse, 2),# round , rundet die zahlen auf eine bestimmte nachkommastelle
        "R² Score": round(r2, 4)
    })

# Display comparison
results_df = pd.DataFrame(results).sort_values(by="RMSE")
print(results_df)


#%%

# =====================================================================
# Lineare Regression  
# Visualisation
# =====================================================================

best_model = RandomForestRegressor(random_state=42)
best_model.fit(X_train, y_train)
y_pred_best = best_model.predict(X_test)

# Scatter Plot: Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred_best, alpha=0.6, color='green')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Life Expectancy")
plt.ylabel("Predicted Life Expectancy")
plt.title("Actual vs Predicted Life Expectancy (Best Model)")
plt.grid(True)
plt.show()


#%%

# =====================================================================
# Lineare Regression  
# Validation
# =====================================================================

#Neue df wird erstellt 
comparison_df = pd.DataFrame({
    "Actual Life Expectancy": y_test.values, #echtdaten , nur die Rohwerte werden berücksichtigt (value)
    "Predicted Life Expectancy": y_pred_best #vorhergesagtte werde von best_model
}).reset_index(drop=True) #Entfernt den alten Index und erstellt einen neuen

# Show first 10 samples
comparison_df_sample = comparison_df.head(10)
print(comparison_df_sample)



comparison_df_sample.plot(kind='bar', figsize=(12, 6))
plt.title("Sample Prediction Comparison (Best Model)")
plt.ylabel("Life Expectancy")
plt.xticks(rotation=0)
plt.legend(loc="upper left")
plt.tight_layout()
plt.show()

#%%

# =====================================================================
# Lineare Regression  
# Shap - Modell Erklärbarkeit
# =====================================================================
#warum ein Modell bestimmte Vorhersagen trifft

shap.initjs() #Das lädt JavaScript-Komponenten, damit die SHAP-Grafiken interaktiv im Jupyter Notebook angezeigt werden können.

explainer = shap.TreeExplainer(best_model) # es benötigt einen explainer und treeexplainer ist speziell für Baum basierte Modelle geeignet.
#Der Explainer versteht, wie das Modell Entscheidungen trifft, um sie dann verständlich zu machen.


# Compute SHAP values for the test set
shap_values = explainer.shap_values(X_test)
#jetzt wird berechnet, wie viel jedes Feature zur Vorhersage beigetragen hat

# Summary plot (bar)
shap.summary_plot(shap_values, X_test, plot_type="bar")

#%%

# =====================================================================
# Lineare Regression  
# Plot for a Single Prediction
# SHAP Swarm Plot (Beeswarm Plot)
# =====================================================================

i = 5 #wir wählen den 6. eintrag
force_plot = shap.force_plot(explainer.expected_value, shap_values[i], X_test.iloc[i])
#explainer.expected_value = Die durchschnittlich vorhergesagte Lebenserwartung aller Daten im Trainingsset (Baseline-Wert).
#shape_values[i] = Die Einflüsse der einzelnen Features auf die Vorhersage für das 6. Datenpunkt.
#x_test.iloc[i]= Die konkreten Feature-Werte dieses Datenpunkts.
shap.save_html("Regression/force_plot.html", force_plot)
shap.summary_plot(shap_values, X_test, plot_type="dot")  # 'dot' is swarm

#%%
# =====================================================================
# Lineare Regression  
# Hyperparameter Tuning of Best Model
# =====================================================================
#Einstellungen für Modell Random forrest
# Define parameter grid
param_grid = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['auto', 'sqrt']
}

# Create base model
rf = RandomForestRegressor(random_state=42)

# Randomized search
random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=20,
    cv=5,
    verbose=2,
    n_jobs=-1,
    scoring='neg_mean_squared_error',
    random_state=42
)

# Fit
random_search.fit(X_train, y_train)

# Best estimator
best_rf = random_search.best_estimator_
print("Best Parameters:", random_search.best_params_)

#%%

# Predict
y_pred_tuned = best_rf.predict(X_test)

# Metrics
rmse_tuned = np.sqrt(mean_squared_error(y_test, y_pred_tuned))
r2_tuned = r2_score(y_test, y_pred_tuned)

print(f"Tuned RMSE: {rmse_tuned:.2f}")
print(f"Tuned R² Score: {r2_tuned:.4f}")










