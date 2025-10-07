import pandas as pd
import matplotlib.pyplot as plt

# -----------------------
# 1. load data
# -----------------------
maintenance = pd.read_excel("C:\Users\akoca\Desktop\Projekt_2025\weiterbildung\maintenancepo-truck.xlsx")
stub = pd.read_excel("C:\Users\akoca\Desktop\Projekt_2025\weiterbildung\stub-data.xlsx")
finance = pd.read_excel("C:\Users\akoca\Desktop\Projekt_2025\weiterbildung\truck-finance.xlsx")
odometer_week = pd.read_excel("C:\Users\akoca\Desktop\Projekt_2025\weiterbildung\truck-odometer-data-week.xlsx")
truckpaper = pd.read_excel("C:\Users\akoca\Desktop\Projekt_2025\weiterbildung\truck-paper.xlsx")
distance = pd.read_excel("C:\Users\akoca\Desktop\Projekt_2025\weiterbildung\vehicle-distance-traveled.xlsx")

# -----------------------
# 2. Aggregationen vorbereiten
# -----------------------

# Reparaturkosten je Truck
repair_costs = maintenance.groupby("unit_id")["amount"].sum().reset_index()
repair_counts = maintenance.groupby("unit_id")["amount"].count().reset_index().rename(columns={"amount":"repair_count"})
repairs = pd.merge(repair_costs, repair_counts, on="unit_id", how="outer")

# Einnahmen aus Stub-Daten
stub_sum = stub.groupby("TRUCK")["TRUCK CHARGE"].sum().reset_index().rename(columns={"TRUCK":"unit_id", "TRUCK CHARGE":"total_revenue"})

# Gefahrene Kilometer
miles = distance.groupby("unit_id")["distance"].sum().reset_index().rename(columns={"distance":"miles_driven"})

# -----------------------
# 3. Master Tabelle bauen
# -----------------------
master = finance[["unit_id","ownership_type","monthly_payment","purchase_amount","odometer","fair_market_value"]]

# Reparaturen hinzufügen
master = pd.merge(master, repairs, on="unit_id", how="left")

# Einnahmen hinzufügen
master = pd.merge(master, stub_sum, on="unit_id", how="left")

# Kilometer hinzufügen
master = pd.merge(master, miles, on="unit_id", how="left")

# Fehlende Werte mit 0 auffüllen
master = master.fillna(0)

# -----------------------
# 4. Entscheidungslogik (einfach)
# -----------------------
def decide(row):
    if row["miles_driven"] < 5000:   # sehr wenig gefahren → prüfen
        return "Inspect"
    if row["repair_count"] > 5:      # viele Reparaturen → verkaufen
        return "Sell"
    if row["fair_market_value"] > row["purchase_amount"]:  # Wert > Kaufpreis → verkaufen
        return "Sell"
    return "Keep"

master["decision"] = master.apply(decide, axis=1)

# -----------------------
# 5. Ergebnis speichern
# -----------------------
master.to_excel("truck_decision_table.xlsx", index=False)

print(master.head())

# -----------------------
# 6. Visualisierungen
# -----------------------

# 1) Einnahmen vs. Reparaturkosten
plt.figure(figsize=(10,6))
plt.bar(master["unit_id"], master["total_revenue"], label="Revenue ($)", alpha=0.7)
plt.bar(master["unit_id"], master["amount"], label="Repair Costs ($)", alpha=0.7)
plt.xlabel("Truck ID")
plt.ylabel("Amount ($)")
plt.title("Revenue vs. Repair Costs per Truck")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("chart_revenue_vs_repairs.png")
plt.show()

# 2) Kilometer vs. Reparaturkosten
plt.figure(figsize=(10,6))
plt.scatter(master["miles_driven"], master["amount"], c="red", alpha=0.6)
plt.xlabel("Miles Driven")
plt.ylabel("Repair Costs ($)")
plt.title("Miles Driven vs. Repair Costs")
plt.tight_layout()
plt.savefig("chart_miles_vs_repairs.png")
plt.show()

# 3) Entscheidung pro Truck
plt.figure(figsize=(10,6))
decision_counts = master["decision"].value_counts()
decision_counts.plot(kind="bar", color=["green","orange","red"])
plt.title("Decision Distribution")
plt.ylabel("Number of Trucks")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("chart_decision_distribution.png")
plt.show()

# 4) Vergleich: Kaufpreis vs. Marktwert
plt.figure(figsize=(10,6))
plt.bar(master["unit_id"], master["purchase_amount"], label="Purchase Amount", alpha=0.7)
plt.bar(master["unit_id"], master["fair_market_value"], label="Fair Market Value", alpha=0.7)
plt.xlabel("Truck ID")
plt.ylabel("Value ($)")
plt.title("Purchase Amount vs. Current Market Value")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("chart_purchase_vs_market.png")
plt.show()
