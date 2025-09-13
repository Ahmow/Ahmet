import peewee
from playhouse.sqlite_ext import SqliteExtDatabase
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy.stats import zscore




#Tabelle(Aktien_ML) von der Datenbank übernehmen


backtest_db = SqliteExtDatabase(
    "backtest.db",
    pragmas={
        "journal_mode": "wal",  # WAL-mode.
        "cache_size": -64 * 1000,  # 64MB cache.
        "synchronous": 0,
    },
)  

class Aktien_ML(peewee.Model):
    Date = peewee.DateTimeField(column_name='Date', null=True)  # TIMESTAMP
    symbol = peewee.TextField(null=True)
    Adj_Close = peewee.FloatField(column_name='Adj Close', null=True)
    Close = peewee.FloatField(column_name='Close', null=True)
    High = peewee.FloatField(column_name='High', null=True)
    Low = peewee.FloatField(column_name='Low', null=True)
    Open = peewee.FloatField(column_name='Open', null=True)
    Volume = peewee.FloatField(column_name='Volume', null=True)
    

    class Meta:
        database = backtest_db
        table_name = 'Aktien_ML'
        primary_key = False# Let the OS manage syncing.



df = pd.DataFrame(list(Aktien_ML.select().dicts()))

df.set_index('Date', inplace=True)

print(df)


sns.set(style="whitegrid")

# plotting the adjusted close prices for each ticker over time
plt.figure(figsize=(15, 6))
for ticker in df['symbol'].unique():
    subset = df[df['symbol'] == ticker]
    plt.plot(subset.index, subset['Adj_Close'], label=ticker)

plt.title('Adjusted Close Prices Over Time')
plt.xlabel('Date')
plt.ylabel('Adjusted Close Price')
plt.legend()
plt.show()

# plotting the trading volume for each ticker over time
plt.figure(figsize=(15, 6))
for ticker in df['symbol'].unique():
    subset = df[df['symbol'] == ticker]
    plt.plot(subset.index, subset['Volume'], label=ticker)

plt.title('Trading Volume Over Time')
plt.xlabel('Date')
plt.ylabel('Volume')
plt.legend()
plt.show()

#anomaly detection

def detect_anomalies(df, column):
    df_copy = df.copy()

    # calculate Z-scores and add them as a new column
    df_copy['Z-score'] = zscore(df_copy[column])

    # find where the absolute Z-score is greater than 2 (common threshold for anomalies)
    anomalies = df_copy[abs(df_copy['Z-score']) > 2] #abs=absolut value
    return anomalies

anomalies_adj_close = pd.DataFrame()
anomalies_volume = pd.DataFrame()

for ticker in df['symbol'].unique():
    data_ticker = df[df['symbol'] == ticker]

    adj_close_anomalies = detect_anomalies(data_ticker, 'Adj_Close')
    volume_anomalies = detect_anomalies(data_ticker, 'Volume')

    # use concat instead of append
    anomalies_adj_close = pd.concat([anomalies_adj_close, adj_close_anomalies])
    anomalies_volume = pd.concat([anomalies_volume, volume_anomalies])

print(anomalies_adj_close.head())

#anomalie ploten


def plot_anomalies(ticker, anomalies_adj_close, anomalies_volume):
    # Filter the main and anomalies data for the given ticker
    data_ticker = df[df['symbol'] == ticker]
    adj_close_anomalies = anomalies_adj_close[anomalies_adj_close['symbol'] == ticker]
    volume_anomalies = anomalies_volume[anomalies_volume['symbol'] == ticker]

    # plotting
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))

    # adjusted close price
    ax1.plot(data_ticker.index, data_ticker['Adj_Close'], label='Adj_Close', color='blue')
    ax1.scatter(adj_close_anomalies.index, adj_close_anomalies['Adj_Close'], color='red', label='Anomalies')
    ax1.set_title(f'{ticker} Adjusted Close Price and Anomalies')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Adjusted Close Price')
    ax1.legend()

    # volume
    ax2.plot(data_ticker.index, data_ticker['Volume'], label='Volume', color='green')
    ax2.scatter(volume_anomalies.index, volume_anomalies['Volume'], color='orange', label='Anomalies')
    ax2.set_title(f'{ticker} Trading Volume and Anomalies')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Volume')
    ax2.legend()

    plt.tight_layout()
    plt.show()

# plot anomalies for each ticker
for ticker in df['symbol'].unique():
    plot_anomalies(ticker, anomalies_adj_close, anomalies_volume)




# consolidate anomalies for adjusted close prices and volumes
all_anomalies_adj_close = anomalies_adj_close[['symbol']].copy()
all_anomalies_adj_close['Adj Close Anomaly'] = 1  # indicator variable for anomalies

all_anomalies_volume = anomalies_volume[['symbol']].copy()
all_anomalies_volume['Volume Anomaly'] = 1  # indicator variable for anomalies

# pivot these dataframes to have one row per date and columns for each ticker, filling non-anomalies with 0
adj_close_pivot = all_anomalies_adj_close.pivot_table(index=all_anomalies_adj_close.index, columns='symbol',
                                                       fill_value=0, aggfunc='sum')

volume_pivot = all_anomalies_volume.pivot_table(index=all_anomalies_volume.index, columns='symbol',
                                                fill_value=0, aggfunc='sum')

# flatten the multi-level column index
adj_close_pivot.columns = adj_close_pivot.columns.get_level_values(1)
volume_pivot.columns = volume_pivot.columns.get_level_values(1)

# combine the two pivoted dataframes
combined_anomalies = pd.concat([adj_close_pivot, volume_pivot], axis=1, keys=['Adj Close Anomaly', 'Volume Anomaly'])

# calculate the correlation matrix for the anomalies
correlation_matrix = combined_anomalies.corr()

print(correlation_matrix)

# calculate the mean absolute Z-score for each stock as a risk indicator
adj_close_risk = anomalies_adj_close.groupby('symbol')['Z-score'].apply(lambda x: abs(x).mean())
volume_risk = anomalies_volume.groupby('symbol')['Z-score'].apply(lambda x: abs(x).mean())

# combine the risk scores from both price and volume anomalies
total_risk = adj_close_risk + volume_risk

# normalize the risk scores to get a relative risk rating from 0 to 1
risk_rating = (total_risk - total_risk.min()) / (total_risk.max() - total_risk.min())

print(risk_rating)