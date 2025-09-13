import peewee
from playhouse.sqlite_ext import SqliteExtDatabase
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.cluster import KMeans
import mplfinance as mpf
import numpy as np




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

symbol='AAPL'
df=df[df['symbol'] == symbol]

print(df)

#temp = df_new["Close"].values
prices =df["Close"].values.reshape(-1,1)

kmeans = KMeans(n_clusters=2)
kmeans.fit(prices)

cluster = kmeans.predict(prices)


plt.figure(figsize=(14,7))
# for ticker in df['symbol'].unique():
#     subset=df[df['symbol'] == ticker]
#     print(subset)

plt.scatter(x=df.index, y=prices, c=cluster, cmap='rainbow', s=20)
plt.title(f"price k-means clusters for {symbol}")
plt.show()


# Peak and Through

df['Peak'] = df['High'].where((df["High"]> df["High"].shift(1)) & (df["High"]>df["High"].shift(-1)))
df["Through"] = df['Low'].where((df['Low'] < df['Low'].shift(1)) & (df['Low'] < df['Low'].shift(-1)))

#plot
plt.figure(figsize=(14,7))
plt.plot(df.index, df['Close'], label='close', color= 'blue')
plt.scatter(df.index, df['Peak'], marker='^', color='green', label= 'Peak', s=50) #s=50 =size
plt.scatter(df.index, df['Through'], marker='v', color= 'red', label= 'Through', s=50)
plt.title('Stock Price with Identified Peaks and Troughs')
plt.xlabel('Date')
plt.ylabel('Price')
plt.grid(False)
plt.tight_layout()
plt.show()


#mplfinance plot candelsticks

ap1= mpf.make_addplot(df['Peak'], type='scatter', markersize = 100, marker= '^', label='Peak')
ap2= mpf.make_addplot(df['Through'], type='scatter', markersize = 100, marker= 'v', label='Through')

#plot everything together
mpf.plot(df, type='candle', style='charles', title='{symbol} candlestick chart', ylabel= 'Price', addplot=[ap1,ap2],
         volume=True,figsize=(20,7)) #volume=unter dem Candlestick-Chart ein separates Volumen-Chart


#identifziere peaks und through
combined_= [peak if pd.notna(peak) else trough for peak, trough in zip(df['Peak'], df['Through']) if pd.notna(peak) or pd.notna(trough)]
# peak, wenn peak nicht NULL ist ansonsten trough, Loop= zip(df['Peak'], df['Through']) = ein Tupel (Peak, Trough) aber nur wenn eines von beiden Null ist

combined_= np.array(combined_).reshape(-1,1) #array besser geeigent für ML bzw. mathematische prozesse

combined = [peak if pd.notna(peak) else trough for peak, trough in zip(df['Peak'], df['Through'])]

kmeans= KMeans(n_clusters=2)
kmeans.fit(combined_)

clusters = kmeans.predict(combined_)

aligned_clusters = []
count = 0

for i in combined:
    if pd.notna(i):
        aligned_clusters.append(clusters[count] if count < len(clusters) else np.nan)
        count += 1
    else:
        aligned_clusters.append(np.nan)


aligned_clusters = np.array(aligned_clusters).reshape(-1,1)


k = 2
min_max = {}
for i in range(k):
    min_max[i] = [np.min(combined_[clusters==i]), np.max(combined_[clusters==i])]
print(min_max)

plt.figure(figsize=(14,7))
plt.plot(df['Close'], label="Price Action", color='blue')
for i in range(k):
    plt.axhline(y=min_max[i][0], color="g" , linestyle='--', label=f"Min Level {i+1}")
    plt.axhline(y=min_max[i][1], color="r" , linestyle='--', label=f"Max Level {i+1}")
plt.scatter(x=df.index, y=combined, c=aligned_clusters, cmap='rainbow', s=20)
plt.title(f"Support and Resistance Levels for AAPL")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
plt.show()