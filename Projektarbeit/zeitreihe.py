import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from Ahmet.Projektarbeit.csv_reading_v2 import csv_dataframe

df = pd.DataFrame(list(csv_dataframe.select().dicts()))
df['language'] = df['language'].astype(str).str.strip()
df['language'].replace(['', 'nan', 'None', 'NaN'], np.nan, inplace=True)
df = df.dropna(subset=['language'])



trend = {}
for language in df['language'].unique():
    df_lang = df[df['language'] == language].sort_values('jahr')
    x = df_lang['jahr'].values
    y = df_lang['percent_language'].values

    if len(x) > 2:
        m,_ = np.polyfit(x, y, 1)
        trend[language] = m
    else:
        trend[language] = None


df_trends = pd.DataFrame(list(trend.items()), columns = ['language', 'trend'])

df_trends = df_trends.sort_values('trend', ascending=False)



#popularitätsveränderung

df_sorted_pop = df.sort_values(['language', 'jahr'])
df_sorted_pop['pop'] = df_sorted_pop.groupby('language')['percent_language'].diff()


selected_languages = ['Rust', 'Python', 'JavaScript']  # z. B. nur ein paar
df_deltas_pop = df_sorted_pop[df_sorted_pop['language'].isin(selected_languages)]

plt.figure(figsize=(14, 6))
sns.lineplot(data=df_deltas_pop, x='jahr', y='pop', hue='language', marker='o')
plt.title('Jährliche Popularitätsveränderung ausgewählter Sprachen')
plt.ylabel('Delta in Prozentpunkten')
plt.grid(True)
plt.tight_layout()
plt.show()

#Welche Programmiersprachen in den letzten Jahren am stärksten an Nutzeranteilen gewonnen haben, 
# visualisiert über die Zeit.
top_10_languages = df_trends.head(10)['language'].tolist()
df_top10 = df[df['language'].isin(top_10_languages)]

plt.figure(figsize=(12, 8))
sns.lineplot(data=df_top10, x='jahr', y='percent_language', hue='language', marker='o')

plt.title('Top 10 Programmiersprachen nach Wachstumstrend')
plt.xlabel('Jahr')
plt.ylabel('% Nutzeranteil')
plt.legend(title='Sprache', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.grid(True)
plt.show()

#Flop 10

flop_10_languages = df_trends.tail(10)['language'].tolist()
df_flop10 = df[df['language'].isin(flop_10_languages)]

plt.figure(figsize=(12, 8))
sns.lineplot(data=df_flop10, x='jahr', y='percent_language', hue='language', marker='o')

plt.title('Flop 10 Programmiersprachen nach Wachstumstrend')
plt.xlabel('Jahr')
plt.ylabel('% Nutzeranteil')
plt.legend(title='Sprache', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.grid(True)
plt.show()


#Gesamtzuwachs (Differenz von letztem und erstem Jahr, absolut nicht prozent)(Welche Sprache hat absolut am meisten zugelegt)
growth = df.sort_values('jahr').groupby('language')['percent_language'].agg(['first', 'last'])
growth['diff'] = growth['last'] - growth['first']
growth_sorted = growth.sort_values('diff', ascending=False)

plt.figure(figsize=(12, 6))
sns.barplot(data=growth_sorted.head(10).reset_index(), x='language', y='diff')
plt.title('Top 10 Sprachen nach absolutem Wachstum')
plt.ylabel('Wachstum in Prozentpunkten')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#Negativwachstum
growth_neg = df.sort_values('jahr').groupby('language')['percent_language'].agg(['first', 'last'])
growth_neg['diff_neg'] = growth_neg['last'] - growth_neg['first']
growth_sorted_neg = growth_neg.sort_values('diff_neg', ascending=True)


plt.figure(figsize=(12, 6))
sns.barplot(data=growth_sorted_neg.head(10).reset_index(), x='language', y='diff_neg')
plt.title('Top 10 Sprachen nach absolutem negativem Wachstum')
plt.ylabel('Negativer Wachstum in Prozentpunkten')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


#Durchschnittlicher Nutzeranteil über die Jahre (Welche Sprache war insgesamt am populärsten)

mean_percent = df.groupby('language')['percent_language'].mean().sort_values(ascending=False)

plt.figure(figsize=(12, 6))
sns.barplot(x=mean_percent.head(10).index, y=mean_percent.head(10).values)
plt.title('Durchschnittlicher Nutzeranteil pro Sprache')
plt.ylabel('Durchschnittlicher Anteil (%)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#Volatilität (Standardabweichung der Prozentwerte)(wie stark eine Sprache in der Popularität schwankt.)

volatility = df.groupby('language')['percent_language'].std().sort_values(ascending=False)

plt.figure(figsize=(12, 6))
sns.barplot(x=volatility.head(10).index, y=volatility.head(10).values)
plt.title('Top 10 volatilste Sprachen')
plt.ylabel('Standardabweichung (%)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#Anteil im letzten Jahr (z. B. 2023)(Welche sprache ist gerade beliebt)
latest_year = df['jahr'].max()
latest = df[df['jahr'] == latest_year].sort_values('percent_language', ascending=False)
top10_latest = latest.head(10)

plt.figure(figsize=(8, 8))
plt.pie(
    top10_latest['percent_language'],
    labels=top10_latest['language'],
    autopct='%1.1f%%',
    startangle=140
)
plt.title(f'Top 10 Programmiersprachen im Jahr {latest_year}')
plt.axis('equal') 
plt.tight_layout()
plt.show()


#Ranking-Visualisierung (Top 10 pro Jahr)Ziel: Wer ist wann in den Top 10?
df['rank'] = df.groupby('jahr')['percent_language'].rank(ascending=False, method='first')
df_top10_ranked = df[df['rank'] <= 10]
pivot = df_top10_ranked.pivot(index='language', columns='jahr', values='rank')

plt.figure(figsize=(14, 6))
sns.heatmap(pivot, annot=True, cmap="YlGnBu", cbar_kws={'label': 'Ranking'})
plt.title('Top 10 Rankings pro Jahr')
plt.ylabel('Sprache')
plt.xlabel('Jahr')
plt.tight_layout()
plt.show()

#Bewegte Top 10 (Animation über Jahre)



#stärkster gewinner im jahr


df_sorted = df.sort_values(['language', 'jahr'])
df_sorted['sorted'] = df_sorted.groupby('language')['percent_language'].diff()


df_valid_pos = df_valid[df_valid['sorted'] > 0]

max_growth_per_year = df_valid_pos.loc[df_valid_pos.groupby('jahr')['sorted'].idxmax()]


plt.figure(figsize=(14, 6))
sns.barplot(data=max_growth_per_year, x='jahr', y='sorted', hue='language')
plt.title('Sprachen mit dem größten jährlichen Zuwachs')
plt.ylabel('Delta in Prozentpunkten')
plt.xticks(rotation=45)
plt.legend(title='Sprache', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

#größter verlierer im jahr
df_sorted_min = df.sort_values(['language', 'jahr'])
df_sorted_min['sorted'] = df_sorted_min.groupby('language')['percent_language'].diff()


df_valid_neg = df_valid_min[df_valid['sorted'] < 0]

max_min_per_year = df_valid_min.loc[df_valid_neg.groupby('jahr')['sorted'].idxmin()]


plt.figure(figsize=(14, 6))
sns.barplot(data=max_min_per_year, x='jahr', y='sorted', hue='language')
plt.title('Sprachen mit dem größten jährlichen Verlust')
plt.ylabel('Delta in Prozentpunkten')
plt.xticks(rotation=45)
plt.legend(title='Sprache', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()



#Prognose – Trend in die Zukunft

#Bewegte Top 10 (Animation über Jahre)

#pro Jahr die Gewinner- und Verlierersprache