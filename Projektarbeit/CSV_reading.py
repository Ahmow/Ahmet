import pandas as pd
import glob
import os
import csv
import peewee
from playhouse.sqlite_ext import SqliteExtDatabase


backtest_db = SqliteExtDatabase(
    r"C:\Users\akoca\Desktop\AK\00_Projekte\Python\Einfuerung_Weiterbildung\fork\Python\Ahmet\backtest.db",
    pragmas={
        "journal_mode": "wal",  # WAL-mode.
        "cache_size": -64 * 1000,  # 64MB cache.
        "synchronous": 0,
    },
)  

all_files= glob.glob(r"C:\Users\akoca\Desktop\AK\00_Projekte\Python\Einfuerung_Weiterbildung\fork\Python\Ahmet\Projektarbeit\stack_overflow_csv\*.csv")

desired_col = ["Which languages are you proficient in?", 
               "Which of the following languages or technologies have you used significantly in the past year?",
               "programming_ability",
               "HaveWorkedLanguage",
               "LanguageWorkedWith",
               "LanguageHaveWorkedWith"
               ]

df_app = []
for df_col in all_files:
    csv_cols = next(csv.reader(open(df_col)))
    cols = []
    for col in desired_col:
        if col in csv_cols:
            cols.append(col)
    if cols:
        df_temp = pd.read_csv(df_col,encoding='ISO-8859-1', usecols=cols)
        df_temp.columns = df_temp.columns.str.strip() 
        filename = os.path.basename(df_col)
        jahr = filename[:4]
        df_temp["jahr"] = jahr
        df_temp["jahr"] = df_temp["jahr"].str.strip()
        df_app.append(df_temp)

df = pd.concat(df_app)




# print(df["jahr"].unique())
# print(df["jahr"].dtype)
# print(df.columns)
print("bis hierher bin ich gekommen")


df.rename(columns={
    "Which languages are you proficient in?": "language1",
    "Which of the following languages or technologies have you used significantly in the past year?": "language2",
    "programming_ability": "language3",
    "LanguageWorkedWith": "language4",
    "LanguageHaveWorkedWith": "language5",
    "HaveWorkedLanguage": "language6"
}, inplace=True)


count_jahr = df.groupby('jahr').size().reset_index(name='anzahl_gesamt_user')

# df_merge = df.merge(count_jahr, on = 'jahr', how = 'left')




df_melted = df.melt(
    id_vars=['jahr'], 
    value_vars=['language1', 'language2', 'language3', 'language4', 'language5', 'language6'],
    var_name='language_spalte',
    value_name='language_wert'
)

df_melted['language_wert'] = df_melted['language_wert'].astype(str).str.split(';|,|\|')
df_melted = df_melted.explode('language_wert')
df_melted['language_wert'] = df_melted['language_wert'].str.strip()

count_language = df_melted.groupby(['jahr','language_wert']).size().reset_index(name='anzahl_user_sprache')

df_final = count_language.merge(count_jahr, on = 'jahr', how = 'left')



df_final['percent_language'] = df_final['Anzahl'] / df.groupby('jahr')['count_language'].transform('sum') * 100
# df = df.where(pd.notnull(df), None)
# df = df.replace("nan", None)
df_dicts = df.to_dict(orient="records")


class csv_dataframe(peewee.Model):
    jahr = peewee.CharField(null =True)
    language1 = peewee.CharField(null = True)
    language2 = peewee.CharField(null = True)
    language3 = peewee.CharField(null = True)
    language4 = peewee.CharField(null = True)
    language5 = peewee.CharField(null = True)
    language6 = peewee.CharField(null = True)
    count_jahr = peewee.IntegerField(null = True)

    class Meta:
        database = backtest_db

backtest_db.create_tables([csv_dataframe])

with backtest_db.atomic():
    csv_dataframe.insert_many(df_dicts[:10]).execute()


print("zweiter meilenstein")


# df_temp = pd.read_csv(r"C:\Users\akoca\Desktop\AK\00_Projekte\Python\Einfuerung_Weiterbildung\fork\Python\Ahmet\Projektarbeit\stack_overflow_csv\2011 Stack Overflow Survey Results.csv", encoding='ISO-8859-1')

# print(df_temp["Which languages are you proficient in?"])



# import os
# import pandas as pd

# all_files = glob.glob("animals/*.csv")
# df = pd.concat((pd.read_csv(f) for f in all_files))
# print(df)
# 2011 which languages are you proficient in?
# 2012 which languages are you proficient in?
# 2013 Which of the following languages or technologies have you used significantly in the past year?
# 2014 Which of the following languages or technologies have you used significantly in the past year?
# 2016 programming_ability
# 2015 nicht möglich
# 2017 HaveWorkedLanguage oder WantWorkLanguage
# 2018 LanguageWorkedWith
# 2019 LanguageWorkedWith
# 2020 LanguageWorkedWith
# 2021 LanguageHaveWorkedWith
# 2022 LanguageHaveWorkedWith
# 2023 LanguageHaveWorkedWith
# 2024 LanguageHaveWorkedWith

# insgesamt 694580 einträge(reihen)
# 4167479


#todo
#Fehlende oder ungültige Werte in jahr - deshabl Anzahl_gesamt weniger als Gesamtanzahl
# csv 2011 wird nicht eingelesen
# plot muss geschlossen werden, damit der nächste sich öffnet