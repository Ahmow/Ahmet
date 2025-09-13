import pandas as pd
import glob
import os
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

language_column_by_year = {
    #'2011': 'Which languages are you proficient in?',
    '2012': 'Which languages are you proficient in?',
    '2013': 'Which of the following languages or technologies have you used significantly in the past year?',
    '2014': 'Which of the following languages or technologies have you used significantly in the past year?',
    #2015 nicht möglich
    '2016': 'tech_do',
    '2017': 'HaveWorkedLanguage',
    '2018': 'LanguageWorkedWith',
    '2019': 'LanguageWorkedWith',
    '2020': 'LanguageWorkedWith',
    '2021': 'LanguageHaveWorkedWith',
    '2022': 'LanguageHaveWorkedWith',
    '2023': 'LanguageHaveWorkedWith',
    '2024': 'LanguageHaveWorkedWith',
}



df_list=[]

for all_files in glob.glob(r"C:\Users\akoca\Desktop\AK\00_Projekte\Python\Einfuerung_Weiterbildung\fork\Python\Ahmet\Projektarbeit\stack_overflow_csv\*.csv"):
    jahr = os.path.basename(all_files)[:4]

    if jahr == '2011':
        encoding = 'utf-8'
    else:
        encoding = 'ISO-8859-1'

    if jahr not in language_column_by_year:
        continue

    col = language_column_by_year[jahr]
    df_temp = pd.read_csv(all_files,encoding=encoding, usecols=[col])
    df_temp.columns = df_temp.columns.str.strip()
    df_temp.rename(columns={col: 'language'}, inplace=True)
    df_temp['jahr'] = jahr
    df_temp["jahr"] = df_temp["jahr"].str.strip()
    df_temp['language'] = df_temp['language'].astype(str).str.split(';|,|\|')
    df_temp = df_temp.explode('language')
    df_temp['language'] = df_temp['language'].str.strip()
    df_temp = df_temp[df_temp['language'] != '']
    df_list.append(df_temp)


df = pd.concat(df_list, ignore_index=True)


count_jahr = df.groupby('jahr').size().reset_index(name='anzahl_gesamt_user')

count_language = df.groupby(['jahr','language']).size().reset_index(name='anzahl_user_sprache')

df_final = count_language.merge(count_jahr, on = 'jahr', how = 'left')

df_final['percent_language'] = (df_final['anzahl_user_sprache'] * 100) / df_final['anzahl_gesamt_user']



df_dicts = df_final.to_dict(orient="records")


class csv_dataframe(peewee.Model):
    jahr = peewee.IntegerField(null =True)
    language = peewee.CharField(null = True)
    anzahl_user_sprache = peewee.IntegerField(null = True)
    anzahl_gesamt_user = peewee.IntegerField(null = True)
    percent_language = peewee.FloatField(null = True)

    class Meta:
        database = backtest_db

backtest_db.create_tables([csv_dataframe])

with backtest_db.atomic():
    csv_dataframe.insert_many(df_dicts).execute()

