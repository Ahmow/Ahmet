import pandas as pd
import glob
import os

# Pfad zu deinen CSV-Dateien
pfad = r"C:\Users\akoca\Desktop\AK\00_Projekte\Python\Einfuerung_Weiterbildung\fork\Python\Ahmet\Projektarbeit\stack_overflow_csv\*.csv"

for datei in glob.glob(pfad):
    jahr = os.path.basename(datei)[:4]
    if jahr == '2016':
        df_2016 = pd.read_csv(datei, usecols=['programming_ability'])
        print(df_2016)
        break 