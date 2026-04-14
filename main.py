import pandas as pd

df = pd.read_csv("train (1).csv")

print(df.head())
print(df.info())
print(df.describe())

df.fillna(method='ffill', inplace=True)
df = pd.get_dummies(df, drop_first=True)