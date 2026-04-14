import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv("train (1).csv")

print(df.head())
print(df.info())
print(df.describe())

df.fillna(method='ffill', inplace=True)
df = pd.get_dummies(df, drop_first=True)


df.hist(figsize=(10,8))
plt.show()

print(df.corr())

df['feature_sum'] = df.select_dtypes(include='number').sum(axis=1)