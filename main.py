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


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X = df.drop(columns=[df.columns[-1]])
y = df[df.columns[-1]]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

from sklearn.metrics import mean_squared_error

y_pred = model.predict(X_test)
print("MSE:", mean_squared_error(y_test, y_pred))