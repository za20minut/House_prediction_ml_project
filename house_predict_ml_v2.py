import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys

import kagglehub
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor


path = sys.argv[1]
print("Path to dataset files:", path)

df = pd.read_csv(path)
df = pd.get_dummies(df, drop_first=True)

X = df.drop("price", axis=1)
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = GradientBoostingRegressor(
    n_estimators=550,
    learning_rate=0.01,
    max_depth=3,
    subsample=0.6,
    min_samples_leaf=5,
    min_samples_split=10,
    max_features='sqrt',
    n_iter_no_change=20,
    validation_fraction=0.1,
    random_state=42
)

model.fit(X_train, y_train)
print(f"Model zatrzymał się po {model.n_estimators_} drzewach.")
pred = model.predict(X_test)

train_r2 = model.score(X_train, y_train)
test_r2 = model.score(X_test, y_test)

print("Train R2:", train_r2)
print("Test R2:", test_r2)



print("MAE:", mean_absolute_error(y_test, pred))
print("R2:", r2_score(y_test, pred))

plt.scatter(y_test, pred)
plt.xlabel("True price")
plt.ylabel("Predicted price")
plt.title("Prediction vs Reality")
plt.show()

errors = y_test - pred
plt.hist(errors, bins=30)
plt.title("Prediction error distribution")
plt.show()