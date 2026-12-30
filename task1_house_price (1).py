# Task 01: Predict house prices with linear regression
# Put train.csv and test.csv (from Kaggle) in the same folder as this file.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ["GrLivArea", "BedroomAbvGr", "TotalBath"]


def prepare(df):
    """Combine full and half bathrooms (above ground and basement)."""
    df = df.copy()
    baths = df[["FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"]].fillna(0)
    df["TotalBath"] = (baths["FullBath"] + baths["BsmtFullBath"]
                       + 0.5 * (baths["HalfBath"] + baths["BsmtHalfBath"]))
    return df


train = prepare(pd.read_csv("train.csv"))
test = prepare(pd.read_csv("test.csv"))

X, y = train[FEATURES], train["SalePrice"]
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression().fit(X_train, y_train)
pred = model.predict(X_val)

print(f"MAE : {mean_absolute_error(y_val, pred):,.0f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_val, pred)):,.0f}")
print(f"R2  : {r2_score(y_val, pred):.3f}")
print(f"\nIntercept: {model.intercept_:,.0f}")
for name, coef in zip(FEATURES, model.coef_):
    print(f"{name}: {coef:,.2f}")

plt.scatter(y_val, pred, alpha=0.5)
limits = [y_val.min(), y_val.max()]
plt.plot(limits, limits, "r--")
plt.xlabel("Actual price")
plt.ylabel("Predicted price")
plt.title("Actual vs predicted house prices")
plt.savefig("actual_vs_predicted.png", dpi=150)

# Train on all the data, then predict the test set
model.fit(X, y)
submission = pd.DataFrame({"Id": test["Id"],
                           "SalePrice": model.predict(test[FEATURES].fillna(0))})
submission.to_csv("submission.csv", index=False)
print("\nSaved submission.csv and actual_vs_predicted.png")
