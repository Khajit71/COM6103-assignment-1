import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from pathlib import Path

Path("output").mkdir(exist_ok=True)

columns = [
    "symboling", "normalized_losses", "make", "fuel_type", "aspiration",
    "num_doors", "body_style", "drive_wheels", "engine_location",
    "wheel_base", "length", "width", "height", "curb_weight",
    "engine_type", "num_cylinders", "engine_size", "fuel_system",
    "bore", "stroke", "compression_ratio", "horsepower", "peak_rpm",
    "city_mpg", "highway_mpg", "price"
]
data = pd.read_csv("data/imports-85.data", names=columns, na_values="?")
print("Original shape:", data.shape)
print(data[["make", "aspiration", "engine_size", "price"]].head())
print("Missing values in original data:")
print(data.isna().sum())
print("Exact duplicate rows:", data.duplicated().sum())

# Removes exact duplicates, not merely cars that share some specifications.
clean = data.drop_duplicates().copy()
clean["price"] = pd.to_numeric(clean["price"], errors="coerce")
clean["engine_size"] = pd.to_numeric(clean["engine_size"], errors="coerce")

# Keeps available, positive recorded prices and engine sizes.
clean = clean.dropna(subset=["price", "engine_size", "aspiration"])
clean = clean[(clean["price"] > 0) & (clean["engine_size"] > 0)]
clean = clean[clean["aspiration"].isin(["std", "turbo"])].copy()
clean["aspiration"] = clean["aspiration"].replace({"std": "Standard", "turbo": "Turbo"})

print("Rows remaining:", len(clean))
print("Rows removed:", len(data) - len(clean))
print("Recorded price summary:")
print(clean["price"].describe())
clean.to_csv("output/cleaned_data.csv", index=False)

comparison = clean.groupby("aspiration")["price"].agg(["count", "mean", "median"])
print(comparison.round(2))
comparison.to_csv("output/aspiration_summary.csv")

standard = clean[clean["aspiration"] == "Standard"]["price"]
turbo = clean[clean["aspiration"] == "Turbo"]["price"]

plt.figure(figsize=(7, 4.5))
plt.boxplot([standard, turbo], tick_labels=[
    f"Standard (n={len(standard)})", f"Turbo (n={len(turbo)})"
])
plt.title("Recorded price distributions by aspiration")
plt.ylabel("Recorded price (source units)")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig("output/01_price_boxplot.png", dpi=220)
plt.show()

X = clean[["engine_size"]]
y = clean["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Model slope:", round(model.coef_[0], 2))
print("Model intercept:", round(model.intercept_, 2))

line_x = X.sort_values("engine_size")
line_y = model.predict(line_x)

plt.figure(figsize=(7, 4.5))
plt.scatter(X_train["engine_size"], y_train, color="blue",
            alpha=0.65, label="Training records")
plt.scatter(X_test["engine_size"], y_test, color="orange",
            alpha=0.8, label="Test records")
plt.plot(line_x["engine_size"], line_y, color="black", label="Fitted line")
plt.title("Engine size and recorded price")
plt.xlabel("Engine size (source units)")
plt.ylabel("Recorded price (source units)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("output/02_engine_size_regression.png", dpi=220)
plt.show()

baseline_predictions = [y_train.median()] * len(y_test)

model_mae = mean_absolute_error(y_test, predictions)
baseline_mae = mean_absolute_error(y_test, baseline_predictions)
model_r2 = r2_score(y_test, predictions)

print("Regression MAE:", round(model_mae, 2))
print("Baseline MAE:", round(baseline_mae, 2))
print("Regression R-squared:", round(model_r2, 3))

plt.figure(figsize=(6, 4))
plt.bar(["Median baseline", "Linear regression"], [baseline_mae, model_mae],
        color=["grey", "blue"])
plt.ylabel("Test MAE (price units)")
plt.title("Prediction error on the held-out test set")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig("output/03_model_comparison.png", dpi=220)
plt.show()

test_results = pd.DataFrame({
    "actual_price": y_test,
    "predicted_price": predictions,
    "baseline_price": baseline_predictions
})
test_results.to_csv("output/test_predictions.csv", index=False)

results = pd.DataFrame({
    "metric": ["original rows", "clean rows", "train rows", "test rows",
               "regression MAE", "baseline MAE", "regression R-squared"],
    "value": [len(data), len(clean), len(X_train), len(X_test),
              model_mae, baseline_mae, model_r2]
})
results.to_csv("output/results.csv", index=False)

