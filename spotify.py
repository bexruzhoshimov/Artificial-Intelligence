import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
import matplotlib.pyplot as plt



df = pd.read_csv(r"/Users/bexruz/Desktop/igrushka/spotify_realistic_100k.csv")
print(f"Yuklangan ma'lumot: {df.shape[0]} qator, {df.shape[1]} ustun")
print(f"Ustunlar: {list(df.columns)}\n")


# =====================================================
# 2. COLUMN FILTER — kerakli ustunlarni tanlash
# =====================================================
selected_columns = [
    "popularity",
    "duration_ms",
    "explicit",
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature",
]
df = df[selected_columns].copy()
print(f"Column Filter: {len(selected_columns)} ta ustun qoldi\n")


# =====================================================
# 3. MISSING VALUE — bo'sh qiymatlarni o'rtacha bilan to'ldirish
# =====================================================
missing_before = df.isnull().sum().sum()
df = df.fillna(df.mean(numeric_only=True))
print(f"Missing Value: {missing_before} ta bo'sh qiymat to'ldirildi\n")


# =====================================================
# 4. NORMALIZER — MinMax normalizatsiya (popularity bundan mustasno)
# =====================================================
normalize_cols = [
    "duration_ms", "danceability", "energy", "key", "loudness",
    "mode", "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo", "time_signature",
]

scaler = MinMaxScaler()
df[normalize_cols] = scaler.fit_transform(df[normalize_cols])
print("Normalizer: MinMax normalizatsiya qo'llanildi")
print(f"  Normalizatsiya qilingan ustunlar: {normalize_cols}\n")


# =====================================================
# 5. TABLE PARTITIONER — Train/Test bo'lish (80/20)
# =====================================================
# Feature-lar (Linear Regression Learner-da explicit va time_signature exclude qilingan)
feature_cols = [
    "duration_ms", "danceability", "energy", "key", "loudness",
    "mode", "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo",
]
target_col = "popularity"

X = df[feature_cols]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train/Test Split: train={len(X_train)}, test={len(X_test)}\n")


model = LinearRegression()
model.fit(X_train, y_train)

print("Linear Regression koeffitsientlari:")
for name, coef in zip(feature_cols, model.coef_):
    print(f"  {name:25s} = {coef:.4f}")
print(f"  {'Intercept':25s} = {model.intercept_:.4f}\n")


# =====================================================
# 7. REGRESSION PREDICTOR — bashorat qilish
# =====================================================
y_pred = model.predict(X_test)

results = X_test.copy()
results[target_col] = y_test.values
results["Prediction (popularity)"] = y_pred


# =====================================================
# 8. NUMERIC SCORER — baholash
# =====================================================
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("=" * 45)
print("  NUMERIC SCORER — Model baholash natijalari")
print("=" * 45)
print(f"  R²                = {r2:.6f}")
print(f"  MAE               = {mae:.6f}")
print(f"  MSE               = {mse:.6f}")
print(f"  RMSE              = {rmse:.6f}")
print("=" * 45)


# =====================================================
# 9. SCATTER PLOT — actual vs predicted
# =====================================================
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.3, s=10, color="#2196F3")
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--", linewidth=1.5, label="Ideal",
)
plt.xlabel("Actual Popularity")
plt.ylabel("Predicted Popularity")
plt.title("Music Popularity: Actual vs Predicted")
plt.legend()
plt.tight_layout()
plt.savefig("scatter_plot.png", dpi=150)
plt.show()
print("\nScatter plot 'scatter_plot.png' ga saqlandi.")