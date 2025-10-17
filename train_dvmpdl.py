# train_dvmpdl.py
# DVMPDL-style baseline model using your Load Balancing Improved.csv

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# 1. Load and preprocess data
# -----------------------------
csv_file = "Load Balancing Improved.csv"   # keep in same folder as this script
df = pd.read_csv(csv_file)

print("Columns in CSV:", df.columns.tolist())
print("First rows:\n", df.head())

# Drop timestamp column (not numeric)
if 'timestamp' in df.columns:
    df = df.drop(columns=['timestamp'])

# Separate features and target
if 'target' not in df.columns:
    raise ValueError("CSV must contain 'target' column as label.")

X = df.drop(columns=['target']).values
y = df['target'].values

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Reshape for 1D CNN input: (samples, timesteps, features_per_timestep)
# Treat each feature as one time-step, with 1 feature channel
X_scaled = X_scaled.reshape((X_scaled.shape[0], X_scaled.shape[1], 1))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

# -----------------------------
# 2. Build DVMPDL-style 1D CNN
# -----------------------------
model = models.Sequential()
model.add(layers.Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(X_train.shape[1],1)))
model.add(layers.Conv1D(filters=64, kernel_size=3, activation='relu'))
model.add(layers.Flatten())
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(1, activation='sigmoid'))  # binary classification output

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# -----------------------------
# 3. Train model
# -----------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=30, batch_size=64
)

# -----------------------------
# 4. Evaluate model
# -----------------------------
y_pred_probs = model.predict(X_test)
y_pred = (y_pred_probs > 0.5).astype(int)

print("\nClassification report:")
print(classification_report(y_test, y_pred))

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

# Plot training history
plt.figure(figsize=(8,4))
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Training/Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig("accuracy_plot.png")
print("Saved accuracy_plot.png")

# -----------------------------
# 5. Save model & scaler
# -----------------------------
model.save("dvmpdl_baseline.h5")
joblib.dump(scaler, "scaler.save")
print("Model saved to dvmpdl_baseline.h5 and scaler to scaler.save")

