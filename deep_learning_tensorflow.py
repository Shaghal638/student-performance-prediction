"""
Student Performance Prediction — Deep Learning with TensorFlow/Keras
Run this AFTER main_pipeline.py has produced processed_features.csv
(pip install tensorflow  — needs internet, run on your own machine or Colab)
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# 1. Load the preprocessed features exported by main_pipeline.py
df = pd.read_csv("processed_features.csv")
y = df["PassFail"]
X = df.drop(columns=["PassFail", "FinalExamScore"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 2. Build the neural network
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_s.shape[1],)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# 3. Train
early_stop = tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
history = model.fit(
    X_train_s, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

# 4. Evaluate
test_loss, test_acc = model.evaluate(X_test_s, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc:.3f}  |  Test Loss: {test_loss:.3f}")

# 5. Plot training curves
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history.history["accuracy"], label="Train")
axes[0].plot(history.history["val_accuracy"], label="Validation")
axes[0].set_title("Accuracy over Epochs")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(history.history["loss"], label="Train")
axes[1].plot(history.history["val_loss"], label="Validation")
axes[1].set_title("Loss over Epochs")
axes[1].set_xlabel("Epoch")
axes[1].legend()

plt.tight_layout()
plt.savefig("tensorflow_training_curves.png", dpi=130)
print("Saved tensorflow_training_curves.png")

# 6. Save model
model.save("student_performance_tf_model.keras")
print("Model saved as student_performance_tf_model.keras")
