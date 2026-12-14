"""
Student Performance Prediction — Deep Learning with PyTorch
Run this AFTER main_pipeline.py has produced processed_features.csv
(pip install torch  — needs internet, run on your own machine or Colab)
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# 1. Load the preprocessed features exported by main_pipeline.py
df = pd.read_csv("processed_features.csv")
y = df["PassFail"].values.astype("float32")
X = df.drop(columns=["PassFail", "FinalExamScore"]).values.astype("float32")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 2. Dataset / DataLoader
class StudentDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(StudentDataset(X_train, y_train), batch_size=16, shuffle=True)
test_loader = DataLoader(StudentDataset(X_test, y_test), batch_size=16)

# 3. Model
class StudentNet(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = StudentNet(X_train.shape[1]).to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 4. Training loop
epochs = 100
train_losses, train_accs = [], []

for epoch in range(epochs):
    model.train()
    epoch_loss, correct, total = 0.0, 0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * xb.size(0)
        correct += ((preds > 0.5).float() == yb).sum().item()
        total += xb.size(0)

    train_losses.append(epoch_loss / total)
    train_accs.append(correct / total)
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs}  Loss: {train_losses[-1]:.4f}  Acc: {train_accs[-1]:.4f}")

# 5. Evaluation
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for xb, yb in test_loader:
        xb, yb = xb.to(device), yb.to(device)
        preds = model(xb)
        correct += ((preds > 0.5).float() == yb).sum().item()
        total += xb.size(0)

print(f"\nTest Accuracy: {correct/total:.3f}")

# 6. Plot training curves
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(train_accs)
axes[0].set_title("Training Accuracy over Epochs")
axes[0].set_xlabel("Epoch")

axes[1].plot(train_losses)
axes[1].set_title("Training Loss over Epochs")
axes[1].set_xlabel("Epoch")

plt.tight_layout()
plt.savefig("pytorch_training_curves.png", dpi=130)
print("Saved pytorch_training_curves.png")

# 7. Save model
torch.save(model.state_dict(), "student_performance_pytorch_model.pt")
print("Model saved as student_performance_pytorch_model.pt")
