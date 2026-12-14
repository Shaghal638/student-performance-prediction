"""
Student Performance Prediction — ML Pipeline
Demonstrates: Python, Pandas, NumPy, Scikit-learn, Seaborn, Matplotlib
"""

# 
# 1. PYTHON + PANDAS — Load and inspect the data
# 
import pandas as pd
import numpy as np

df = pd.read_csv("student_performance_data.txt")

print("=" * 60)
print("1. PANDAS — Data Loading & Inspection")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"\nColumn types:\n{df.dtypes}")
print(f"\nMissing values:\n{df.isnull().sum().sum()} total missing")
print(f"\nSummary statistics:\n{df.describe().round(2)}")
print(f"\nPass/Fail balance:\n{df['PassFail'].value_counts()}")


# 2. NUMPY — Array operations / feature engineering

print("\n" + "=" * 60)
print("2. NUMPY — Array Operations & Feature Engineering")
print("=" * 60)

# Use numpy directly to build a new engineered feature:
# a weighted "engagement score" from study hours + attendance + tutoring
study = df["StudyHoursPerWeek"].to_numpy()
attendance = df["AttendanceRate"].to_numpy()
tutoring = df["TutoringSessionsPerMonth"].to_numpy()

weights = np.array([0.5, 0.3, 0.2])
stacked = np.vstack([study / study.max(), attendance / 100, tutoring / (tutoring.max() + 1e-9)])
engagement_score = np.average(stacked, axis=0, weights=weights) * 100
df["EngagementScore"] = np.round(engagement_score, 2)

print(f"EngagementScore created — mean: {engagement_score.mean():.2f}, "
      f"std: {engagement_score.std():.2f}")
print(f"Correlation with FinalExamScore: "
      f"{np.corrcoef(engagement_score, df['FinalExamScore'])[0,1]:.3f}")


# 3. ENCODING — prep for modeling

edu_map = {"High School": 0, "Some College": 1, "Bachelor": 2, "Master": 3, "PhD": 4}
mot_map = {"Low": 0, "Medium": 1, "High": 2}
df["ParentalEducation_enc"] = df["ParentalEducation"].map(edu_map)
df["MotivationLevel_enc"] = df["MotivationLevel"].map(mot_map)

df_model = pd.get_dummies(
    df, columns=["Gender", "Extracurricular", "InternetAccess", "PartTimeJob"],
    drop_first=True
)

feature_cols = [
    "StudyHoursPerWeek", "AttendanceRate", "ParentalEducation_enc", "ParentalIncome",
    "PastExamScore", "SleepHoursPerDay", "TutoringSessionsPerMonth",
    "MotivationLevel_enc", "ScreenTimeHoursPerDay", "EngagementScore",
    "Gender_Male", "Extracurricular_Yes", "InternetAccess_Yes", "PartTimeJob_Yes"
]
X = df_model[feature_cols]
y_cls = df_model["PassFail"].map({"Pass": 1, "Fail": 0})
y_reg = df_model["FinalExamScore"]


# 4. SEABORN + MATPLOTLIB — Visual EDA

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

print("\n" + "=" * 60)
print("4. SEABORN + MATPLOTLIB — Visual EDA")
print("=" * 60)

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

sns.histplot(df["FinalExamScore"], kde=True, ax=axes[0, 0], color="steelblue")
axes[0, 0].set_title("Distribution of Final Exam Score")

sns.boxplot(x="PassFail", y="StudyHoursPerWeek", data=df, ax=axes[0, 1], palette="Set2")
axes[0, 1].set_title("Study Hours by Pass/Fail")

corr = df_model[feature_cols].corr(numeric_only=True)
sns.heatmap(corr, cmap="coolwarm", center=0, ax=axes[1, 0], cbar_kws={"shrink": 0.7})
axes[1, 0].set_title("Feature Correlation Heatmap")
axes[1, 0].tick_params(axis='x', rotation=90, labelsize=7)
axes[1, 0].tick_params(axis='y', rotation=0, labelsize=7)

sns.scatterplot(x="StudyHoursPerWeek", y="FinalExamScore", hue="PassFail",
                 data=df, ax=axes[1, 1], alpha=0.6)
axes[1, 1].set_title("Study Hours vs Final Score")

plt.tight_layout()
plt.savefig("eda_overview.png", dpi=130)
print("Saved eda_overview.png")
plt.close()



# 5. SCIKIT-LEARN — Preprocessing, modeling, evaluation


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                              mean_squared_error, r2_score, confusion_matrix)

print("\n" + "=" * 60)
print("5. SCIKIT-LEARN — Modeling")
print("=" * 60)

# --- Classification: Pass/Fail ---
Xtr, Xte, ytr_c, yte_c = train_test_split(X, y_cls, test_size=0.2, random_state=42, stratify=y_cls)

scaler = StandardScaler()
Xtr_s = scaler.fit_transform(Xtr)
Xte_s = scaler.transform(Xte)

log_reg = LogisticRegression(max_iter=1000).fit(Xtr_s, ytr_c)
rf_cls = RandomForestClassifier(n_estimators=300, random_state=42).fit(Xtr, ytr_c)

for name, model, data in [("Logistic Regression", log_reg, Xte_s), ("Random Forest", rf_cls, Xte)]:
    preds = model.predict(data)
    acc = accuracy_score(yte_c, preds)
    f1 = f1_score(yte_c, preds)
    print(f"\n[{name}]  Accuracy: {acc:.3f}  F1: {f1:.3f}")
    print(classification_report(yte_c, preds, target_names=["Fail", "Pass"]))

# --- Regression: FinalExamScore ---
Xtr2, Xte2, ytr_r, yte_r = train_test_split(X, y_reg, test_size=0.2, random_state=42)
lin_reg = LinearRegression().fit(Xtr2, ytr_r)
rf_reg = RandomForestRegressor(n_estimators=300, random_state=42).fit(Xtr2, ytr_r)

for name, model in [("Linear Regression", lin_reg), ("Random Forest Regressor", rf_reg)]:
    preds = model.predict(Xte2)
    rmse = np.sqrt(mean_squared_error(yte_r, preds))
    r2 = r2_score(yte_r, preds)
    print(f"[{name}]  RMSE: {rmse:.2f}  R2: {r2:.3f}")

# --- Feature importance plot (Random Forest classifier) ---
importances = pd.Series(rf_cls.feature_importances_, index=feature_cols).sort_values(ascending=False)
plt.figure(figsize=(8, 6))
sns.barplot(x=importances.values, y=importances.index, palette="viridis")
plt.title("Feature Importance — Random Forest (Pass/Fail)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=130)
print("\nSaved feature_importance.png")
plt.close()

# --- Confusion matrix plot ---
cm = confusion_matrix(yte_c, rf_cls.predict(Xte))
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"])
plt.title("Confusion Matrix — Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=130)
print("Saved confusion_matrix.png")
plt.close()

print("\nTop 5 most important features:")
print(importances.head(5))

print("\nDone. Data exported for the deep-learning scripts.")
X.assign(PassFail=y_cls, FinalExamScore=y_reg).to_csv("processed_features.csv", index=False)
