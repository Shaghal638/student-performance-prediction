# 🎓 Student Performance Prediction

A machine learning and deep learning project that predicts whether a student will **pass or fail** (and their **final exam score**) from study habits, attendance, family background and lifestyle factors.

The project covers the full workflow: data inspection, feature engineering, visual EDA, classical ML models (scikit-learn), and neural networks in both **TensorFlow/Keras** and **PyTorch**.

---

## 📌 Features

- Data loading and inspection with **Pandas**
- Custom **EngagementScore** feature built with **NumPy** (weighted study hours + attendance + tutoring sessions)
- Encoding of categorical features (ordinal mapping and one-hot encoding)
- Visual EDA with **Seaborn** and **Matplotlib**
- **Classification** (Pass/Fail): Logistic Regression and Random Forest
- **Regression** (Final Exam Score): Linear Regression and Random Forest Regressor
- Deep learning models in **TensorFlow/Keras** and **PyTorch**
- Saved trained models, training curves and feature-importance plots

---

## 📂 Project Structure

```
student-performance-prediction/
│
├── main_pipeline.py                 # EDA, feature engineering, ML models, plots
├── deep_learning_tensorflow.py      # Keras neural network
├── deep_learning_pytorch.py         # PyTorch neural network
├── student.ipynb                    # Jupyter notebook
│
├── student_performance_data.txt     # Raw dataset (CSV format)
├── processed_features.csv           # Output of main_pipeline.py, input to the DL scripts
│
├── student_performance_tf_model.keras      # Saved Keras model
├── student_performance_pytorch_model.pt    # Saved PyTorch weights
│
├── eda_overview.png                 # EDA plots
├── feature_importance.png           # Random Forest feature importance
├── confusion_matrix.png             # Random Forest confusion matrix
├── tensorflow_training_curves.png   # Keras training curves
├── pytorch_training_curves.png      # PyTorch training curves
│
├── req.txt                          # Python dependencies
└── README.md
```

---

## 📊 Dataset

`student_performance_data.txt` contains one row per student (about 600 students) with these columns:

| Column | Description |
|---|---|
| `StudyHoursPerWeek` | Weekly self-study hours |
| `AttendanceRate` | Class attendance (%) |
| `ParentalEducation` | High School / Some College / Bachelor / Master / PhD |
| `ParentalIncome` | Household income |
| `PastExamScore` | Previous exam score |
| `SleepHoursPerDay` | Average daily sleep |
| `TutoringSessionsPerMonth` | Number of tutoring sessions |
| `MotivationLevel` | Low / Medium / High |
| `ScreenTimeHoursPerDay` | Daily screen time |
| `Gender`, `Extracurricular`, `InternetAccess`, `PartTimeJob` | Categorical features |
| `FinalExamScore` | **Regression target** |
| `PassFail` | **Classification target** |

`FinalExamScore` is excluded from the features when predicting Pass/Fail, to avoid data leakage.

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/shaghal638/student-performance-prediction.git

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r req.txt
```

**Requirements:** `ipykernel`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `tensorflow`, `torch`

---

## 🚀 Usage

Run the scripts **in this order**, because the deep learning scripts need `processed_features.csv`.

```bash
# Step 1: EDA, feature engineering, ML models. Creates processed_features.csv and the plots
python main_pipeline.py

# Step 2a: Train the TensorFlow/Keras model
python deep_learning_tensorflow.py

# Step 2b: Train the PyTorch model
python deep_learning_pytorch.py
```

You can also open `student.ipynb` in Jupyter or VS Code.

---

## 🧠 Methodology

1. **Feature engineering:** `EngagementScore` = weighted average of normalised study hours (50%), attendance (30%) and tutoring sessions (20%).
2. **Encoding:** ordinal mapping for parental education and motivation level, one-hot encoding for the other categorical columns.
3. **Split:** 80/20 train-test split, stratified on Pass/Fail, `random_state=42`.
4. **Scaling:** `StandardScaler` for Logistic Regression and the neural networks.
5. **Neural network architecture** (same in both frameworks):
   `Input → Dense(64, ReLU) → Dropout(0.3) → Dense(32, ReLU) → Dropout(0.2) → Dense(1, Sigmoid)`
   trained with Adam (lr = 0.001), binary cross-entropy and batch size 16.
   The Keras version uses early stopping (patience 10) with a 20% validation split.

---

## 📈 Results

### Random Forest classifier (Pass/Fail), 120 test students

|  | Predicted Fail | Predicted Pass |
|---|---|---|
| **Actual Fail** | 30 | 24 |
| **Actual Pass** | 7 | 59 |

- **Accuracy: about 74%** (89 of 120 correct)
- The model is good at catching students who pass (recall about 89%) but misses many who fail (recall about 56%).

### Keras model
Validation accuracy levels off at about **73%**, with early stopping preventing further overfitting.

### Most important features
`PastExamScore`, `EngagementScore` and `StudyHoursPerWeek` are the top predictors, followed by `AttendanceRate` and `ScreenTimeHoursPerDay`.

> Full metrics for all models (Logistic Regression, Linear Regression, Random Forest Regressor, test accuracy of the neural networks) are printed to the console when you run the scripts.

### Visualisations

**EDA overview**
![EDA](eda_overview.png)

**Feature importance**
![Feature Importance](feature_importance.png)

**Confusion matrix**
![Confusion Matrix](confusion_matrix.png)

**Training curves: TensorFlow / Keras**
![TensorFlow curves](tensorflow_training_curves.png)

**Training curves: PyTorch**
![PyTorch curves](pytorch_training_curves.png)

---

## 🔍 Key Insights

- Students who pass study noticeably more hours per week than those who fail.
- Past exam performance and overall engagement are the strongest predictors of passing.
- Factors like internet access, part-time job and gender have very little influence.
- The neural networks perform about the same as the Random Forest on this small dataset.

---

## 🔮 Future Improvements

- Add validation/test curves for the PyTorch model
- Hyperparameter tuning (GridSearchCV / Optuna)
- Cross-validation and class balancing to improve recall on failing students
- Deploy as a web app (Streamlit or Flask) for live predictions
- Try more models (XGBoost, SVM)

---

## 🛠️ Tech Stack

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · TensorFlow/Keras · PyTorch

---

## 👤 Author

**Shaghal Kumar**
B.Tech Computer Science Engineering (Data Science), Government Engineering College Arwal
📧 shaghalkumar638@gmail.com

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).