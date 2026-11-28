# 🏡 House Price Prediction Using Machine Learning

A Machine Learning project that predicts house prices using **Linear Regression** with Python and Scikit-learn.

This project demonstrates an end-to-end Machine Learning workflow, starting from data loading and exploratory data analysis (EDA) to preprocessing, model training, evaluation, and visualization.

## 🚀 Project Overview

The objective of this project is to build a regression model that predicts house prices based on different property features.

The project uses a structured housing dataset containing numerical and categorical features.

**Target Variable:** `price`

## 🛠️ Technologies & Libraries

- **Python** – Programming language
- **Pandas** – Data manipulation and analysis
- **NumPy** – Numerical computations
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical visualization
- **Scikit-learn** – Machine Learning and preprocessing

## 📂 Project Structure

```text
housing_price_prediction/
│
├── data/
│   ├── Housing.csv
│   │
│   └── models/
│       └── price.py
│
├── README.md
└── requirements.txt
```

## ⚙️ Machine Learning Workflow

### 1. Data Loading and Inspection
- Loaded the dataset using Pandas.
- Checked dataset dimensions and data types.
- Identified missing values.
- Generated statistical summaries.

### 2. Exploratory Data Analysis (EDA)
- Analyzed numerical features.
- Examined relationships between numerical variables.
- Created a correlation heatmap.

### 3. Data Preprocessing

**Numerical Features:**
- Missing value handling using `SimpleImputer`.
- Feature scaling using `StandardScaler`.

**Categorical Features:**
- Missing value handling using `SimpleImputer`.
- Categorical encoding using `OneHotEncoder`.

### 4. Train-Test Splitting

Split the dataset into:

- 80% Training Data
- 20% Testing Data

Used `random_state=42` to ensure reproducibility.

### 5. Model Training

Implemented **Linear Regression** using Scikit-learn.

Used:
- `ColumnTransformer` for combining preprocessing operations.
- `Pipeline` to integrate preprocessing and model training.

### 6. Model Evaluation

Evaluated the model using:

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 970,043.40 |
| Mean Squared Error (MSE) | 1,754,318,687,330.67 |
| Root Mean Squared Error (RMSE) | 1,324,506.96 |
| R² Score | 0.65 |

**Interpretation:**

The model achieved an R² score of 0.65, meaning it explains approximately 65% of the variation in house prices on the test dataset.

These results represent the initial Linear Regression baseline.

## 📊 Visualizations

The project includes:

- Actual vs Predicted House Prices – compares actual prices with model predictions.
- Correlation Heatmap – visualizes correlations between numerical features.

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ajanth1611/regression_ml.git
```

### 2. Navigate to the project directory

```bash
cd regression_ml
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the project

```bash
python data/models/price.py
```

**Note:** Make sure the dataset is placed at `data/Housing.csv` and the Python script uses a project-relative dataset path.

## 📦 Requirements

The project dependencies are:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
```

## 🔮 Future Improvements

Planned improvements include:

- Decision Tree Regression
- Random Forest Regression
- Feature Engineering
- Hyperparameter Tuning
- Cross-Validation
- Model Performance Comparison
- Model Deployment using FastAPI or Streamlit

## 🎯 Learning Outcomes

Through this project, I gained practical experience in:

- Understanding the end-to-end Machine Learning workflow.
- Handling numerical and categorical data.
- Building preprocessing pipelines.
- Training regression models.
- Evaluating model performance.
- Visualizing predictions and feature relationships.

## 👨‍💻 Author

**Ajanth**

GitHub: [@ajanth1611](https://github.com/ajanth1611)

---

⭐ If you find this project useful, feel free to explore the repository!

**This project is part of my continuous learning journey in Machine Learning and AI Engineering.**
