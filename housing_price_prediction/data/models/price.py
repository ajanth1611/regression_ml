import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
data_path = Path("C:\\Users\\user\\OneDrive\\Desktop\\ml_proj\\housing_price_prediction\\data\\Housing.csv")
def load_data(path):
   if not path.exists():
      raise FileNotFoundError(f"File not found: {path}")
   df = pd.read_csv(path)
   return df 
def inspect_data(data):
   print("Data Shape:", data.shape)
   print("Data Types:\n", data.dtypes)
   print("Missing Values:\n", data.isnull().sum())
   print("Statistical Summary:\n", data.describe())
if __name__ == "__main__":
   print("Loading data...")
   data = load_data(data_path)
   inspect_data(data)
print("Data loaded and inspected successfully.")
x = data.drop(columns=["price"])

y = data["price"]

print("Features:", x.shape)
print("Target:", y.shape)
x_train,x_test,y_train,y_test = train_test_split(x, y, test_size=0.2, random_state=42)
print("training features:",x_train.shape)
print("test features:",x_test.shape)
print("training target:",y_train.shape)
print("test target:",y_test.shape)

numerical_features = x_train.select_dtypes(
   include=["int64", "float64"]).columns.tolist()
categorical_features = x_train.select_dtypes(
   include=["object"]).columns.tolist()

numerical_pipeline = Pipeline(
   steps=[
      ("imputer", SimpleImputer(strategy="median")),
      ("scaler", StandardScaler())
   ]
)
categorical_pipeline = Pipeline(
   steps=[
      ("imputer", SimpleImputer(strategy="most_frequent")),
      ("onehot", OneHotEncoder(handle_unknown="ignore"))
   ]
)

processing = ColumnTransformer(
   transformers=[
      ("num", numerical_pipeline, numerical_features),   
      ("cat", categorical_pipeline, categorical_features)
   ]
)
x_train_processed = processing.fit_transform(x_train)
x_test_processed = processing.transform(x_test)
print("Processed training features shape:", x_train_processed.shape)
print("Processed test features shape:", x_test_processed.shape)
feature_names = processing.get_feature_names_out()
print("Feature Names:", feature_names)

model = Pipeline(
   steps=[
      ("preprocessor", processing),
      ("regression", LinearRegression())
   ]
)
model.fit(x_train, y_train)
print("Model training completed.")
y_pred = model.predict(x_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred )
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R2): {r2:.2f}")
plt.figure(figsize=(10,6))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices")
plt.show()
corr_matrix = data.select_dtypes(include=["number"]).corr()
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()