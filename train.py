print("HELLO TRAIN FILE IS RUNNING")
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

import warnings
warnings.filterwarnings("ignore")

print("Script started...")

df = pd.read_csv("loan_status.csv")
print("CSV loaded. Shape:", df.shape)

# Feature Engineering FIRST
if "ApplicantIncome" in df.columns and "CoapplicantIncome" in df.columns:
    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]

# Outlier clipping (on numeric columns)
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = df[col].clip(lower, upper)

# Define X and y AFTER modifications
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

print("Numeric:", list(numeric_features))
print("Categorical:", list(categorical_features))

# Pipelines
cat_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer(transformers=[
    ("num", num_transformer, numeric_features),
    ("cat", cat_transformer, categorical_features)
])

pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

param_grid = {
    "classifier__C": [0.01, 0.1, 1, 10],
    "classifier__solver": ["lbfgs"],
    "classifier__penalty": ["l2"]
}

grid_search = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=2
)

print("Starting GridSearchCV...")
grid_search.fit(X_train, y_train)

print("\nBest CV Score:", grid_search.best_score_)
print("Best Params:", grid_search.best_params_)

best_model = grid_search.best_estimator_

filename = "loan_predictor.pkl"
with open(filename, "wb") as file:
    pickle.dump(best_model, file)

print("\nModel saved as:", filename)

