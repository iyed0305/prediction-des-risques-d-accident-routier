import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Parametres
TARGET = "accident_risk"
ID_COL = "id"
SEED = 42

# 1) Chargement des donnees

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# 2) Conversion des booleens en int (0/1)
bool_cols = train_df.select_dtypes(include=["bool"]).columns
train_df[bool_cols] = train_df[bool_cols].astype(int)
test_df[bool_cols] = test_df[bool_cols].astype(int)
# 3) Split train / validation
X = train_df.drop(columns=[TARGET])
y = train_df[TARGET].astype(np.float32)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=SEED)
# 4) Pretraitement (sklearn)
# Variables numeriques (inclut aussi les ex-bool convertis en int)
num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
# Retirer la colonne id des features
if ID_COL in num_cols:
    num_cols.remove(ID_COL)
if ID_COL in cat_cols:
    cat_cols.remove(ID_COL)
numeric_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_pipe, num_cols),
        ("cat", categorical_pipe, cat_cols),
    ],
    remainder="drop"
)

# 5) Modele lineaire (regression)
model = LinearRegression()
pipe = Pipeline(steps=[
    ("prep", preprocess),
    ("model", model)
])

# Entrainement
pipe.fit(X_train, y_train)

# Evaluation sur validation
pred_val = pipe.predict(X_val)
mse = mean_squared_error(y_val, pred_val)
rmse = float(np.sqrt(mse))

print("LinearRegression validation results")
print("MSE:", mse)
print("RMSE:", rmse)
print("Done")
