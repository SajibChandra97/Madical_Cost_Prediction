# =========================
# 1. Import Libraries
# =========================
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# =========================
# 2. Load Dataset
# =========================
df = pd.read_csv('insurance.csv')
print("Dataset Loaded")

# =========================
# 3. Features & Target
# =========================
X = df.drop("charges", axis=1)
y = df["charges"]

# =========================
# 4. Column Split
# =========================
num_cols = X.select_dtypes(include=['int64', 'float64']).columns
cat_cols = X.select_dtypes(include=['object']).columns

# =========================
# 5. Preprocessing
# =========================
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(), cat_cols)
])

# =========================
# 6. Model
# =========================
model = RandomForestRegressor(n_estimators=200, random_state=42)

pipeline = Pipeline([
    ('prep', preprocessor),
    ('model', model)
])

# =========================
# 7. Train Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 8. Train
# =========================
pipeline.fit(X_train, y_train)

# =========================
# 9. Predict & Evaluate
# =========================
y_pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)


# =========================
# 10. Save Model
# =========================

with open("insurance_model.pkl", "wb") as f:
    pickle.dump(pipeline, f)