# 1. Data handling and numerical operations
import pandas as pd
import numpy as np
import io
# 2. Data visualization
import matplotlib.pyplot as plt
# 3. Logging
import logging
# 4. Machine learning preprocessing
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    PolynomialFeatures
)
from sklearn.pipeline import make_pipeline
# 5. Regression models
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
# 6. Model evaluation
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)
# 7. Model serialization
import pickle

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)

# ---------- Load ----------
logger.info("Dataset loading started")
try:
    dataset = pd.read_csv("data\insurance.csv", low_memory=False)
    logger.info("Dataset loaded successfully")
except FileNotFoundError:
    logger.error("genres_v2.csv not found. Check the file name and folder.")
    raise
except Exception:
    logger.exception("Failed to load dataset")
    raise

"""EDA--Exploratory Data Analysis"""
logger.info(f"Dataset shape: {dataset.shape}")
logger.info(f"Columns: {list(dataset.columns)}")
logger.info(f"Data types:\n{dataset.dtypes}")

buffer = io.StringIO()
dataset.info(buf=buffer)
logger.info(f"Dataset info:\n{buffer.getvalue()}")

logger.info(f"First 5 rows:\n{dataset.head()}")
logger.info(f"Summary statistics:\n{dataset.describe()}")
logger.info(f"Missing values:\n{dataset.isna().sum()}")
# ---------- Cleaning ----------
dataset = dataset.drop_duplicates().reset_index(drop=True)

# ---------- Split ----------
X = dataset.drop(columns="charges")
y = dataset["charges"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

num_cols = ["age", "bmi", "children"]
cat_cols = ["sex", "smoker", "region"]


# ---------- Preprocessing ----------
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first"), cat_cols),
])

# ---------- Linear Regression ----------
logger.info("Linear Regression training started")

linear_model = make_pipeline(
    preprocessor,
    LinearRegression()
)
linear_model.fit(X_train, y_train)      # <-- missing line
logger.info("Linear Regression training completed")

y_pred = linear_model.predict(X_test)
logger.info("Predictions generated successfully")
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mse)

logger.info(f"Linear Regression R2 Score: {r2:.4f}")
logger.info(f"Linear Regression MSE: {mse:.4f}")
logger.info(f"Linear Regression MAE: {mae:.4f}")
logger.info(f"Linear Regression RMSE: {rmse:.4f}")

#---------plot-------------
linear_model = make_pipeline(clone(preprocessor), LinearRegression())
linear_model.fit(X_train, y_train)
y_pred_lin = linear_model.predict(X_test)

low = min(y_pred_lin.min(), y_test.min())
high = max(y_pred_lin.max(), y_test.max())

plt.figure()
plt.scatter(y_pred_lin, y_test, s=10, alpha=0.5, color="red")
plt.plot([low, high], [low, high], color="blue")
plt.title("Linear Regression")
plt.xlabel("Predicted charges")
plt.ylabel("Actual charges")
plt.savefig("linear_actual_vs_predicted.png", dpi=130)
plt.show()

# ---------- Polynomial Regression ----------
logger.info("Polynomial Regression training started")
poly_model = make_pipeline(
    clone(preprocessor),
    PolynomialFeatures(degree=2, include_bias=False),
    LinearRegression()
)
poly_model.fit(X_train, y_train)
y_pred_poly = poly_model.predict(X_test)

logger.info(f"Polynomial R2: {r2_score(y_test, y_pred_poly):.4f}")
logger.info(f"Polynomial MAE: {mean_absolute_error(y_test, y_pred_poly):.2f}")
logger.info(f"Polynomial RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_poly)):.2f}")

low, high = min(y_pred_poly.min(), y_test.min()), max(y_pred_poly.max(), y_test.max())
plt.figure()
plt.scatter(y_pred_poly, y_test, s=10, alpha=0.5, color="red")
plt.plot([low, high], [low, high], color="blue")
plt.title("Polynomial Regression")
plt.xlabel("Predicted charges")
plt.ylabel("Actual charges")
plt.savefig("polynomial_actual_vs_predicted.png", dpi=130)
plt.show()

# ---------- Decision Tree Regression ----------
logger.info("Decision Tree training started")
tree_model = make_pipeline(
    clone(preprocessor),
    DecisionTreeRegressor(max_depth=4, random_state=42)
)
tree_model.fit(X_train, y_train)
y_pred_tree = tree_model.predict(X_test)

logger.info(f"Decision Tree R2: {r2_score(y_test, y_pred_tree):.4f}")
logger.info(f"Decision Tree MAE: {mean_absolute_error(y_test, y_pred_tree):.2f}")
logger.info(f"Decision Tree RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_tree)):.2f}")

low, high = min(y_pred_tree.min(), y_test.min()), max(y_pred_tree.max(), y_test.max())
plt.figure()
plt.scatter(y_pred_tree, y_test, s=10, alpha=0.5, color="red")
plt.plot([low, high], [low, high], color="blue")
plt.title("Decision Tree Regression")
plt.xlabel("Predicted charges")
plt.ylabel("Actual charges")
plt.savefig("tree_actual_vs_predicted.png", dpi=130)
plt.show()

# ---------- Random Forest Regression ----------
logger.info("Random Forest training started")
rf_model = make_pipeline(
    clone(preprocessor),
    RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42)
)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

logger.info(f"Random Forest R2: {r2_score(y_test, y_pred_rf):.4f}")
logger.info(f"Random Forest MAE: {mean_absolute_error(y_test, y_pred_rf):.2f}")
logger.info(f"Random Forest RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_rf)):.2f}")

low, high = min(y_pred_rf.min(), y_test.min()), max(y_pred_rf.max(), y_test.max())
plt.figure()
plt.scatter(y_pred_rf, y_test, s=10, alpha=0.5, color="red")
plt.plot([low, high], [low, high], color="blue")
plt.title("Random Forest Regression")
plt.xlabel("Predicted charges")
plt.ylabel("Actual charges")
plt.savefig("random_forest_actual_vs_predicted.png", dpi=130)
plt.show()

# Model comparison (outside the loop, so it runs once)
models = {"Linear": linear_model, "Polynomial": poly_model,
          "Decision Tree": tree_model, "Random Forest": rf_model}
scores = [m.score(X_test, y_test) for m in models.values()]

plt.figure()
plt.bar(list(models.keys()), scores)
plt.title("Model comparison")
plt.ylabel("Test R2")
plt.ylim(0, 1)
plt.savefig("model_comparison.png", dpi=130)
plt.show()
logger.info("Model comparison chart saved")

# ---------- Save models ----------
models_to_save = {
    "linear_model.pkl": linear_model,
    "polynomial_model.pkl": poly_model,
    "decision_tree_model.pkl": tree_model,
    "random_forest_model.pkl": rf_model,
}

for filename, model in models_to_save.items():
    with open(filename, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Saved {filename}")

# ---------- Load models ----------
loaded_models = {}
for filename in models_to_save:
    try:
        with open(filename, "rb") as f:
            loaded_models[filename] = pickle.load(f)
        logger.info(f"Loaded {filename}")
    except FileNotFoundError:
        logger.error(f"{filename} not found. Train and save it first.")
        raise
    except (pickle.UnpicklingError, EOFError):
        logger.exception(f"{filename} is corrupted")
        raise

# ---------- Predict for a new person ----------
new_person = pd.DataFrame([{
    "age": 30,
    "sex": "female",
    "bmi": 27.5,
    "children": 1,
    "smoker": "no",
    "region": "southwest",
}])

for filename, model in loaded_models.items():
    prediction = model.predict(new_person)[0]
    logger.info(f"{filename}: predicted charges = {prediction:.2f}")
