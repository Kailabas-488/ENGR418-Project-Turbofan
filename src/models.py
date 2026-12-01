"""The three baseline models, with the parameters reported for SAA v1 (Doudou, 2026)."""
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

MODEL_NAMES = {"LR": "Linear Regression", "RF": "Random Forest", "GB": "Gradient Boosting"}
PARAMS = {
    "LR": {},
    "RF": {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 5},
    "GB": {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05},
}
CLASSES = {"LR": LinearRegression, "RF": RandomForestRegressor, "GB": GradientBoostingRegressor}


def is_stochastic(key):
    """Linear regression has no random element, so it needs one seed only."""
    return key != "LR"


def make_model(key, seed=42):
    """A fresh, unfitted model. The seed is ignored by linear regression."""
    extra = {"random_state": seed} if is_stochastic(key) else {}
    return CLASSES[key](**PARAMS[key], **extra)
