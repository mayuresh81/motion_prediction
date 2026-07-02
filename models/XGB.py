from __future__ import annotations

import xgboost as xgb
from numpy import mean as npmean
from sklearn.metrics import mean_squared_error


class XGB:
    """
    Wrapper for Extreme Gradient Boosting (XGB) model.

    This class configures and initializes an XG regressor.

    Arguments:
        n_estimators (int):     Number of boosting trees in the ensemble.
        learning_rate (float):  Step size shrinkage used in updates.
        objective (str):        Loss function used for training.
        eval_metric (str):      Metric used for evaluation during training.
        random_state (int):     Seed for reproducibility.
    """

    def __init__(
        self,
        n_estimators: int,
        learning_rate: float,
        objective: str = "reg:squarederror",
        eval_metric: str = "rmse",
        random_state: int = 42,
    ) -> None:
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            objective=objective,
            eval_metric=eval_metric,
            random_state=random_state,
        )
        self.is_fitted = False

    def fit(self, x_train, y_train) -> XGB:
        self.model.fit(x_train, y_train)
        self.is_fitted = True
        return self

    def predict(self, x_test):
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict().")
        return self.model.predict(x_test)

    def eval(self, y_test, y_pred):
        return self.loss_fn(y_test, y_pred)

    def loss_fn(self, truth, pred):
        loss = mean_squared_error(truth, pred)
        return npmean(loss)
