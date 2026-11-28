"""Static baseline: train once at the start, never update."""

import numpy as np


class StaticBaseline:
    """The "do nothing" approach that RiskHeal-ML must beat.

    It is trained once on an initial window of data and then frozen.
    It shows what happens to a model that ignores concept drift.
    """

    def __init__(self, model):
        self.model = model  # any scikit-learn classifier

    def fit_initial(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train once, before the stream starts."""
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def learn(self, X: np.ndarray, y: np.ndarray) -> None:
        """Static on purpose: new data is ignored."""
        pass
