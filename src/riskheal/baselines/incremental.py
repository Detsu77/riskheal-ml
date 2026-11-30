"""Incremental baseline: keep learning from every batch."""

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler


class IncrementalBaseline:
    """The 'always learn' approach: nudge the model after every batch."""

    def __init__(self, learning_rate=0.01, seed=0):
        self.scalar = StandardScaler()
        self.model = SGDClassifier(
            loss="log_loss",
            learning_rate="constant",
            eta0=learning_rate,
            random_state=seed
        )

    def fit_initial(self, X, y):
        """Learn from the warm-up data before the stream starts."""
        self.scalar.fit(X) # average and spread from warm-up ONLY
        self.model.partial_fit(self.scalar.transform(X), y, classes=[0, 1])

    def predict(self, X):
        """Predict the labels for a batch of data."""
        return self.model.predict(self.scalar.transform(X))

    def learn(self, X, y):
        """Nudge the weights a little using the new batch."""
        self.model.partial_fit(self.scalar.transform(X), y)
        