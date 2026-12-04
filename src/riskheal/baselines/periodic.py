"""Periodic baseline: Start over every few batches, using recent data"""

import numpy as np
from sklearn.linear_model import LogisticRegression


class PeriodicBaseline:
    """Retrain from scratch every 'every' batches on the last window rows."""

    def __init__(self, every=5, window=1000):
        self.every = every  # retrain after this many batches
        self.window = window    # how many recent rows to remember
        self.model = LogisticRegression()
        self.count = 0  # batches seen since the last retrain

    def fit_initial(self, X, y):
        self.X_recent = X[-self.window:]
        self.y_recent = y[-self.window:]
        self.model.fit(self.X_recent, self.y_recent)

    def predict(self, X):
        return self.model.predict(X)

    def learn(self, X, y):
        self.count += 1
        self.X_recent = np.concatenate((self.X_recent, X))[-self.window:]
        self.y_recent = np.concatenate((self.y_recent, y))[-self.window:]

        if self.count >= self.every:
            self.model.fit(self.X_recent, self.y_recent)
            self.count = 0