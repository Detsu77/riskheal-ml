"""Split a stream into consecutive batches, keeping time order."""

from collections.abc import Iterator

import numpy as np


def iter_batches(
    X: np.ndarray, y: np.ndarray, batch_size: int
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Give the stream back one batch at a time, in order.

    Yields (start, X_batch, y_batch), where start is the row position of
    the batch's first row. The last batch may be smaller than batch_size.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows")

    for start in range(0, len(y), batch_size):
        end = start + batch_size
        yield start, X[start:end], y[start:end]
