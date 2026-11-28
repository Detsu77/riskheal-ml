"""M1 Part 2: create a SEA stream and look at it before using it."""

import numpy as np

from riskheal.streams.batching import iter_batches
from riskheal.streams.synthetic import make_sea_stream

THRESHOLDS = [8, 9, 7, 9.5]
SEGMENT_LENGTH = 2000
BATCH_SIZE = 200

stream = make_sea_stream(THRESHOLDS, SEGMENT_LENGTH, noise=0.10, seed=42)

print("Shape of X:", stream.X.shape)
print("Drift points:", stream.drift_points)

print("\nFirst 5 rows (f1, f2, f3 -> label):")
for row, label in zip(stream.X[:5], stream.y[:5]):
    print(f"  {row[0]:5.2f} {row[1]:5.2f} {row[2]:5.2f} -> {label}   (f1+f2 = {row[0] + row[1]:5.2f})")

print("\nShare of label 1 in each segment:")
for seg, theta in enumerate(THRESHOLDS):
    share = stream.y[stream.concept == seg].mean()
    print(f"  segment {seg} (theta={theta}): {share:.3f}")

batches = list(iter_batches(stream.X, stream.y, BATCH_SIZE))
print(f"\nNumber of batches: {len(batches)}")
print("First three batch start positions:", [start for start, _, _ in batches[:3]])

# Same inputs, different rule: how many rows would change label if theta went 8 -> 7?
s = stream.X[:, 0] + stream.X[:, 1]
changed = np.mean((s > 8) != (s > 7))
print(f"\nRows whose correct label differs between theta=8 and theta=7: {changed:.1%}")
