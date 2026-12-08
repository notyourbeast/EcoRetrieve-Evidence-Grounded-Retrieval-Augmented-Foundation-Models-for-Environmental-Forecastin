"""Exact Euclidean search over flattened, standardised contexts."""
from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import NearestNeighbors


@dataclass
class Evidence:
    indices: np.ndarray
    distances: np.ndarray
    weights: np.ndarray
    prediction: np.ndarray

    def top(self, k, outcomes):
        return aggregate(self.indices[:, :k], self.distances[:, :k], outcomes)


def aggregate(indices, distances, outcomes):
    # The same inverse-distance rule applies to every strategy.
    weights = 1.0 / np.maximum(distances, 1e-8)
    weights /= weights.sum(axis=1, keepdims=True)
    prediction = np.einsum("nk,nkh->nh", weights, outcomes[indices])
    return Evidence(indices, distances, weights, prediction)


class HistoricalIndex:
    def __init__(self, windows, train_values, columns):
        self.windows = windows
        self.columns = columns
        self.center = np.nanmean(train_values[:, columns], axis=0)
        scale = np.nanstd(train_values[:, columns], axis=0)
        self.scale = np.where(scale > 0, scale, 1)
        self.vectors = self.encode(windows.context)
        self.index = NearestNeighbors(algorithm="brute", metric="euclidean", n_jobs=1)
        self.index.fit(self.vectors)
        self.outcome_end = windows.origin + np.timedelta64(windows.target.shape[1] - 1, "h")

    def encode(self, contexts):
        standardised = (contexts[:, :, self.columns] - self.center) / self.scale
        return standardised.reshape(len(contexts), -1)

    def query(self, contexts, origins, k, random_seed=None):
        if not (self.outcome_end.max() < origins.min()):
            raise ValueError("Historical outcomes must precede all forecast origins")
        vectors = self.encode(contexts)
        if random_seed is None:
            distances, indices = self.index.kneighbors(vectors, n_neighbors=k)
        else:
            rng = np.random.default_rng(random_seed)
            indices = np.stack([
                rng.choice(len(self.vectors), k, replace=False) for _ in vectors
            ])
            distances = np.linalg.norm(self.vectors[indices] - vectors[:, None, :], axis=2)
        assert np.all(self.outcome_end[indices] < origins[:, None])
        return aggregate(indices, distances, self.windows.target)
