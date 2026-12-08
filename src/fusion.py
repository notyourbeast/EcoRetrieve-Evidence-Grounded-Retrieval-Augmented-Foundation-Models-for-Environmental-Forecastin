import numpy as np


def blend(foundation, historical, weight):
    return (1 - weight) * foundation + weight * historical


def relevance(distances, scale):
    return np.exp(-distances.mean(axis=1, keepdims=True) / scale)


def tune(foundation, evidence, truth):
    candidates = (0.25, 0.50, 0.75)
    scale = max(float(np.median(evidence.distances.mean(axis=1))), 1e-8)
    similarity = relevance(evidence.distances, scale)

    def error(weight):
        prediction = blend(foundation, evidence.prediction, weight)
        return np.abs(truth - prediction).mean()

    alpha = min(candidates, key=lambda value: error(1 - value))
    maximum = min(candidates, key=lambda value: error(value * similarity))
    return alpha, maximum, scale
