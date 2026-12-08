"""Serialize forecast inputs, historical evidence, and predictions for audit."""

import numpy as np

from src.fusion import blend


def historical_record(history, index, station):
    hour = np.timedelta64(1, "h")
    origin = history.origin[index]
    context_hours = history.context.shape[1]
    horizon = history.target.shape[1]
    return {
        "station": station,
        "context_start": str(origin - context_hours * hour),
        "context_end": str(origin - hour),
        "outcome_start": str(origin),
        "outcome_end": str(origin + (horizon - 1) * hour),
        "context": history.context[index].tolist(),
        "outcome": history.target[index].tolist(),
    }


def benchmark_traces(test, history, evidence, scores, weights, predictions, station):
    rows = []
    for i, origin in enumerate(test.origin):
        neighbors = []
        for j, index in enumerate(evidence.indices[i]):
            record = historical_record(history, index, station)
            record["distance"] = float(evidence.distances[i, j])
            record["weight"] = float(evidence.weights[i, j])
            neighbors.append(record)
        forecasts = {method: values[i].tolist() for method, values in predictions.items()}
        rows.append({
            "station": station, "origin": str(origin), "query_context": test.context[i].tolist(),
            "neighbors": neighbors, "similarity": float(scores[i, 0]),
            "adaptive_retrieval_weight": float(weights[i, 0]),
            "truth": test.target[i].tolist(), "chronos": forecasts["Chronos"],
            "retrieval": forecasts["Nearest neighbors"], "adaptive": forecasts["Adaptive fusion"],
            "forecasts": forecasts,
            "errors": {
                method: (values[i] - test.target[i]).tolist()
                for method, values in predictions.items()
            },
        })
    return rows


def add_variant_traces(rows, history, variants, chronos, truth, weight):
    records = {}
    for label, evidence in variants.items():
        prediction = blend(chronos, evidence.prediction, weight)
        for i, row in enumerate(rows):
            matches = []
            for index, distance, neighbor_weight in zip(
                evidence.indices[i], evidence.distances[i], evidence.weights[i], strict=True,
            ):
                key = str(index)
                if key not in records:
                    records[key] = historical_record(history, index, row["station"])
                matches.append({
                    "record": key, "distance": float(distance), "weight": float(neighbor_weight),
                })
            row.setdefault("variants", {})[label] = {
                "neighbors": matches, "retrieval_weight": weight,
                "retrieval": evidence.prediction[i].tolist(),
                "forecast": prediction[i].tolist(),
                "errors": (prediction[i] - truth[i]).tolist(),
            }
    return records
