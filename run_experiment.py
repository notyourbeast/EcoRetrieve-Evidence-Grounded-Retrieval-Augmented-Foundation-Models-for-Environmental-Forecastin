"""Execute the EcoRetrieve experiment from data preparation through reporting."""
import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import yaml

from src.baselines import persistence, predict_specialist, seasonal_persistence, train_specialist
from src.evaluation import metrics
from src.evidence import add_variant_traces, benchmark_traces
from src.foundation_model import Foundation
from src.fusion import blend, relevance, tune
from src.preprocessing import FEATURES, load_station
from src.reporting import write_report
from src.retrieval import HistoricalIndex
from src.windowing import make_windows


def timed(call):
    start = perf_counter()
    result = call()
    return result, 1000 * (perf_counter() - start)


def profile(foundation, index, models, test, cfg, parameters):
    alpha, maximum, scale = parameters
    repeats = min(20, len(test.origin))
    foundation.predict(test.context[:1], use_cache=False)
    per_origin = []
    for i in range(repeats):
        context = test.context[i:i + 1]
        origin = test.origin[i:i + 1]
        horizon = cfg["horizon"]
        _, persistence_ms = timed(lambda: persistence(context, horizon))
        _, seasonal_ms = timed(lambda: seasonal_persistence(context, horizon))
        _, specialist_ms = timed(lambda: predict_specialist(models, context))

        start = perf_counter()
        chronos, chronos_ms = timed(lambda: foundation.predict(context, use_cache=False))
        evidence, retrieval_ms = timed(lambda: index.query(context, origin, cfg["neighbors"]))
        _, adaptive_ms = timed(
            lambda: blend(chronos, evidence.prediction, maximum * relevance(evidence.distances, scale))
        )
        adaptive_total_ms = (perf_counter() - start) * 1000
        _, fixed_ms = timed(lambda: blend(chronos, evidence.prediction, 1 - alpha))
        per_origin.append([
            persistence_ms, seasonal_ms, specialist_ms, chronos_ms, retrieval_ms,
            chronos_ms + retrieval_ms + fixed_ms, adaptive_total_ms, adaptive_ms, fixed_ms,
        ])
    methods = [
        "Persistence", "Seasonal persistence", "XGBoost", "Chronos", "Nearest neighbors",
        "Fixed fusion", "Adaptive fusion", "Adaptive fusion arithmetic", "Fixed fusion arithmetic",
    ]
    return pd.DataFrame({
        "method": methods, "milliseconds": np.mean(per_origin, axis=0),
        "origins": repeats, "batch_size": 1,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/beijing.zip"))
    parser.add_argument("--model")
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-cache", action="store_true", help="Recompute all Chronos forecasts")
    parser.add_argument("--skip-report", action="store_true", help="Skip the generated Markdown summary")
    parser.add_argument("--skip-figures", action="store_true", help="Skip figure rendering")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.model:
        cfg["model"] = args.model
    output = args.output if not args.smoke else args.output / "smoke"
    result_dir = output / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    horizon, context = cfg["horizon"], cfg["context"]
    if context < 24 or horizon < 1 or cfg["stride"] < max(24, horizon):
        parser.error("Use context >= 24, horizon >= 1, and stride >= max(24, horizon)")

    frame = load_station(args.data, cfg["station"])
    raw = frame.to_numpy(dtype=float)
    filled = frame.ffill().to_numpy(dtype=float)
    dates = frame.index.to_numpy()
    train_end = int(len(frame) * cfg["train_fraction"])
    validation_end = int(len(frame) * (cfg["train_fraction"] + cfg["validation_fraction"]))

    def windows(start, stop, stride=1, cap=None):
        return make_windows(raw, filled, dates, start, stop, context, horizon, stride, cap)

    history = windows(0, train_end, stride=6)
    validation = windows(train_end, validation_end, cfg["stride"], 3 if args.smoke else cfg["validation_origins"])
    test = windows(validation_end, len(frame), cfg["stride"], 3 if args.smoke else cfg["test_origins"])
    local_model = args.data.parent / Path(cfg["model"]).name
    model_source = str(local_model) if not args.model and (local_model / "model.safetensors").is_file() else cfg["model"]
    foundation = Foundation(model_source, cfg["batch_size"], horizon, args.data.parent / "forecast_cache")
    # Check compatibility against one actual input before running full batches.
    foundation.predict(validation.context[:1], use_cache=not args.no_cache)
    print("Chronos compatibility check passed.", flush=True)
    start = perf_counter()
    val_forecast = foundation.predict(validation.context, use_cache=not args.no_cache)
    chronos = foundation.predict(test.context, use_cache=not args.no_cache)
    foundation_seconds = perf_counter() - start

    specialist_train = windows(0, train_end, stride=6, cap=150 if args.smoke else None)
    models = train_specialist(specialist_train, cfg["seed"])
    multi = HistoricalIndex(history, raw[:train_end], list(range(len(FEATURES))))
    uni = HistoricalIndex(history, raw[:train_end], [0])
    depths = sorted({1, 3, 5, 10, cfg["neighbors"]})
    k = cfg["neighbors"]
    val_neighbors = multi.query(validation.context, validation.origin, max(depths))
    test_neighbors = multi.query(test.context, test.origin, max(depths))
    evidence = test_neighbors.top(k, history.target)
    parameters = tune(val_forecast, val_neighbors.top(k, history.target), validation.target)
    alpha, maximum, scale = parameters
    scores = relevance(evidence.distances, scale)
    weights = maximum * scores
    predictions = {
        "Persistence": persistence(test.context, horizon),
        "Seasonal persistence": seasonal_persistence(test.context, horizon),
        "XGBoost": predict_specialist(models, test.context),
        "Chronos": chronos,
        "Nearest neighbors": evidence.prediction,
        "Fixed fusion": blend(chronos, evidence.prediction, 1 - alpha),
        "Adaptive fusion": blend(chronos, evidence.prediction, weights),
    }
    benchmark = pd.DataFrame([
        metrics(method, prediction, test.target, chronos) for method, prediction in predictions.items()
    ])
    ablation_rows = []
    variants = {"PM2.5 only": uni.query(test.context, test.origin, k), "Multivariate": evidence}
    for seed in range(cfg["seed"], cfg["seed"] + 3):
        variants[f"Random (seed {seed})"] = multi.query(test.context, test.origin, k, random_seed=seed)
    for label, candidate in variants.items():
        prediction = blend(chronos, candidate.prediction, 1 - alpha)
        ablation_rows.append(metrics(label, prediction, test.target, chronos))
    ablation = pd.DataFrame(ablation_rows)

    depth_rows = []
    for count in depths:
        val_evidence = val_neighbors.top(count, history.target)
        eval_evidence = test_neighbors.top(count, history.target)
        variants[f"Depth k={count}"] = eval_evidence
        validation_mae = np.abs(blend(val_forecast, val_evidence.prediction, 1 - alpha) - validation.target).mean()
        row = metrics("Fixed fusion", blend(chronos, eval_evidence.prediction, 1 - alpha), test.target, chronos)
        depth_rows.append(dict(row, k=count, validation_mae=validation_mae))
    depth = pd.DataFrame(depth_rows)
    selected_k = int(depth.loc[depth.validation_mae.idxmin(), "k"])
    threshold = float(np.nanpercentile(raw[:train_end, 0], 90))
    extreme = test.target >= threshold
    robustness = pd.DataFrame([
        dict(metrics(method, prediction, test.target, chronos, mask), subgroup=subgroup)
        for subgroup, mask in (("Normal", ~extreme), ("Extreme", extreme))
        for method, prediction in predictions.items()
    ])
    efficiency = profile(foundation, multi, models, test, cfg, parameters)
    evidence_traces = benchmark_traces(test, history, evidence, scores, weights, predictions, cfg["station"])
    variant_records = add_variant_traces(evidence_traces, history, variants, chronos, test.target, 1 - alpha)
    for row in evidence_traces:
        row["fixed_retrieval_weight"] = 1 - alpha

    changes = np.abs(predictions["Adaptive fusion"] - test.target).mean(axis=1) - np.abs(chronos - test.target).mean(axis=1)
    cases = {}
    if changes.min() < 0:
        cases["improvement"] = int(changes.argmin())
    if changes.max() > 0:
        cases["degradation"] = int(changes.argmax())
    with args.data.open("rb") as source:
        data_sha256 = file_digest(source, "sha256").hexdigest()
    metadata = {
        "data_sha256": data_sha256, "model_weights_sha256": foundation.weights_sha256,
        "config": cfg, "validation_origins": len(validation.origin), "test_origins": len(test.origin),
        "split_starts": [str(dates[i]) for i in (0, train_end, validation_end)],
        "threshold": threshold, "fixed_alpha": alpha, "adaptive_max_weight": maximum,
        "distance_scale": scale, "depth_validation_choice": selected_k,
        "historical_windows": len(history.origin),
        "historical_array_bytes": sum(array.nbytes for array in (
            history.context, history.target, history.origin, multi.vectors, uni.vectors, multi.outcome_end,
        )),
        "forecast_cache_call_seconds": foundation_seconds,
        "forecast_cache_enabled": not args.no_cache,
        "hardware": platform.platform(),
        "versions": {package: version(package) for package in (
            "chronos-forecasting", "numpy", "pandas", "torch", "xgboost", "scikit-learn",
        )},
        "cases": {label: {"index": i, "origin": evidence_traces[i]["origin"], "mae_change": float(changes[i])}
                  for label, i in cases.items()},
    }

    for name, table in (
        ("benchmark", benchmark), ("ablation", ablation), ("depth", depth),
        ("robustness", robustness), ("efficiency", efficiency),
    ):
        table.to_csv(result_dir / f"{name}.csv", index=False)
    (result_dir / "evidence_traces.json").write_text(json.dumps({
        "context_columns": FEATURES, "metadata": metadata, "predictions": evidence_traces,
        "variant_records": variant_records,
    }, separators=(",", ":"), allow_nan=False))
    (result_dir / "run.json").write_text(json.dumps(metadata, indent=2))
    if not args.skip_figures:
        from src.visualisation import diagnostic_figures, figures

        case_index = cases.get("degradation", cases.get("improvement", 0))
        figures(output / "figures", benchmark, ablation, depth, robustness, efficiency, evidence_traces[case_index])
        diagnostic_figures(output / "figures", evidence_traces, cases)
    if not args.skip_report:
        write_report(
            output / "report", metadata, benchmark, ablation,
            robustness, efficiency, depth, evidence_traces,
        )
    print(benchmark.to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
