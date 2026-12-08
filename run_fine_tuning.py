"""Adapt only Chronos-Bolt's output head and rerun EcoRetrieve on a pre-2017 holdout."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from safetensors.torch import load_file, save_file
from threadpoolctl import threadpool_limits

from src.baselines import persistence, predict_specialist, seasonal_persistence, train_specialist
from src.evaluation import metrics
from src.foundation_model import Foundation
from src.fusion import blend, relevance, tune
from src.preprocessing import FEATURES, load_station
from src.retrieval import HistoricalIndex
from src.windowing import make_windows

ROOT = Path(__file__).resolve().parent
SEED = 42
STATION = "Aotizhongxin"
CONTEXT = 48
HORIZON = 24
BATCH_SIZE = 32
NEIGHBORS = 5
TRAIN_END = "2016-09-01"
VALIDATION_END = "2016-10-01"
TEST_END = "2016-12-31"
HEAD_PREFIX = "output_patch_embedding."


def pm25_inputs(windows):
    return torch.from_numpy(np.ascontiguousarray(windows.context[:, :, 0], dtype=np.float32))


def training_tensors(windows):
    targets = torch.from_numpy(np.ascontiguousarray(windows.target, dtype=np.float32))
    return pm25_inputs(windows), targets


def forecasts(pipeline, windows):
    inputs = pm25_inputs(windows)
    batches = []
    with torch.inference_mode():
        for batch in inputs.split(BATCH_SIZE):
            quantiles, _ = pipeline.predict_quantiles(
                batch, prediction_length=HORIZON, quantile_levels=[0.5],
            )
            batches.append(quantiles[..., 0])
    prediction = torch.cat(batches).cpu().numpy()
    if prediction.shape != windows.target.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid Chronos forecasts")
    return prediction


def state_hash(model, head):
    digest = hashlib.sha256()
    for name, value in model.named_parameters():
        if name.startswith(HEAD_PREFIX) == head:
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def head_state(model):
    return {key: value.detach().cpu().contiguous().clone()
            for key, value in model.output_patch_embedding.state_dict().items()}


def mae(pred, truth):
    return float(np.abs(pred - truth).mean())


def train_head(pipeline, train, validation, parameters, epochs):
    """Fit the output head and restore the epoch with the lowest validation MAE."""
    model = pipeline.model
    inputs, targets = training_tensors(train)
    optimizer = torch.optim.AdamW(parameters, lr=1e-4)
    generator = torch.Generator().manual_seed(SEED)
    best_mae = float("inf")
    log = []

    # Keep dropout disabled while fitting the head. Eval mode still allows gradients.
    for epoch in range(1, epochs + 1):
        losses = []
        batches = torch.randperm(len(inputs), generator=generator).split(BATCH_SIZE)
        for rows in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = model(context=inputs[rows], target=targets[rows]).loss
            if loss is None or not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))

        validation_mae = mae(forecasts(pipeline, validation), validation.target)
        log.append({
            "epoch": epoch,
            "updates": len(losses),
            "train_quantile_loss": float(np.mean(losses)),
            "validation_mae": validation_mae,
        })
        print(
            f"Epoch {epoch}: {len(losses)} steps, validation MAE {validation_mae:.4f}",
            flush=True,
        )
        if validation_mae < best_mae:
            best_mae = validation_mae
            selected_epoch = epoch
            best_weights = head_state(model)

    model.output_patch_embedding.load_state_dict(best_weights)
    return selected_epoch, log


def score_holdout(pipeline, frozen_model, index, train, test, retrieval_cap, distance_scale):
    """Apply one retrieval rule to both Chronos models on the same test windows."""
    evidence = index.query(test.context, test.origin, NEIGHBORS)
    weight = retrieval_cap * relevance(evidence.distances, distance_scale)
    tuned = forecasts(pipeline, test)
    frozen = frozen_model.predict(test.context, use_cache=False)
    if np.array_equal(frozen, tuned):
        raise ValueError("Adaptation did not change forecasts")
    specialist = train_specialist(train, SEED)
    predictions = {
        "Persistence": persistence(test.context, HORIZON),
        "Seasonal persistence": seasonal_persistence(test.context, HORIZON),
        "XGBoost": predict_specialist(specialist, test.context),
        "Historical neighbors": evidence.prediction,
        "Frozen Chronos": frozen,
        "Frozen Chronos + retrieval": blend(frozen, evidence.prediction, weight),
        "Head-tuned Chronos": tuned,
        "Head-tuned Chronos + retrieval": blend(tuned, evidence.prediction, weight),
    }
    benchmark = pd.DataFrame([
        metrics(name, values, test.target, frozen)
        for name, values in predictions.items()
    ])
    forecast_rows = pd.DataFrame({
        "origin_beijing": np.repeat(test.origin, HORIZON),
        "lead_hour": np.tile(np.arange(1, HORIZON + 1), len(test.origin)),
        "observed_pm25": test.target.ravel(), "retrieval_weight": np.repeat(weight.ravel(), HORIZON),
        **{name: values.ravel() for name, values in predictions.items()},
    })
    return benchmark, forecast_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/beijing.zip")
    parser.add_argument("--model", type=Path, default=ROOT / "data/chronos-bolt-tiny")
    parser.add_argument("--output", type=Path, default=ROOT / "results/fine_tuning")
    parser.add_argument("--verify-from", type=Path, help="Reload a saved head instead of training again")
    parser.add_argument("--smoke", action="store_true", help="Run two optimizer steps on a tiny subset")
    args = parser.parse_args()
    if args.smoke and args.verify_from:
        parser.error("Use --smoke or --verify-from, not both")
    output = args.output / "smoke" if args.smoke else args.output
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "run.json"
    if any(output.iterdir()):
        parser.error("Choose an unused --output directory to preserve previous results")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    started = perf_counter()
    model_path, data_path = args.model.resolve(), args.data.resolve()
    frame = load_station(data_path, STATION)
    raw = frame.to_numpy(dtype=float)
    filled = frame.ffill().to_numpy(dtype=float)
    dates = frame.index.to_numpy()
    train_end, validation_end, test_end = frame.index.searchsorted([TRAIN_END, VALIDATION_END, TEST_END])
    history = make_windows(raw, filled, dates, 0, train_end, CONTEXT, HORIZON, 6)
    train = history
    if args.smoke:
        train = make_windows(raw, filled, dates, 0, train_end, CONTEXT, HORIZON, 6, cap=64)
    validation = make_windows(
        raw, filled, dates, train_end, validation_end, CONTEXT, HORIZON, 24,
        4 if args.smoke else None,
    )
    pipeline = BaseChronosPipeline.from_pretrained(str(model_path), device_map="cpu", dtype=torch.float32)
    model = pipeline.model
    model.eval()
    frozen_val = forecasts(pipeline, validation)
    wrapper = Foundation(str(model_path), BATCH_SIZE, HORIZON, output)
    np.testing.assert_array_equal(frozen_val, wrapper.predict(validation.context, use_cache=False))
    index = HistoricalIndex(history, raw[:train_end], list(range(len(FEATURES))))
    val_evidence = index.query(validation.context, validation.origin, NEIGHBORS)
    _, retrieval_cap, distance_scale = tune(frozen_val, val_evidence, validation.target)
    backbone_before, head_before = state_hash(model, False), state_hash(model, True)
    model.requires_grad_(False)
    model.output_patch_embedding.requires_grad_(True)
    trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    expected_names = [name for name, _ in model.named_parameters() if name.startswith(HEAD_PREFIX)]
    if not trainable_names or trainable_names != expected_names:
        raise ValueError("Unexpected trainable parameters")
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in model.parameters())
    if not 0 < n_params < n_total:
        raise ValueError("Expected head-only adaptation")
    log = []
    train_seconds = 0.0
    if args.verify_from:
        previous = json.loads((args.verify_from / "run.json").read_text())
        model.output_patch_embedding.load_state_dict(load_file(str(args.verify_from / "head.safetensors")))
        if state_hash(model, True) != previous["tuned_head_hash"] or backbone_before != previous["backbone_hash"]:
            raise ValueError("Checkpoint or pretrained backbone differs from recorded run")
        selected = previous["selected_epoch"]
    else:
        started_training = perf_counter()
        selected, log = train_head(
            pipeline, train, validation, params, epochs=1 if args.smoke else 3,
        )
        train_seconds = perf_counter() - started_training
    if state_hash(model, False) != backbone_before or state_hash(model, True) == head_before:
        raise ValueError("Expected changed head and identical frozen backbone")

    # The test set is created and scored only after head and fusion choices are locked.
    test = make_windows(
        raw, filled, dates, validation_end, test_end, CONTEXT, HORIZON, 24,
        4 if args.smoke else None,
    )
    benchmark, forecast_rows = score_holdout(
        pipeline, wrapper, index, train, test, retrieval_cap, distance_scale,
    )
    predictions_csv = forecast_rows.to_csv(index=False)
    benchmark_csv = benchmark.to_csv(index=False)
    if args.verify_from:
        if predictions_csv != (args.verify_from / "predictions.csv").read_text():
            raise ValueError("Reloaded predictions differ from the saved forecasts")
        if benchmark_csv != (args.verify_from / "benchmark.csv").read_text():
            raise ValueError("Reloaded benchmark scores differ from the saved scores")
    training_log = pd.DataFrame(log)
    if not args.verify_from:
        training_log.to_csv(output / "epochs.csv", index=False)
        if not args.smoke:
            save_file(head_state(model), str(output / "head.safetensors"))
    (output / "benchmark.csv").write_text(benchmark_csv)
    (output / "predictions.csv").write_text(predictions_csv)
    with (model_path / "model.safetensors").open("rb") as f:
        checkpoint_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    with data_path.open("rb") as f:
        dataset_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    candidate_test_dates = pd.date_range(VALIDATION_END, TEST_END, inclusive="left")
    candidate_validation_dates = pd.date_range(TRAIN_END, VALIDATION_END, inclusive="left")
    metadata_path.write_text(json.dumps(dict(
        station=STATION, seed=SEED, context=CONTEXT, horizon=HORIZON, timezone="Asia/Shanghai",
        exclusive_cutoffs=[TRAIN_END, VALIDATION_END, TEST_END], train_origins=len(train.origin),
        validation_origins=len(validation.origin), test_origins=len(test.origin),
        first_test_origin=str(test.origin[0]), last_test_origin=str(test.origin[-1]),
        frozen_validation_mae=mae(frozen_val, validation.target), selected_epoch=selected,
        trainable_parameters=n_params, total_parameters=n_total,
        trainable_parameter_share=n_params / n_total, trainable_parameter_names=trainable_names,
        backbone_hash=backbone_before, frozen_inference_matches_existing=True,
        eligible_training_history=len(history.origin),
        candidate_validation_origins=len(candidate_validation_dates),
        candidate_test_origins=len(candidate_test_dates),
        frozen_head_hash=head_before, tuned_head_hash=state_hash(model, True),
        retrieval_k=NEIGHBORS, retrieval_max_weight=float(retrieval_cap), retrieval_scale=float(distance_scale),
        retrieval_calibration="frozen September forecasts, shared by both variants",
        excluded_test_dates=sorted(
            set(candidate_test_dates.strftime("%Y-%m-%d"))
            - set(pd.DatetimeIndex(test.origin).strftime("%Y-%m-%d"))
        ) if not args.smoke else None,
        checkpoint_sha256=checkpoint_sha256, dataset_sha256=dataset_sha256,
        dependency_versions={name: version(name) for name in ("torch", "chronos-forecasting", "numpy", "pandas", "xgboost", "scikit-learn")},
        training_seconds=train_seconds, wall_seconds=perf_counter() - started,
        reproduced_predictions=bool(args.verify_from), smoke=args.smoke,
    ), indent=2) + "\n")
    print(benchmark[["method", "mae", "rmse"]].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
