# EcoRetrieve

EcoRetrieve evaluates whether historical air-quality observations improve hourly PM2.5 forecasts from Chronos-Bolt Tiny at Beijing's Aotizhongxin station. The original benchmark compares seven forecasting methods on identical, chronologically held-out windows. A separate holdout evaluates output-head adaptation with retrieval on and off.

## Run the experiment

Use Python 3.13 for the measured environment. XGBoost needs an OpenMP runtime on macOS, available through `brew install libomp` or an existing Conda installation. If OpenMP is supplied by another Conda environment, put its library directory on `DYLD_LIBRARY_PATH`.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python run_experiment.py --smoke
python run_experiment.py --output data/runs/original
```

The first run downloads the public UCI archive and Chronos weights if they are missing. Use `--data` for a local UCI archive or station CSV, `--model` for a local Hugging Face model snapshot, and `--output` to choose another output directory. Smoke mode uses three validation and test forecast origins and a smaller specialist training sample. It writes under `smoke/`. The full configuration lives in `config.yaml`. The origin caps are maxima because missing labels remove windows before sampling. The inference cache lives alongside the input data.

## Learn alongside the implementation

| Read | Fundamental | What to look for |
| --- | --- | --- |
| [Preprocessing](src/preprocessing.py) and [windowing](src/windowing.py) | Forecast origins and leakage | A context is the 48 hours before the origin. Targets are the 24 hours starting at the origin. Only past observations fill input gaps. |
| [Baselines](src/baselines.py) | Persistence, seasonality and supervised learning | Persistence repeats the latest value. Seasonal persistence repeats yesterday's pattern. The specialist trains one XGBoost regressor per forecast hour. |
| [Foundation model](src/foundation_model.py) | Pretraining, zero-shot inference and quantiles | Chronos uses pretrained weights directly. Its 0.5 quantile is the median and serves as the point forecast. |
| [Retrieval](src/retrieval.py) | Standardisation, Euclidean distance and weighted averages | Each variable is centred and scaled using the training split. Historical contexts are compared hour by hour. Their subsequent observed PM2.5 trajectories are averaged using inverse-distance weights. |
| [Fusion](src/fusion.py) | Hyperparameter selection and relevance gating | Fixed fusion uses one weight. Adaptive fusion multiplies a validation-selected maximum by a relevance score. At one distance scale that score is about 0.37. |
| [Evaluation](src/evaluation.py) | MAE, RMSE and subgroup evaluation | MAE averages absolute errors. Squaring errors before averaging gives RMSE more sensitivity to large misses. |

Try tracing one origin from its input context through the neighbors and signed errors in `results/evidence_traces.json`. Check that every outcome timestamp precedes the origin. Then compare that origin's fixed and adaptive retrieval weights and see which forecast came closer to the observations.

## Outputs

- `results/` contains benchmark, ablation, robustness, depth and efficiency tables, run metadata, and machine-readable evidence traces. Context arrays use the column order recorded in the trace header.
- `figures/` contains the original benchmark plots and the [head-adaptation comparison](figures/fine_tuning/figure_10_chronos_comparison.png).
- The [research report](report/research_report_updated.md) covers both experiments.

Sources include the [UCI Beijing Multi-Site Air Quality dataset](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) and the [Amazon Chronos-Bolt Tiny model card](https://huggingface.co/amazon/chronos-bolt-tiny).

## Forecast from a new context

Once you have a trained historical index and the validation parameters from `results/run.json`, the inference components accept a batch of contexts and their forecast origins. Context arrays are shaped `(batch, 48, 6)` in the feature order documented in the traces. Origins are NumPy datetimes marking the first unobserved hour. Forward-fill the input using observations available at the time.

```python
chronos = foundation.predict(contexts)
evidence = historical_index.query(contexts, origins, k=5)
scores = relevance(evidence.distances, distance_scale)
forecast = blend(chronos, evidence.prediction, maximum_retrieval_weight * scores)
```

The `Evidence` object includes neighbor indices, distances, aggregation weights and the retrieval forecast. The indices resolve to hourly contexts, origins and target trajectories in `historical_index.windows`. Full-run ablation and depth evidence resolves through the `variant_records` object in the JSON trace.

## Reproduce the measured results

Keep the saved output as the reference and rerun to a separate directory.
`--no-cache` bypasses saved Chronos forecasts for compatibility checking and
evaluation. Model weights can still be read from a local snapshot.

```sh
python run_experiment.py --no-cache --output data/reproduction/rerun
python verify_reproduction.py results data/reproduction/rerun/results
```

The comparison checks the four accuracy tables exactly and parses the JSON to
compare predictions, historical evidence, input checksums and configuration.
The benchmark's measured durations vary between runs. On this Mac the run
used the existing OpenMP library exposed via `DYLD_LIBRARY_PATH="$PWD/.venv/openmp"`.

## Chronos-Bolt output-head adaptation

This single-station time-series pilot uses a retrospective pre-2017 holdout.
Train through 31 August 2016, select the head and calibrate retrieval on
September, then evaluate on daily midnight origins in Beijing time from 1
October through 30 December. Of 91 test days, 84 had all 24 observed targets.
The test dates alone cannot rule out overlap with foundation-model pretraining.

Use the same install and macOS OpenMP setup as above. On a fresh checkout,
save the public Chronos-Bolt Tiny checkpoint to the local path expected by
the adaptation script. The dataset downloads automatically if it is missing.

```sh
mkdir -p data/chronos-bolt-tiny
MODEL_URL=https://huggingface.co/amazon/chronos-bolt-tiny/resolve/main
curl -fL "$MODEL_URL/config.json" -o data/chronos-bolt-tiny/config.json
curl -fL "$MODEL_URL/model.safetensors" -o data/chronos-bolt-tiny/model.safetensors
shasum -a 256 data/chronos-bolt-tiny/model.safetensors
```

The measured checkpoint has SHA-256
`75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32`.
If you already have this snapshot, pass its directory with `--model`.
Choose an unused output directory for the smoke run, full benchmark, and
fresh-process reload check.

```sh
RUN=results/fine_tuning/reproduction
python run_fine_tuning.py --smoke --output "$RUN"
python run_fine_tuning.py --output "$RUN/full"
python run_fine_tuning.py --verify-from "$RUN/full" --output "$RUN/reload"
python -m pytest -q
```

AdamW trained only `output_patch_embedding` using Chronos-Bolt's native
quantile loss. The first epoch had the lowest September median-forecast MAE
of the three (25.0468 µg/m³). Training and the epoch validation passes took
2.95 seconds on the local CPU. The output head changed and the remaining
weights had identical hashes before and after training. The changed head
contains 1,001,600 of 8,652,672 scalar parameters (11.575615%). Both
Chronos variants use the same five-neighbor retrieval and the same adaptive
blend calibrated using frozen September forecasts.

On the test set, head tuning reduced standalone Chronos MAE from 57.74 to
55.03 µg/m³. Retrieval reduced the tuned MAE further to 53.96 µg/m³.
XGBoost had the lowest MAE (48.75 µg/m³) and RMSE (70.58 µg/m³).
The held-out values describe this station and period. Differences are
descriptive, and the original benchmark uses a different evaluation split.

See the [full benchmark](results/fine_tuning/full/benchmark.csv),
[epoch log](results/fine_tuning/full/epochs.csv),
[per-origin forecasts](results/fine_tuning/full/predictions.csv),
[saved head](results/fine_tuning/full/head.safetensors),
[run metadata](results/fine_tuning/full/run.json), and
[reload verification](results/fine_tuning/reload/run.json). The reload
checks the predictions and scores byte for byte with forecast caching
disabled. Each date in the forecast CSV represents midnight Beijing time.
