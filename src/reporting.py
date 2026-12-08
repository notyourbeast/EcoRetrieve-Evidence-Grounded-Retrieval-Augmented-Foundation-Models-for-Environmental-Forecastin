"""Produce a Markdown report from the measured experiment tables."""
from pathlib import Path


def write_report(folder: Path, meta, benchmark, ablation, robustness, efficiency, depth, traces):
    folder.mkdir(parents=True, exist_ok=True)
    by_method = benchmark.set_index("method")
    fixed = by_method.loc["Fixed fusion", "mae"]
    adaptive = by_method.loc["Adaptive fusion", "mae"]
    chronos = by_method.loc["Chronos", "mae"]
    best = benchmark.loc[benchmark.mae.idxmin()]
    ablated = ablation.set_index("method").mae
    random_mean = ablated[ablated.index.str.startswith("Random")].mean()
    multivariate = ablated["Multivariate"]
    univariate = ablated["PM2.5 only"]
    latency = efficiency.set_index("method").milliseconds
    case_text = []
    for label in ("improvement", "degradation"):
        if label not in meta["cases"]:
            case_text.append(f"- Observed no adaptive-fusion {label} relative to Chronos.")
            continue
        case = meta["cases"][label]
        row = traces[case["index"]]
        distances = ", ".join(f"{item['distance']:.2f}" for item in row["neighbors"])
        dates = ", ".join(item["outcome_start"][:10] for item in row["neighbors"])
        peak_hour = max(range(len(row["truth"])), key=row["truth"].__getitem__)
        contextual = ", ".join(
            f"{name} {sum(v[col] for v in row['query_context']) / len(row['query_context']):.1f} "
            f"vs {sum(item['weight'] * sum(v[col] for v in item['context']) / len(item['context']) for item in row['neighbors']):.1f}"
            for name, col in (("PM2.5", 0), ("temperature", 2), ("wind speed", 5))
        )
        case_text.append(
            f"- **{label.title()} at {case['origin'].replace('T', ' ')[:16]}.** "
            f"Adaptive MAE changed by {case['mae_change']:+.2f} µg/m³, with relevance "
            f"{row['similarity']:.3f} and retrieval weight {row['adaptive_retrieval_weight']:.3f}. "
            f"Neighbor distances were {distances}, with outcomes starting on {dates}. "
            f"Query versus weighted historical context means were {contextual}. "
            f"At the observed peak (hour {peak_hour + 1}), the observed, Chronos, retrieved, "
            f"and adaptive values were {row['truth'][peak_hour]:.1f}, {row['chronos'][peak_hour]:.1f}, "
            f"{row['retrieval'][peak_hour]:.1f}, and {row['adaptive'][peak_hour]:.1f} µg/m³."
        )
    confidence = "lower" if adaptive < fixed else "higher" if adaptive > fixed else "equal"
    (folder / "technical_report.md").write_text(f"""# EcoRetrieve technical report

## Abstract

We evaluated historical retrieval for 24-hour PM2.5 forecasting on {meta['test_origins']} held-out origins from one Beijing monitoring station. Chronos-Bolt Tiny recorded an MAE of {chronos:.2f} µg/m³. Fixed and similarity-aware adaptive fusion recorded {fixed:.2f} and {adaptive:.2f} µg/m³. The lowest observed MAE was {best.mae:.2f} µg/m³ ({best.method}). The results are exploratory.

## Research motivation and questions

Past pollution episodes provide observable follow-up trajectories that can supplement a pretrained forecast. We asked whether retrieval improves on Chronos and specialist baselines, whether including meteorological variables improves retrieval, whether adaptive fusion improves on fixed fusion, and what CPU overhead retrieval adds.

## Related work

Chronos demonstrated probabilistic zero-shot forecasting from pretrained time-series models. Chronos-Bolt is a later patch-based model family with direct quantile forecasts. EcoRetrieve pairs its median forecast with exact nearest-neighbor retrieval and studies a distance-based weighting heuristic. [Chronos paper](https://arxiv.org/abs/2403.07815) · [Chronos-Bolt model card](https://huggingface.co/amazon/chronos-bolt-tiny)

## Dataset and preprocessing

We used the Aotizhongxin station of the UCI Beijing Multi-Site Air Quality dataset and split hourly records chronologically 70%/15%/15%. The split starts were {', '.join(date[:10] for date in meta['split_starts'])}. Input gaps were filled from the last available observation. Any window with incomplete input after forward-fill or missing observed PM2.5 anywhere in its target was excluded. Evaluation used {meta['validation_origins']} validation and {meta['test_origins']} test origins on a daily grid. [UCI dataset](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)

## Methodology and experimental design

The forecast uses 48 observed hours to predict the subsequent 24. Chronos operated zero-shot on PM2.5. XGBoost used one regressor per horizon step, with PM2.5 lags and recent environmental summaries. The persistence methods repeat the last hour and the previous day's hourly profile respectively.

We indexed {meta['historical_windows']} training windows at six-hour intervals. Per-variable means and standard deviations came from raw training observations. Euclidean distances were computed on flattened standardized contexts. Inverse-distance weights were shared by all retrieval methods. The main benchmark kept k={meta['config']['neighbors']}. Fixed fusion used Chronos weight {meta['fixed_alpha']:.2f}. Adaptive fusion multiplied an exponential relevance score by {meta['adaptive_max_weight']:.2f}, with distance scale {meta['distance_scale']:.2f} set to the median validation mean neighbor distance. Weight hyperparameters minimised validation MAE.

## Quantitative results

{benchmark.round(3).to_markdown(index=False)}

Adaptive MAE was {confidence} relative to fixed fusion in the main benchmark. MAE and RMSE are in µg/m³. Relative improvement uses matched Chronos predictions as the reference.

![Forecasting benchmark](../figures/benchmark.png)

## Retrieval relevance

All arms use fixed fusion with identical weights and k. Random draws use distances in the six-variable feature space when weighting selected trajectories. Random mean MAE across the three seeds was {random_mean:.2f}. PM2.5-only and multivariate MAE were {univariate:.2f} and {multivariate:.2f} µg/m³. The ablation compares the pollutant-only feature set with a joint addition of PM10 and weather.

{ablation.round(3).to_markdown(index=False)}

The supplementary depth sweep holds the main fixed fusion weight constant. The validation-selected depth was {meta['depth_validation_choice']}.

{depth[['k', 'validation_mae', 'mae']].round(3).to_markdown(index=False)}

## Pollution regimes and failure cases

We defined extreme hours as observed PM2.5 at or above the observed training 90th percentile ({meta['threshold']:.2f} µg/m³). Origins may contribute to both subgroups.

{robustness[['subgroup', 'method', 'origins', 'hours', 'mae']].round(3).to_markdown(index=False)}

{chr(10).join(case_text)}

![Selected case forecast](../figures/forecast.png)

![Retrieved historical trajectories](../figures/evidence.png)

## Computational efficiency

CPU runs used {meta['hardware']}, single-thread settings and batched Chronos forecasting (configured batch size {meta['config']['batch_size']}). The latency profile uses warmed, uncached calls at batch size one over {int(efficiency.origins.iloc[0])} test origins. Timings exclude loading weights, fitting models, constructing the index and writing artifacts. Fixed fusion totals sum its component timings. Adaptive fusion totals use a wall-clock measurement. Chronos averaged {latency['Chronos']:.3f} ms per profiled origin, nearest-neighbor retrieval {latency['Nearest neighbors']:.3f} ms and adaptive fusion end to end {latency['Adaptive fusion']:.3f} ms. The two Chronos evaluation calls, which can read the forecast cache, took {meta['forecast_cache_call_seconds']:.3f} s combined. The historical arrays occupy {meta['historical_array_bytes']:,} bytes, excluding Python and index object overhead.

{efficiency.round(3).to_markdown(index=False)}

## Limitations and future work

The results describe a single station and a limited number of full-label forecast days. Complete-case scoring may underrepresent outages. The chronological test controls local fitting and retrieval, while inclusion of these observations in foundation-model pretraining remains unverified. Weather similarity is an observational association. The relevance score is a heuristic and has no uncertainty calibration. Follow-up work could evaluate cross-station transfer, season-specific error, forecast uncertainty and the separate contribution of PM10 versus meteorology.

## References

- Zhang et al. (2017), *Cautionary tales on air-quality improvement in Beijing*. [DOI](https://doi.org/10.1098/rspa.2017.0457)
- Ansari et al. (2024), *Chronos: Learning the Language of Time Series*. [Paper](https://arxiv.org/abs/2403.07815)
- Amazon Science, *Chronos-Bolt Tiny*. [Model card](https://huggingface.co/amazon/chronos-bolt-tiny)
""")
