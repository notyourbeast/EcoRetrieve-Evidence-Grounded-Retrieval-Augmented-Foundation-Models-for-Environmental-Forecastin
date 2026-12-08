# EcoRetrieve
## Evidence-grounded retrieval for 24-hour PM2.5 forecasting

### Abstract

EcoRetrieve tests whether previously observed pollution trajectories can improve a pretrained time-series forecast. Given 48 hours of pollution and weather observations from Beijing’s Aotizhongxin station, the system predicts the next 24 hourly PM2.5 concentrations. It uses Chronos-Bolt Tiny for the foundation forecast and retrieves historical windows whose subsequent pollution trajectories were already observed by the forecast origin. The evaluation covers 100 held-out origins and 2,400 forecast hours. Adaptive retrieval reduced MAE from 45.68 to 44.97 µg/m³ relative to Chronos, a 1.55% improvement. Persistence achieved the lowest MAE at 40.72 µg/m³, and XGBoost scored 44.79 µg/m³. Adaptive fusion increased error on extreme-pollution hours. These results describe one station and the original held-out period.

A separate retrospective pre-2017 holdout evaluated head-only adaptation. On 84 complete daily origins, head tuning reduced Chronos MAE from 57.74 to 55.03 µg/m³, and shared retrieval reduced it further to 53.96 µg/m³. XGBoost led that holdout at 48.75 µg/m³.

## 1. Project description and research questions

A forecast origin is the first hour the system has to predict. At that time, a forecaster might have a useful historical analogue, such as a prior 48-hour episode with similar pollutant levels and weather. If the pollution that followed that episode is known, it can supply a second forecast. EcoRetrieve tests the contribution of that historical evidence and stores the observations that led to each retrieval prediction.

| Research question | Comparison |
|---|---|
| Can retrieval improve a pretrained forecast? | Chronos versus retrieval alone, fixed fusion, adaptive fusion, persistence and XGBoost |
| Does adding weather and PM10 improve retrieval? | Random, PM2.5-only and six-variable retrieval under the same fixed fusion rule |
| Can distance-based weighting improve on fixed fusion? | Validation-selected fixed and adaptive fusion, plus case-level and pollution-regime comparisons |
| What does retrieval cost at inference? | Warmed CPU timing for the model, retrieval, fusion arithmetic and combined inference |

The Chronos paper provides background on pretrained probabilistic time-series forecasting. The checkpoint used here is Chronos-Bolt Tiny, described in Amazon’s separate model card. Bolt divides the input sequence into patches and directly forecasts quantiles for future steps. The original benchmark uses a frozen checkpoint. The extension in Section 9 adapts its output head. [Chronos paper](https://arxiv.org/abs/2403.07815) · [Chronos-Bolt Tiny model card](https://huggingface.co/amazon/chronos-bolt-tiny)

## 2. Data source and coverage

The UCI Beijing Multi-Site Air Quality dataset contains 420,768 hourly records from 12 monitoring sites. UCI attributes pollution measurements to the Beijing Municipal Environmental Monitoring Center and meteorological observations to the China Meteorological Administration. The archive associates each air-quality site with its nearest weather station. EcoRetrieve reads the Aotizhongxin station CSV inside the UCI archive. Its 35,064 rows run from 1 March 2013 at 00:00 through 28 February 2017 at 23:00. The source station file contains unique hourly timestamps and covers every hour over this interval. Reported times use the calendar fields as supplied by the dataset. [UCI dataset record and variable definitions](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) · [Study accompanying the dataset](https://doi.org/10.1098/rspa.2017.0457)

**Table 1. Variables and observed missing values before gap filling**

| Field | Role | Unit | Train | Validation | Test | Total |
|---|---|---|---:|---:|---:|---:|
| PM2.5 | Predictor and observed forecast target | µg/m³ | 730 | 108 | 87 | 925 |
| PM10 | Predictor | µg/m³ | 590 | 53 | 75 | 718 |
| TEMP | Air temperature | °C | 2 | 0 | 18 | 20 |
| PRES | Atmospheric pressure | hPa | 2 | 0 | 18 | 20 |
| DEWP | Dew-point temperature | °C | 2 | 0 | 18 | 20 |
| WSPM | Wind speed | m/s | 2 | 0 | 12 | 14 |

PM2.5 was missing in 2.64% of station hours. PM10 was missing in 2.05%. Missingness was counted separately by variable, so several missing values can occur in the same row. The pipeline uses these six columns in the listed order and reconstructs the time index from the year, month, day and hour columns.

## 3. Processing, cleaning and chronological evaluation

1. **Order by time.** Construct timestamps, sort them and use a regular hourly index. For this station the source already spans the complete hourly grid.
2. **Preserve observed labels.** Retain raw PM2.5 for specialist training, historical outcomes and scoring. Drop a candidate window if any of its 24 target values is missing.
3. **Fill inputs from the past.** Forward-fill each input column independently with its latest observed value. The raw series stays intact and any context still missing after forward-fill is excluded. All missing input cells in this station had an earlier observed value available. The code applies no interpolation, backward filling, smoothing, outlier clipping or explicit maximum carry-forward duration.
4. **Create complete windows.** For an origin at hour t, the 48-row input covers t−48 through t−1. The 24 targets cover t through t+23. A validation or test context may begin before its split boundary, since those observations were available at the time. The entire target must remain inside its own split.
5. **Select common evaluation origins.** Candidate training origins are six hours apart and validation/test origins start 24 hours apart on each split’s own grid. After screening, the evaluation caps select evenly spaced indices from the eligible list, including its first and last entries for the measured configuration. All methods use the same test windows and target values.

**Table 2. Chronological split, window eligibility and final sample**

| Split | First and last hourly records, inclusive | Hourly rows | Candidate origins | Eligible | Used |
|---|---|---:|---:|---:|---:|
| Train | 2013-03-01 00:00 to 2015-12-18 15:00 | 24,544 | 4,079 | 3,537 | 3,537 |
| Validation | 2015-12-18 16:00 to 2016-07-24 19:00 | 5,260 | 219 | 180 | 50 |
| Test | 2016-07-24 20:00 to 2017-02-28 23:00 | 5,260 | 219 | 194 | 100 |

In this run all candidates with complete labels also had a complete context after filling. Label requirements excluded 542 training, 39 validation and 25 test candidates. Evaluated test origins span 26 July 2016 at 20:00 through 27 February 2017 at 20:00. The daily spacing and the 24-hour horizon keep the scored target hours from overlapping. The training sample can have overlapping target windows.

## 4. Forecasting methodology

### 4.1 Benchmark methods

| Method | Forecast construction |
|---|---|
| Persistence | Repeat the last available PM2.5 concentration for all 24 steps. |
| Seasonal persistence | Repeat the prior 24 hourly measurements in their original order, so each lead uses its value one day earlier. |
| XGBoost | Fit one regressor per lead using 48 PM2.5 lags and five 48-hour features for each of the six variables. These are the last value, mean, population standard deviation, minimum and maximum. The 78 input columns include the latest PM2.5 both as a lag and a last-value feature. Each model uses 100 histogram-based trees, maximum depth 4, learning rate 0.07 and seed 42. |
| Chronos-Bolt Tiny | Pass the 48-hour PM2.5 history to the pretrained model. Use the 0.5 quantile at each step as the point forecast. |
| Nearest neighbors | Predict with the distance-weighted average of the five retrieved historical outcome trajectories. |
| Fixed fusion | Combine the Chronos and multivariate retrieval predictions using the same validation-selected weight at every origin. |
| Adaptive fusion | Reduce the retrieval contribution as the mean distance to the five neighbors increases. |

The XGBoost forecasts use direct multi-horizon prediction. For example, the model for hour 24 sees the same historical feature vector as the model for hour 1. It does not consume any intermediate forecast. All 24 models fit the same 3,537 training contexts with lead-specific target columns. The benchmark provides no method with future weather. [XGBoost paper](https://doi.org/10.1145/2939672.2939785)

### 4.2 Historical index, distance and aggregation

Each record contains a historical context, the subsequent observed 24-hour PM2.5 trajectory, and timestamps for both. The index contains 3,537 Aotizhongxin training windows. A retrieval guard checks that the latest indexed outcome ends before the earliest origin in the query batch. The trace also records start and end times for the selected outcomes.

Feature scaling uses each variable’s mean and population standard deviation estimated from nonmissing raw training observations. The same constants are applied to historical windows and to later queries. For example, the PM2.5 mean and standard deviation are 83.66 and 78.79 µg/m³, and the pressure values are 1,010.65 and 10.02 hPa. These scales put variables measured in different units on comparable numerical footing.

The PM2.5-only representation has 48 entries. The six-variable representation has 288 entries, one for each hour and field. Scikit-learn computes exact brute-force Euclidean neighbors. For each retrieved distance dᵢ, the unnormalised aggregation weight is 1/max(dᵢ, 10⁻⁸). The implementation divides these inverse distances by their sum and averages the historical outcomes separately at each forecast lead. The same aggregation rule applies to random retrieval, which draws five records uniformly without replacement for each origin and computes the selected records’ distances in the six-variable space.

### 4.3 Fusion and validation

Let C be the Chronos vector of 24 predictions and R the retrieval vector. Both fusion methods output (1 − w)C + wR.

- For fixed fusion, Chronos weights 0.25, 0.50 and 0.75 were compared using validation MAE. The selected Chronos weight was 0.50, giving retrieval weight w = 0.50.
- For adaptive fusion, let d̄ be the mean neighbor distance. Relevance is exp(−d̄/s), where s = 9.3237 is the median of the per-origin mean neighbor distances on validation. The code applies a positive numerical floor to s. The selected multiplier from 0.25, 0.50 and 0.75 was 0.75, so w = 0.75 exp(−d̄/s). Each origin gets one weight shared by all 24 forecasts.
- The main benchmark holds k = 5. The depth analysis compares k = 1, 3, 5 and 10 while retaining the fixed fusion weight chosen for k = 5. The best validation depth is reported separately.

If d̄ equals s, relevance is about 0.368 and retrieval receives about 27.6% weight. This gives distance a predictable effect on fusion, while the relationship between distance and actual forecast benefit remains an empirical question.

### 4.4 Metrics and audit trail

MAE is the mean absolute difference between predicted and observed PM2.5. RMSE is the square root of the mean squared difference and gives larger misses more influence. Both are in µg/m³ and aggregate the retained hours directly. Relative improvement equals 100 × (1 − method MAE / Chronos MAE) on the same observations. Extreme hours are those with observed PM2.5 at or above the observed training 90th percentile, 187 µg/m³. A single origin can contribute to both pollution regimes.

The evidence trace holds the chronological origin, query context, raw truth, complete forecast vectors, signed errors, fusion weights and the observations retrieved for each main and supplementary forecast. Ablation and depth alternatives refer to a shared historical record registry. Verification rechecks the timing of every traced neighbor and reconstructs the benchmark MAEs and RMSEs from the signed errors. [Evidence traces](../results/evidence_traces.json)

## 5. Results

### 5.1 Main forecast comparison

**Table 3. Forecast accuracy on 100 test origins and 2,400 target hours**

| Method | MAE (µg/m³) | RMSE (µg/m³) | Relative MAE improvement over Chronos |
|---|---:|---:|---:|
| Persistence | **40.72** | **62.68** | **10.85%** |
| XGBoost | 44.79 | 69.49 | 1.94% |
| Chronos + adaptive retrieval | 44.97 | 69.90 | 1.55% |
| Zero-shot Chronos | 45.68 | 70.76 | 0.00% |
| Chronos + fixed retrieval | 45.94 | 70.30 | −0.57% |
| Nearest neighbors | 51.99 | 78.24 | −13.80% |
| Seasonal persistence | 68.16 | 101.07 | −49.21% |

Adaptive fusion improved over Chronos by 0.71 µg/m³ and over fixed fusion by 0.97 µg/m³. Persistence improved on Chronos by 4.96 µg/m³. XGBoost also scored lower than adaptive fusion by 0.18 µg/m³. The fixed fusion method lowered RMSE by 0.46 µg/m³ relative to Chronos while slightly increasing MAE. The two error functions can therefore give different answers about the value of the same blend.

![Horizontal bar chart comparing test MAE for all seven methods](../figures/benchmark.png)

*Figure 1. Test MAE for the complete benchmark. Lower is better.*

**Table 4. MAE by forecast lead group**

| Method | Hours 1–6 | Hours 7–12 | Hours 13–18 | Hours 19–24 |
|---|---:|---:|---:|---:|
| Persistence | **27.32** | **40.46** | **42.37** | **52.74** |
| XGBoost | 27.44 | 45.49 | 49.87 | 56.37 |
| Chronos | 29.69 | 49.94 | 49.14 | 53.95 |
| Fixed fusion | 32.77 | 48.56 | 48.31 | 54.12 |
| Adaptive fusion | 30.32 | 48.83 | 47.67 | 53.07 |

Each cell averages 600 errors. Adaptive fusion trailed Chronos over hours 1–6 and scored better over the three later groups. Persistence led the methods shown in all four six-hour groups. [Benchmark scores](../results/benchmark.csv)

![Line chart of test MAE for each forecast hour](../figures/lead_time.png)

*Figure 2. Lead-specific MAE across 100 forecasts per hour.*

### 5.2 Retrieval relevance and depth

All ablation rows use k = 5, fixed retrieval weight 0.50 and the same Chronos vectors and test origins. The random strategies use the same inverse-distance weighting rule after drawing historical records. The ablation compares neighbour selection under these conditions.

**Table 5. Retrieval ablation**

| Historical record selection | MAE (µg/m³) | RMSE (µg/m³) |
|---|---:|---:|
| PM2.5-only similarity | **45.15** | **68.29** |
| Six-variable similarity | 45.94 | 70.30 |
| Random, seed 42 | 53.96 | 76.64 |
| Random, seed 43 | 53.27 | 75.43 |
| Random, seed 44 | 52.23 | 73.74 |

The random MAE averaged 53.15 µg/m³ across seeds. Both similarity searches scored better than all three random draws. Adding PM10 and the four weather fields to PM2.5 raised MAE by 0.79 µg/m³ under this distance function. Since the variables were added together, their individual contributions are unresolved. [Ablation scores](../results/ablation.csv)

![Bar chart comparing PM2.5-only, multivariate and random retrieval](../figures/ablation.png)

*Figure 3. Fixed-fusion test MAE for each historical selection strategy.*

**Table 6. Retrieval depth sensitivity for multivariate fixed fusion**

| k | Validation MAE (µg/m³) | Test MAE (µg/m³) | Test RMSE (µg/m³) |
|---:|---:|---:|---:|
| 1 | **44.13** | 50.98 | 77.17 |
| 3 | 45.80 | 46.58 | 70.39 |
| 5 | 45.56 | **45.94** | 70.30 |
| 10 | 45.58 | 46.12 | **69.73** |

Validation selected k = 1 for the supplementary sweep. It had the highest MAE on the test period among the four choices. The table shows sensitivity to the evaluation period, with k = 5 retained for the main protocol and no changes based on held-out scores. [Depth scores](../results/depth.csv)

![Line chart of validation and test MAE over four neighbor counts](../figures/depth.png)

*Figure 4. MAE changes with retrieval depth. Validation and test rankings diverge.*

### 5.3 Normal and extreme pollution

**Table 7. Error by observed pollution regime**

| Method | Normal MAE | Normal RMSE | Extreme MAE | Extreme RMSE |
|---|---:|---:|---:|---:|
| Persistence | 37.44 | 59.04 | **62.62** | **82.97** |
| Seasonal persistence | 59.78 | 91.50 | 124.03 | 150.02 |
| XGBoost | **34.83** | **50.99** | 111.21 | 140.35 |
| Chronos | 38.63 | 60.23 | 92.69 | 119.18 |
| Nearest neighbors | 42.08 | 61.19 | 118.01 | 148.26 |
| Fixed fusion | 37.35 | 56.09 | 103.25 | 130.09 |
| Adaptive fusion | 37.16 | 57.71 | 97.06 | 123.53 |

There were 2,087 normal hours from 96 origins and 313 extreme hours from 26 origins. MAE and RMSE are in µg/m³. Adaptive fusion improved on Chronos by 1.47 µg/m³ on normal hours and worsened by 4.38 µg/m³ on extreme hours. Adaptive weighting reduced the extreme-hour penalty relative to fixed fusion. Persistence had the lowest extreme MAE, beating Chronos by 30.06 µg/m³. [Pollution-regime scores](../results/robustness.csv)

![Grouped bar chart of normal and extreme MAE for seven forecasting methods](../figures/robustness.png)

*Figure 5. Normal and extreme error use the same 187 µg/m³ threshold for every method.*

### 5.4 Evidence and failure analysis

Adaptive fusion improved the per-origin MAE on 56 of 100 origins and worsened it on 44. The median paired change was −0.74 µg/m³. The interquartile range was −5.20 to +2.17 µg/m³. The following two cases are the largest improvement and degradation on test, selected retrospectively to illustrate how the fusion works.

**Table 8. Two traced origins**

| Quantity | 2016-09-16 20:00 | 2017-02-03 20:00 |
|---|---:|---:|
| Observed 24-hour mean (µg/m³) | 44.88 | 304.42 |
| Chronos 24-hour mean (µg/m³) | 143.30 | 180.08 |
| Retrieval 24-hour mean (µg/m³) | 69.64 | 100.62 |
| Adaptive 24-hour mean (µg/m³) | 121.31 | 156.86 |
| Chronos MAE (µg/m³) | 98.42 | 124.34 |
| Adaptive MAE (µg/m³) | 76.44 | 147.56 |
| Adaptive MAE minus Chronos MAE (µg/m³) | −21.99 | +23.22 |
| Relevance score | 0.398 | 0.390 |
| Adaptive retrieval weight | 29.85% | 29.22% |
| Range of neighbor distances | 8.01–9.01 | 7.93–9.31 |

On 16 September, Chronos overpredicted the full-day mean by 98.42 µg/m³. The historical trajectories pulled that forecast toward the observed concentrations. At hour 11 the observed peak was 88 µg/m³, compared with 140.89 for Chronos, 68.36 for historical retrieval and 119.24 for adaptive fusion. The query’s 48-hour mean PM2.5 was 106.31 µg/m³, while the weighted historical context mean was 87.26. Mean temperature was 25.35 °C for the query and 23.67 °C for the weighted historical contexts.

On 3 February, both Chronos and retrieval underpredicted a sustained high-pollution day. Retrieved outcomes were lower than Chronos on average and pulled the combined forecast farther from the observed trace. At hour 11, the observed peak was 359 µg/m³, compared with 150.54 for Chronos, 119.62 for retrieval and 141.50 for adaptive fusion. The query’s 48-hour average PM2.5 was 108.46 µg/m³, compared with 85.91 in weighted historical contexts. Mean pressure was 1,024.03 hPa for the query and 1,025.49 hPa for the weighted historical contexts.

![Improvement and degradation cases with observed, Chronos, retrieval and adaptive trajectories](../figures/paired_cases.png)

*Figure 6. Selected cases with separate vertical scales. Their adaptive weights are close even though their errors move in opposite directions.*

![Forecast for the February degradation case](../figures/forecast.png)

*Figure 7. Detail of the degradation case. All three curves are on the same concentration scale.*

![Five historical outcome traces and their weighted average for the February case](../figures/evidence.png)

*Figure 8. Retrieved 24-hour trajectories for 3 February. The legend shows each historical outcome start date and its weight within retrieval. These are separate from the adaptive fusion weight.*

### 5.5 Computational performance

These are means from the saved CPU profile on macOS 15.7.1, arm64. Profiling used one origin per call for the first 20 test origins and warmed Chronos with an uncached forecast. The implementation uses single-thread settings for PyTorch and native thread pools. Chronos ran on CPU in float32. The main validation/test prediction batches were configured for up to 16 windows per call. The latency profile bypassed the prediction cache and excluded downloads, initial weight loading, XGBoost fitting, index creation and artifact writing. The timed retrieval operation includes feature encoding, neighbor search and aggregation. Fixed fusion totals add the Chronos, retrieval and blend measurements. Adaptive fusion totals use a wall-clock interval around the combined sequence.

**Table 9. Mean warm CPU latency, per origin**

| Stage or method | Mean ms |
|---|---:|
| Persistence | 0.006 |
| Seasonal persistence | 0.009 |
| XGBoost | 2.444 |
| Chronos | 5.196 |
| Nearest-neighbor retrieval | 0.724 |
| Fixed fusion arithmetic | 0.005 |
| Adaptive fusion arithmetic, including relevance | 0.024 |
| Chronos + fixed retrieval | 5.925 |
| Chronos + adaptive retrieval | 5.950 |

Adaptive fusion added about 0.754 ms per origin, or 14.5% relative to Chronos in this profile. The historical arrays occupy 18,392,400 bytes (17.54 MiB), including historical contexts, outcomes, origins, both feature matrices and outcome-end timestamps. The estimate excludes Python and index-object overhead. It is not a measurement of peak process memory. [Recorded latency measurements](../results/efficiency.csv)

![Scatter chart of test MAE against warm CPU forecasting latency](../figures/latency.png)

*Figure 9. Accuracy and latency on the measured hardware. Points combine full test MAE with the separate 20-origin latency profile.*

## 6. Discussion

**The overall gain was small and concentrated in a subset of the task.** Adaptive fusion improved on zero-shot Chronos for all-hour MAE and did better in the later lead groups. Persistence won the full benchmark and was especially effective on extreme hours. One explanation consistent with the results is that recent observed PM2.5 often carried useful information about the subsequent pollution level, including episodes where Chronos and retrieved trajectories pointed toward lower concentrations. Persistence’s performance was measured at one station on the retained test origins.

**The random control supports retrieval relevance in this protocol.** Neighbors selected by either feature space yielded better blends than randomly selected outcomes. The multivariate ablation jointly changes the feature set and the distance used for aggregation. Adding more fields can alter which differences dominate Euclidean distance, especially when variables are correlated or when histories are offset in time. The experiment does not isolate a separate meteorological effect or test alternative distances. Future ablations can add PM10 and weather separately and validate feature weights on earlier splits.

**The adaptive method has a lower typical retrieval weight.** Its test weights ranged from 7.31% to 40.26%, with a median of 28.46%. Every weight was below the benchmark’s fixed 50%. The comparison therefore combines two effects, varying the weight by origin and using less retrieval on average. A post hoc diagnostic using the same stored forecasts fixes retrieval at 27.59%, the gate value when mean distance equals the validation scale. It yields 44.92 µg/m³ overall MAE, close to the adaptive 44.97. Extreme MAE was 97.60 for that constant versus 97.06 for the adaptive rule. This descriptive comparison motivates a matched-weight control in a future prespecified evaluation. It is outside the seven-method benchmark.

**Two similarly weighted retrievals had opposite effects.** The case traces expose what the historical component did and why the blended prediction moved, in an arithmetic sense. They provide no evidence that the measured weather caused the pollution changes. The gate uses similarity between past contexts. The February case illustrates that a similar context can precede a substantially different outcome.

**Validation rankings were unstable across periods.** The winner of the four-depth validation sweep came last by test MAE. Data after the validation period covered a different span of months and had different realised episodes. With 50 validation and 100 test origins, rankings can be sensitive to these windows. The reported differences are descriptive and carry no inferential claim. No significance tests or uncertainty intervals were estimated. Future evaluation could use rolling time splits and uncertainty intervals that treat origins or time blocks as the unit of resampling.

**Coverage and generalisability are limited.** Complete-case target screening may change the mix of episodes if missingness relates to pollution or station operations. Forward-filling can carry a stale observation through extended outages. Several training retrieval records can represent overlapping sections of the same event. The system uses one station, one forecast hour-of-day grid on test, one model checkpoint and a historical index frozen at the training cutoff. The extreme-hour threshold is station- and training-specific. The pretrained model’s exposure to this dataset is unverified. Intervals, seasonal and station transfer, and prospective evaluation are outside the measured benchmark.

## 7. Conclusion

In this held-out experiment, distance-based adaptive fusion modestly improved a zero-shot Chronos forecast, and similarity-based retrieval offered a clear descriptive advantage over the three random controls under fixed fusion. PM2.5-only similarity outperformed six-variable similarity in the tested ablation. Persistence provided the strongest overall and extreme-hour benchmark, and adaptive fusion increased extreme-hour errors relative to Chronos. The matched-weight diagnostic leaves the unique value of per-origin gating unresolved. The most tangible contribution is the ability to trace a blend to explicit historical inputs and outcomes, verify their timing, and inspect where their contribution helped or hurt.

## 8. Reproducibility

The main search and evaluation procedures are in the [experiment driver](../run_experiment.py), [window construction](../src/windowing.py), [retrieval](../src/retrieval.py), [fusion](../src/fusion.py) and [evidence serialization](../src/evidence.py). The evidence refactor gives the benchmark and supplementary analyses one shared serializer for historical observations. The command-line driver can bypass the Chronos forecast cache and write to a new directory. Neither option changes the training split, model parameters, retrieval rule, seed or evaluation windows.

All three automated tests passed after the refactor. A full rerun in a fresh Python environment used the same package versions and local model weights with the forecast cache disabled. It reproduced the four accuracy CSVs byte for byte and matched the parsed predictions, retrieved historical records, weights and errors for all 100 test origins. An independent calculation also recovered every benchmark MAE and RMSE directly from the trace. In the cache-disabled rerun, the two batched Chronos scoring calls took 0.083 s combined after the compatibility check. The separate warmed profile measured 5.135 ms per origin for Chronos and 5.969 ms for adaptive fusion, compared with 5.196 and 5.950 ms in the original profile used in Table 9.

Run the following from the project directory with the dependencies installed. On macOS, the XGBoost package needs an OpenMP library. This machine used the existing Conda OpenMP library via `DYLD_LIBRARY_PATH="$PWD/.venv/openmp"`.

```sh
python -m pytest -q
python run_experiment.py --no-cache --skip-report --output data/reproduction/rerun
python verify_reproduction.py results data/reproduction/rerun/results
```

The verifier compares the benchmark, ablation, robustness and depth CSVs exactly and checks the parsed forecasts, trace records, input hashes and experiment configuration. Benchmark descriptions and measured latency are tracked independently because elapsed times vary between runs. This environment used Python 3.13, Chronos 2.3.2, PyTorch 2.15.0, NumPy 2.5.5, pandas 3.1.2, XGBoost 3.4.1 and scikit-learn 1.9.1. The input archive and model weight hashes are recorded in the run metadata. [Run configuration](../config.yaml) · [Run metadata and checksums](../results/run.json) · [Pinned dependencies](../requirements.txt)

## 9. Chronos-Bolt output-head adaptation

This extension uses the same Chronos-Bolt Tiny checkpoint and Aotizhongxin station as the original benchmark. It uses a different chronological split and answers two additional questions. Does output-head adaptation improve the frozen forecast, and does historical retrieval still help once the head has been adapted?

### 9.1 Data and holdout

The 48-hour inputs use past-only forward-filling, and each 24-hour target consists of observed PM2.5. Training ran through 31 August 2016 and yielded 4,372 windows. September supplied 25 complete daily origins for checkpoint selection and retrieval calibration. The test grid runs from 1 October through 30 December 2016 at midnight Beijing time. Seven days had incomplete outcomes, leaving 84 origins and 2,016 target hours. Targets stayed within their split, and retrieval scaling and the historical index used training observations only.

### 9.2 Training and retrieval

AdamW trained only the forecast output head with Chronos-Bolt’s native quantile loss. The backbone stayed frozen. The selected head changed 1,001,600 of 8,652,672 scalar parameters (11.575615%). Training and epoch validation took 2.95 seconds on CPU. The first epoch had the lowest September median-forecast MAE, so its weights were retained even as training loss declined.

| Epoch | Updates | Training quantile loss | September MAE (µg/m³) |
| --- | --- | --- | --- |
| 1 | 137 | 25.9664 | 25.0468 |
| 2 | 137 | 25.0476 | 25.4219 |
| 3 | 137 | 24.7022 | 25.2799 |

Both Chronos variants used the same five-neighbor historical forecast and the same adaptive retrieval weights. Calibration on frozen September forecasts selected a maximum retrieval weight of 0.25 and a distance scale of 7.8633. The retrieval rule was fixed before test scoring.

### 9.3 Test results

| Method | Origins | MAE (µg/m³) | RMSE (µg/m³) |
| --- | --- | --- | --- |
| Persistence | 84 | 60.57 | 95.20 |
| Seasonal persistence | 84 | 77.43 | 107.49 |
| XGBoost | 84 | 48.75 | 70.58 |
| Historical neighbors | 84 | 58.98 | 83.44 |
| Frozen Chronos | 84 | 57.74 | 89.23 |
| Frozen Chronos + retrieval | 84 | 56.43 | 87.36 |
| Head-tuned Chronos | 84 | 55.03 | 85.31 |
| Head-tuned Chronos + retrieval | 84 | 53.96 | 83.70 |

With retrieval off, tuning the head reduced test MAE by 2.71 µg/m³ (4.70%). With the tuned head held fixed, turning retrieval on reduced MAE by a further 1.06 µg/m³ (1.93%). Retrieval also improved the frozen checkpoint, from 57.74 to 56.43 µg/m³. XGBoost had the lowest MAE and RMSE overall. The two Chronos comparisons answer different questions. The first isolates the effect of adaptation, and the second measures the added value of retrieval after adaptation.

### 9.4 Verification and interpretation

The frozen September forecasts matched the existing EcoRetrieve inference path exactly. The head changed, and the backbone parameter hash was identical before and after training. A separate process reloaded the saved head and repeated evaluation with forecast caching disabled. The predictions and benchmark CSVs matched byte for byte. All three existing tests passed.

This one-station experiment is a retrospective pre-2017 holdout. The dates alone cannot rule out foundation-model pretraining overlap. Compare scores within this extension, since the original benchmark used a different test period and origin grid. The differences are descriptive and have no estimated sampling intervals.

[Score table](../results/fine_tuning/full/benchmark.csv) · [Epoch log](../results/fine_tuning/full/epochs.csv) · [Per-origin forecasts](../results/fine_tuning/full/predictions.csv) · [Run metadata](../results/fine_tuning/full/run.json) · [Reload verification](../results/fine_tuning/reload/run.json) · [Reproduction commands](../README.md#chronos-bolt-output-head-adaptation)

## References

- Chen, S. (2017). *Beijing Multi-Site Air Quality*. UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C5RK5G)
- Zhang, S., Guo, B., Dong, A., He, J., Xu, Z., and Chen, S. X. (2017). *Cautionary tales on air-quality improvement in Beijing*. Proceedings of the Royal Society A, 473(2205), 20170457. [Article DOI](https://doi.org/10.1098/rspa.2017.0457)
- Ansari, A. F. et al. (2024). *Chronos: Learning the Language of Time Series*. [Paper](https://arxiv.org/abs/2403.07815)
- Amazon Science. *Chronos-Bolt Tiny*. [Model card](https://huggingface.co/amazon/chronos-bolt-tiny)
- Chen, T., and Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of KDD 2016. [Article DOI](https://doi.org/10.1145/2939672.2939785)
