# Technical Implementation Plan

## Adaptive Execution Plan Selection for Filtered Vector Search in PostgreSQL

**Purpose:** Implement, benchmark, evaluate and demonstrate a
workload-aware selector for filtered vector search.\
**Primary audience:** Postgraduate academic research committee\
**Technical deliverables:** Reproducible PostgreSQL benchmark, trained
selector, evaluation artifacts, Streamlit demonstration and technical
documentation.

------------------------------------------------------------------------

# 1. Objective and scope

Build a selector that chooses between three PostgreSQL filtered
vector-search strategies:

-   **P1 --- Exact search:** relational filtering followed by exact
    distance computation.
-   **P2 --- HNSW:** HNSW approximate nearest-neighbor search with
    iterative scanning.
-   **P3 --- IVFFlat:** IVFFlat approximate nearest-neighbor search with
    iterative scanning.

The selector should choose the lowest-latency strategy that satisfies
**recall@10 \>= 0.95**.

The implementation must test whether filter selectivity and local
filter/vector correlation provide useful information for choosing an
execution strategy. The selector's value must be measured using
end-to-end latency, including feature acquisition and model inference,
rather than classifier accuracy alone.

## 1.1 Research questions supported by the implementation

-   **RQ1:** How do filter selectivity and local filter/vector
    correlation affect the performance and recall of exact, HNSW and
    IVFFlat filtered vector search?
-   **RQ2:** Can a learned selector reduce query latency while
    maintaining recall@10 \>= 0.95, compared with PostgreSQL defaults
    and heuristic baselines?
-   **RQ3:** How well does the selector generalize to unseen query
    vectors and selectivity levels?

## 1.2 Scope boundaries

Required: - PostgreSQL and pgvector. - SIFT1M with Euclidean distance. -
Exact, HNSW and IVFFlat strategies. - Random and correlated filter
workloads. - Selectivity and local-correlation features. - Decision Tree
selector. - Held-out evaluation, baseline comparison and end-to-end
overhead measurement. - Streamlit demonstration and reproducible
artifacts.

Optional: - GloVe-100 as a separate generalization experiment. - XGBoost
as a secondary classifier. - Additional k values or per-query ANN
parameter tuning.

Do not expand the project into multiple database systems, neural
selectors, reinforcement learning or distributed infrastructure unless
the core evaluation is already complete and there is a compelling
research reason.

------------------------------------------------------------------------

# 2. Technology stack

  -----------------------------------------------------------------------
  Layer                   Technology              Responsibility
  ----------------------- ----------------------- -----------------------
  Container               Docker Desktop / WSL2   Local database
                                                  environment

  Database                PostgreSQL 17           Relational filtering
                                                  and vector search

  Vector extension        pgvector 0.8.x or       HNSW, IVFFlat and
                          verified compatible     iterative scans
                          release                 

  Language                Python 3.11+            Benchmarking, feature
                                                  extraction and
                                                  application

  Database driver         psycopg 3,              Database access and
                          pgvector-python         vector loading

  Data                    h5py, NumPy, pandas     Dataset processing and
                                                  result analysis

  ML                      scikit-learn            Decision Tree and
                                                  evaluation

  Optional ML             XGBoost                 Secondary model
                                                  comparison

  Demo                    Streamlit               Interactive
                                                  demonstration

  Visualization           Matplotlib, Plotly      Figures and dashboard
                                                  charts

  Tests                   pytest                  Correctness and
                                                  regression checks
  -----------------------------------------------------------------------

Pin exact package versions in the environment file. Record PostgreSQL
and pgvector versions. Verify that every configuration parameter used by
the benchmark is supported by the installed pgvector release.

## 2.1 Dataset

**Primary dataset: SIFT1M** - One million training vectors. - 128
dimensions. - Euclidean distance. - Initial target of 300 test query
vectors, subject to measured resource and benchmark feasibility. - A
smaller deterministic subset for smoke tests and development.

**Optional dataset: GloVe-100** - Use as a separate generalization
experiment, not as a dependency for the core implementation. - Use
cosine distance (`<=>`) and `vector_cosine_ops`. - Do not reuse SIFT's
Euclidean operator, index operator class or ground truth.

## 2.2 Hardware and resource metadata

Record: - CPU model and core count. - RAM. - Storage type and available
space. - Operating system and WSL2 version, if applicable. - Docker
resource allocation. - PostgreSQL shared buffers and maintenance
memory. - PostgreSQL and pgvector versions. - Index build time and index
size.

Treat hardware requirements as assumptions until verified by actual
index builds and benchmark runs. If resources are insufficient, reduce
the workload while preserving coverage of both filter families and all
selectivity levels where feasible. Record any reduction.

------------------------------------------------------------------------

# 3. Repository structure

``` text
filtered-vector-selector/
├── config/
│   ├── database.yaml
│   ├── benchmark.yaml
│   └── demo.yaml
├── data/
│   ├── raw/
│   └── processed/
├── artifacts/
│   ├── models/
│   ├── figures/
│   └── reports/
├── results/
│   ├── raw/
│   ├── processed/
│   └── metadata/
├── src/
│   ├── database/
│   │   ├── connection.py
│   │   ├── schema.py
│   │   └── index_builder.py
│   ├── benchmark/
│   │   ├── ground_truth.py
│   │   ├── query_runner.py
│   │   ├── configurations.py
│   │   └── metrics.py
│   ├── features/
│   │   ├── selectivity.py
│   │   └── correlation.py
│   ├── selector/
│   │   ├── train.py
│   │   ├── predict.py
│   │   └── explain.py
│   ├── evaluation/
│   │   ├── baselines.py
│   │   ├── cross_validation.py
│   │   └── report.py
│   └── demo/
│       ├── app.py
│       ├── service.py
│       └── demo_queries.py
├── scripts/
│   ├── setup_database.py
│   ├── load_data.py
│   ├── build_indexes.py
│   ├── run_benchmark.py
│   ├── train_selector.py
│   ├── evaluate_selector.py
│   └── generate_figures.py
├── tests/
├── presentation/
├── requirements.txt
├── README.md
└── .gitignore
```

Keep raw data, generated results, model artifacts and application code
separate. Do not commit large datasets or database volumes to source
control.

------------------------------------------------------------------------

# 4. Workload and feature engineering

## 4.1 Filter families

Implement two filter families.

### Random / uncorrelated filter

-   Generate a uniform random float attribute `r` in \[0, 1).
-   Use `r < s` to obtain target selectivity `s`.
-   The filter should be approximately independent of vector-space
    location.

### Correlated filter

-   Fit MiniBatchKMeans with 1,000 clusters on the SIFT vectors.
-   Assign each vector to a cluster.
-   For each query, identify its nearest centroids.
-   Use a deterministic procedure to select clusters for the filter.
-   Record the actual matching-row count and actual selectivity.

Target selectivity levels:

`0.1%, 0.5%, 1%, 2%, 5%, 10%, 25%, 50%`

Do not assume correlated filters produce exact target selectivity.
Record actual selectivity for every instance. If matching selectivity
between filter families is important, implement a deterministic
cluster-selection procedure that approaches the target and document
deviations.

## 4.2 Local correlation feature

Avoid a tautological probe that applies the same filter to the same
subset used to construct the correlated filter.

Define a local neighborhood independently of the filter predicate. One
approach: 1. Find the query's nearest vector-space clusters using saved
centroids. 2. Measure the fraction of rows satisfying the filter within
those clusters. 3. Compare this local rate with the global filter
selectivity.

Candidate feature:

`correlation_ratio = local_filter_rate / global_filter_rate`

Interpretation: - Around 1: local filter rate is similar to the global
rate. - Above 1: filter is enriched near the query. - Below 1: filter is
depleted near the query.

Handle zero denominators and empty neighborhoods. Store local and global
rates separately as well, since a ratio alone may hide important
differences.

Freeze the feature definition before the main benchmark. Record its
computation procedure and runtime.

## 4.3 Query split and leakage prevention

Use a deterministic query set. Every workload instance derived from one
query vector---including all selectivity levels and both filter
families---must remain in the same data partition.

Target split: - 80% of query IDs for training. - 20% of query IDs for
final testing.

Use GroupKFold grouped by query ID for model selection and
cross-validation on the training partition. Do not tune features,
thresholds or model hyperparameters using the final test set.

For the generalization question, optionally hold out selectivity levels
as a separate experiment. Report this independently from the query-ID
split.

------------------------------------------------------------------------

# 5. Database implementation and query correctness

## 5.1 Tables and indexes

Create equivalent data tables for HNSW and IVFFlat if this makes it
easier to force and verify the intended access paths. Ensure identical
rows and filter attributes.

Create: - Primary key on ID. - HNSW index with L2 operator class for
SIFT. - IVFFlat index with L2 operator class for SIFT. - B-tree indexes
on filter attributes where relevant.

Record index build time, index size and database configuration. Run
`ANALYZE` after data loading and index creation.

## 5.2 Execution strategies

**P1 --- Exact** - Apply the relational filter and exact distance
ordering. - Verify that no ANN index is used. - A B-tree or bitmap
filter may be used where appropriate, followed by exact distance
computation.

**P2 --- HNSW** - Force and verify the HNSW access path. - Configure
iterative scan and selected search parameters. - Record the actual
execution plan.

**P3 --- IVFFlat** - Force and verify the IVFFlat access path. -
Configure iterative scan and selected probe parameters. - Record the
actual execution plan.

Do not assume that disabling a planner option or adding an expression
automatically forces the intended path. Inspect
`EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` and programmatically validate
the plan node/index name for every benchmark configuration. Treat any
run that used the wrong access path as invalid.

Use transaction-local settings (`SET LOCAL`) to avoid configuration
leakage between runs.

## 5.3 Ground truth validation

P1 exact results are the primary ground truth for each query/filter
instance.

Validate a deterministic subset independently using a separate
brute-force calculation or independently verified exact query
implementation.

Check: - Identical query vector. - Identical filter predicate and
matching rows. - Identical distance metric. - Correct top-k ordering. -
No accidental row loss or duplicate IDs. - Consistent handling of ties.

For SIFT, use Euclidean distance throughout. For GloVe, use cosine
distance throughout.

Recall@10:

`recall@10 = |approximate_top_10 intersect exact_top_10| / 10`

If fewer than ten eligible rows exist, define the evaluation behavior
explicitly. Either exclude such instances from standard recall@10
analysis or use a documented adjusted denominator. Do not silently treat
them as ordinary top-10 cases.

------------------------------------------------------------------------

# 6. ANN parameter tuning

Do not compare HNSW and IVFFlat using only arbitrary fixed
configurations.

Use a representative tuning subset before the main benchmark.

  Strategy   Parameter                Candidate values
  ---------- ------------------------ ------------------
  HNSW       `hnsw.ef_search`         40, 100, 200
  HNSW       `hnsw.max_scan_tuples`   20,000; 40,000
  IVFFlat    `ivfflat.probes`         10, 50, 100, 250
  IVFFlat    `ivfflat.max_probes`     100, 500, 1,000

These are candidate starting values, not guaranteed optimal settings.
Verify support and practical limits for the installed pgvector release.

Select configurations using training/tuning queries only, considering
both recall and latency. Freeze the selected configuration before the
main test evaluation. Report the tuning procedure and chosen values.

If a single configuration cannot meet the recall target across all
workloads, report the failure honestly. Do not conceal failing cases.
Per-query ANN parameter tuning is an optional extension, not part of the
minimum implementation.

------------------------------------------------------------------------

# 7. Benchmark implementation

## 7.1 Workload size

Initial target: - 300 query vectors. - 8 selectivity levels. - 2 filter
families. - 4,800 query/filter instances.

Run a small smoke test, then a feasibility benchmark using a larger
subset. Estimate full runtime and resource requirements from measured
performance before starting the full workload.

If necessary, reduce query count while preserving both filter families
and selectivity coverage. Prefer fewer well-measured instances over a
large, noisy experiment.

## 7.2 Repetitions and execution order

For each query/filter/strategy: - Run a warm-up. - Run at least five
timed repetitions if feasible. - Randomize or rotate strategy execution
order to reduce systematic order bias. - Use the same cache policy and
database state for comparable runs. - Record every individual timing.

Report median/p50 and p95 latency, plus a dispersion measure such as
interquartile range. State whether measurements are warm-cache or
cold-cache. Use warm-cache as the primary experiment unless the research
question requires otherwise.

Do not claim small latency differences are meaningful without examining
run-to-run variation.

## 7.3 Required measurements

For every instance and plan, record: - Query ID. - Filter family. -
Target and actual selectivity. - Estimated selectivity. - Local and
global filter rates. - Correlation feature(s). - Strategy and
configuration. - Latency for every repetition. - Recall@10. - Number of
returned rows. - Actual PostgreSQL plan/access path. - Relevant
execution statistics, including buffers where practical. - Dataset,
database and experiment configuration identifiers.

Persist raw results incrementally. CSV is acceptable initially; SQLite
or Parquet may be preferable as result volume grows. A crash must not
destroy completed measurements.

## 7.4 Feasibility and resource checks

The pilot must establish: - Runtime per strategy and selectivity. -
Index build time. - Memory and disk use. - Whether all expected plans
are being used. - Whether latency measurements are stable enough.

Do not assume a pre-estimated benchmark runtime. Use pilot measurements
to decide whether to run the full workload or a reduced, documented
workload.

------------------------------------------------------------------------

# 8. Selector training and evaluation

## 8.1 Label construction

For each query/filter instance: 1. Discard strategies whose recall@10 is
below 0.95. 2. Find the lowest-latency eligible strategy. 3. Apply a
predeclared tie rule for strategies within a small tolerance; initial
candidate is 5% of the fastest eligible latency. 4. Record the chosen
label and all eligible alternatives.

The tolerance is an experimental convention, not a universal performance
threshold. Run a sensitivity analysis with and without the tolerance if
practical.

If no approximate strategy meets the recall target, exact search is the
valid fallback.

## 8.2 Features

Minimum candidate features: - Estimated selectivity. - Local filter
rate. - Global filter rate. - Local-to-global correlation ratio. -
Filter family, encoded appropriately.

Keep the feature set small and interpretable. Avoid information
available only after executing a candidate query unless that acquisition
cost is explicitly included in overhead.

Obtain estimated selectivity using a consistent, documented method.
Record estimation error against actual selectivity.

## 8.3 Models

Primary: - `DecisionTreeClassifier`. - Maximum depth 4 as an initial
constraint. - Fixed random state. - Hyperparameter tuning using training
folds only.

Secondary: - XGBoost, only if the core evaluation is complete and the
additional model comparison is useful.

The objective is not to maximize classifier accuracy in isolation.
Evaluate the latency/recall trade-off.

## 8.4 Required baselines

Evaluate all methods on identical held-out query instances:

1.  PostgreSQL default behavior.
2.  PostgreSQL default with iterative scanning.
3.  Always exact.
4.  Always HNSW.
5.  Always IVFFlat.
6.  Selectivity-only threshold rule, tuned on training data.
7.  Selectivity-plus-correlation heuristic, tuned on training data.
8.  Learned Decision Tree.
9.  XGBoost, optional.
10. Oracle: fastest eligible measured strategy for each instance.

The oracle is an idealized upper-bound reference, not a deployable
baseline.

## 8.5 Evaluation metrics

Primary: - Recall-target success rate: fraction of instances with
recall@10 \>= 0.95. - End-to-end latency, including feature acquisition,
model prediction and selected query execution. - Mean/median and p95
latency. - Regret relative to the oracle.

Also report: - Classifier accuracy and confusion matrix as diagnostic
metrics. - Per-strategy selection frequency. - Recall distribution. -
Latency by selectivity and filter family. - Feature extraction time. -
Model inference time. - Index size and resource costs where feasible.

Define regret consistently. For example:

`regret = selector_end_to_end_latency - oracle_query_latency`

The oracle does not pay feature-extraction overhead, so label it as an
idealized reference. Report query-execution latency separately from
end-to-end latency to make the comparison interpretable.

------------------------------------------------------------------------

# 9. End-to-end selector and dashboard

The demonstration must use the actual trained selector and PostgreSQL
execution paths.

## 9.1 Runtime flow

1.  User submits a query vector and filter.
2.  System validates the request.
3.  System obtains estimated selectivity and local correlation features.
4.  Selector predicts a strategy.
5.  System executes the selected PostgreSQL query.
6.  System records actual latency, returned IDs and recall when ground
    truth is available.
7.  Dashboard explains the choice and displays the result.

The live path must not use test-set labels, precomputed winners or
hidden knowledge of benchmark outcomes.

## 9.2 Dashboard pages

### Page A --- Query simulator

-   Select a fixed demonstration query vector from the held-out demo
    set.
-   Choose filter family.
-   Adjust selectivity.
-   Submit the query.
-   Display actual filter row count and actual selectivity where
    available.

### Page B --- Selector explanation

-   Show extracted features.
-   Show predicted strategy.
-   Show the Decision Tree decision path or relevant split conditions.
-   Show model confidence only if meaningful and correctly interpreted.
    Do not present classifier probabilities as calibrated certainty
    without calibration.

### Page C --- Live execution

-   Show selected strategy.
-   Show returned top-10 IDs and distances.
-   Show actual latency.
-   Show PostgreSQL access path from EXPLAIN.
-   Show recall only when exact ground truth for that exact query/filter
    instance is available or computed. Otherwise label recall as
    unavailable.

### Page D --- Strategy comparison

Provide two modes:

**Live comparison** - Execute P1, P2 and P3 on the same query/filter
using the frozen configurations. - Label timings as live measurements.

**Benchmark comparison** - Display saved benchmark distributions for
comparable workload conditions. - Label timings as historical
measurements and show sample count.

Never mix historical measurements and live timings without clear labels.

### Page E --- Research results

-   Latency vs selectivity, separated by filter family.
-   Recall vs selectivity.
-   Baseline vs selector comparison.
-   Decision Tree visualization.
-   Grouped cross-validation results.
-   End-to-end overhead breakdown.

## 9.3 Demo reliability

Prepare: - A fixed, prevalidated demo query. - A database health
check. - A model-loading check. - A demo script with expected behavior,
not hardcoded expected timing. - A fallback mode that displays clearly
labelled saved benchmark data if live database execution fails.

The fallback is for presentation resilience and must never be
represented as a live execution.

## 9.4 Demo acceptance criteria

-   The app launches from README instructions.
-   The user can submit a query and see a real selector prediction.
-   The selected strategy is actually executed.
-   The access path is verified.
-   Feature values and decision explanation are visible.
-   Live timing is measured separately from feature extraction and
    prediction.
-   Recall is shown only when valid ground truth is available.
-   The dashboard distinguishes live and historical data.

------------------------------------------------------------------------

# 10. Reproducibility and technical documentation

Record and preserve: - Fixed random seeds. - Dataset identification and
checksums. - Database and extension versions. - Hardware and PostgreSQL
configuration. - Index and ANN parameter configurations. - Workload
generation parameters. - Raw benchmark data and processed results. -
Model artifact and training/evaluation scripts. - Environment file and
installation commands. - Commands to reproduce the benchmark and launch
the demo.

Generate figures and tables directly from saved raw benchmark outputs.
Do not manually edit values in result charts.

The technical README must explain: - Environment setup. - Dataset
preparation. - Database initialization. - Index construction. -
Benchmark execution. - Model training. - Held-out evaluation. -
Dashboard launch. - Reproduction of figures.

------------------------------------------------------------------------

# 11. Technical output contract for the paper

The implementation must produce a stable set of artifacts that the
paper-writing plan can consume without guessing or reconstructing
results.

Required outputs:

  -----------------------------------------------------------------------
  Artifact                            Required content
  ----------------------------------- -----------------------------------
  `environment.json`                  Hardware, OS, Docker, PostgreSQL,
                                      pgvector and package versions

  `dataset_metadata.json`             Dataset source, dimensions, counts,
                                      checksums and metric

  `workload_config.json`              Filter definitions, target
                                      selectivities, query IDs, random
                                      seeds

  `index_config.json`                 Index definitions, build settings,
                                      ANN parameters and index sizes

  `raw_benchmark.csv` or Parquet      Per-instance, per-strategy,
                                      per-repetition observations

  `ground_truth_validation.json`      Independent exact-result validation
                                      and checks

  `feature_dataset.csv` or Parquet    Features and query-group
                                      identifiers used for
                                      training/evaluation

  `model_metadata.json`               Model type, parameters, seed,
                                      feature schema and training split

  `evaluation_metrics.json`           Held-out metrics for all baselines
                                      and selector

  `cv_results.csv`                    Grouped cross-validation results

  `figures/`                          Reproducible plots generated from
                                      raw data

  `demo_model`                        Serialized selector used by the
                                      dashboard

  `README.md`                         Reproduction and application
                                      instructions
  -----------------------------------------------------------------------

Each output must include enough metadata to identify the experiment
configuration that produced it.

------------------------------------------------------------------------

# 12. Technical completion checklist

## Database and workload

-   [ ] PostgreSQL and pgvector versions are pinned and recorded.
-   [ ] Dataset is validated and checksummed.
-   [ ] Both filter families are generated deterministically.
-   [ ] Actual selectivity is recorded for every workload instance.
-   [ ] Local correlation is independently defined and documented.
-   [ ] Exact, HNSW and IVFFlat access paths are verified.
-   [ ] Ground truth is independently checked on a deterministic subset.
-   [ ] ANN configurations are tuned on a separate subset and frozen.

## Benchmark

-   [ ] Pilot establishes runtime and resource requirements.
-   [ ] Strategy execution order is randomized or rotated.
-   [ ] Repeated timings are saved individually.
-   [ ] Cache policy is documented.
-   [ ] Recall, latency and actual plans are recorded.
-   [ ] Results are persisted incrementally.
-   [ ] Invalid or incorrect access-path runs are rejected.

## Selector and evaluation

-   [ ] Labels are constructed using the recall constraint.
-   [ ] Query-level grouping prevents leakage.
-   [ ] Feature and threshold tuning uses training data only.
-   [ ] Required baselines are evaluated on identical held-out
    instances.
-   [ ] End-to-end overhead is measured.
-   [ ] Recall-target success and latency are reported.
-   [ ] Oracle is labelled as an idealized reference.

## Demonstration

-   [ ] Streamlit app starts using documented commands.
-   [ ] Real selector artifact is loaded.
-   [ ] Features and decision path are visible.
-   [ ] Selected PostgreSQL strategy actually executes.
-   [ ] Access path is checked.
-   [ ] Live and historical measurements are clearly separated.
-   [ ] Recall is displayed only when valid ground truth is available.
-   [ ] Fallback mode is clearly labelled.

## Reproducibility

-   [ ] Environment, seeds and configurations are recorded.
-   [ ] Raw results are preserved.
-   [ ] Model and metadata artifacts are saved.
-   [ ] Figures are generated from saved data.
-   [ ] README reproduction instructions are tested.

------------------------------------------------------------------------

# 13. Implementation principle

Prioritize correctness of the three execution paths, ground truth and
benchmark measurements before model complexity or dashboard polish. The
technical work is successful only when it produces reproducible evidence
and a working selector whose decisions can be inspected and
demonstrated.
