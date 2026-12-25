# Research Paper Writing Plan

## Adaptive Execution Plan Selection for Filtered Vector Search in PostgreSQL

**Purpose:** Write an academically defensible research paper using the
actual measurements, model evaluation and implementation artifacts
produced by the Technical Implementation Plan.\
**Target audience:** Postgraduate academic research committee\
**Primary output:** A complete research paper with reproducible tables,
figures, references and limitations.

------------------------------------------------------------------------

# 1. Core writing rule

This paper is result-driven. The technical implementation is the source
of truth for: - What was implemented. - Which workload was actually
tested. - Which database and extension versions were used. - Which ANN
configurations were selected. - Which measurements were collected. -
Which models and baselines were evaluated. - Whether the research
questions were supported by the evidence.

Do not write result claims before the corresponding technical outputs
exist. Do not invent, estimate or extrapolate experimental values and
present them as observed results.

If the final implementation differs from the proposed design, describe
what was actually done and explain the deviation. The paper must report
the completed experiment, not the original intention.

The paper must not claim that machine learning is useful merely because
the classifier predicts labels accurately. Its central evaluation is
whether the selector improves latency while respecting the recall
constraint, including feature-acquisition and prediction overhead.

------------------------------------------------------------------------

# 2. Research framing

## 2.1 Working title

**Adaptive Execution Plan Selection for Filtered Vector Search in
PostgreSQL Using Selectivity and Local Correlation**

The title may be refined after the related-work review and final
results, but it must accurately describe the implemented contribution.

## 2.2 Research problem

Filtered vector search combines a vector similarity operation with
relational predicates. Depending on filter selectivity and the
relationship between the filter and vector-space neighborhoods, exact
search and approximate nearest-neighbor indexes can have different
performance and recall characteristics.

The paper studies whether a lightweight, interpretable selector can
choose between exact search, HNSW and IVFFlat in PostgreSQL, using
selectivity and local filter/vector correlation, while maintaining a
predefined recall@10 threshold.

## 2.3 Research questions

-   **RQ1:** How do filter selectivity and local filter/vector
    correlation affect the performance and recall of exact, HNSW and
    IVFFlat filtered vector search?
-   **RQ2:** Can a learned selector reduce query latency while
    maintaining recall@10 \>= 0.95, compared with PostgreSQL defaults
    and simple heuristic baselines?
-   **RQ3:** How well does the selector generalize to unseen query
    vectors and selectivity levels?

## 2.4 Hypotheses to evaluate

Use these as hypotheses, not as assumed conclusions:

-   **H1:** The relative performance of exact, HNSW and IVFFlat varies
    with filter selectivity.
-   **H2:** Local filter/vector correlation provides information beyond
    global selectivity for predicting a suitable execution strategy.
-   **H3:** A learned selector can reduce latency against relevant
    non-oracle baselines while maintaining the recall target.
-   **H4:** The selector's performance may decline under query or
    selectivity distributions not represented in training.

Retain, revise or remove hypotheses according to the actual experiment
design and the evidence collected.

## 2.5 Contribution statement

The intended contribution is a lightweight, interpretable,
PostgreSQL-specific execution-plan selection approach for filtered
vector search, using selectivity and local filter-correlation features
under an explicit recall constraint.

The related-work review must establish the exact distinction from prior
filtered ANN and adaptive query optimization work. Do not claim to
invent adaptive query optimization or filtered ANN planning.

------------------------------------------------------------------------

# 3. Required source artifacts before drafting results

The technical implementation should provide the following evidence
package.

  -----------------------------------------------------------------------
  Source artifact                     Used for
  ----------------------------------- -----------------------------------
  `environment.json`                  Hardware, operating system,
                                      PostgreSQL, pgvector and software
                                      versions

  `dataset_metadata.json`             Dataset source, dimensions,
                                      row/query counts, checksums and
                                      distance metric

  `workload_config.json`              Filter definitions, target
                                      selectivities, query IDs and random
                                      seeds

  `index_config.json`                 Index definitions, ANN settings,
                                      build configuration and index sizes

  Raw benchmark data                  All per-instance, per-strategy,
                                      per-repetition measurements

  `ground_truth_validation.json`      Exact-result validation and
                                      correctness checks

  Feature dataset                     Features, labels and query-group
                                      identifiers

  `model_metadata.json`               Model type, parameters, seed,
                                      feature schema and data split

  `evaluation_metrics.json`           Held-out selector and baseline
                                      metrics

  `cv_results.csv`                    Grouped cross-validation results

  Figures directory                   Plots generated directly from the
                                      raw measurements

  Model artifact                      The exact trained model used in
                                      evaluation and demonstration
  -----------------------------------------------------------------------

Before writing, verify that the artifacts agree with one another and
identify the final experiment configuration. Do not combine measurements
from different configurations without explicitly separating them.

------------------------------------------------------------------------

# 4. Paper structure

Use the institution's required template. If no template is prescribed,
an IEEE-style two-column format is a reasonable starting point. The
final length should follow the institution's requirements rather than an
arbitrary page target.

## Abstract

Write the abstract last.

It should contain: - The filtered vector search problem. - The execution
strategies considered. - The proposed selector and its input features. -
The dataset and experimental setup as actually executed. - The principal
measured result, including latency and recall behavior. - The main
contribution and most important limitation.

Do not include unmeasured claims or generic claims such as
"significantly improves performance" unless supported by appropriate
statistical evidence.

## 1. Introduction

Suggested flow:

1.  Introduce vector search and its role in modern retrieval systems.
2.  Explain why relational filtering complicates vector search
    execution.
3.  Introduce the three strategies studied: exact, HNSW and IVFFlat.
4.  Explain why a single strategy may not be optimal across different
    filter conditions.
5.  State the problem and research gap established by the literature
    review.
6.  Present the research questions.
7.  Summarize the method and contributions.
8.  Outline the remainder of the paper.

The introduction should establish why the problem matters without
presenting detailed experimental results prematurely.

## 2. Background and Related Work

Organize the discussion around:

### 2.1 Vector search and approximate nearest-neighbor indexing

Explain the relevant properties of exact search, HNSW and IVFFlat.

### 2.2 Filtered approximate nearest-neighbor search

Review how relational predicates interact with ANN candidate generation
and recall.

### 2.3 PostgreSQL and pgvector

Describe the relevant PostgreSQL execution context and pgvector
behavior. Cite official documentation for implementation-specific
details.

### 2.4 Adaptive execution and learned plan selection

Review work on choosing execution strategies based on workload features,
selectivity or other query characteristics.

### 2.5 Research gap

Compare the closest prior work directly with this study: - What
execution choices does prior work address? - Does it consider relational
filter selectivity? - Does it model local filter/vector correlation? -
Does it enforce a recall constraint? - Does it evaluate selector
overhead? - Does it target PostgreSQL/pgvector?

Conclude with a narrow, defensible statement of what this study adds.

Verify exact author lists, titles, venues, years, DOI/arXiv identifiers
and publication status. Clearly distinguish peer-reviewed work from
preprints.

## 3. Problem Formulation

Define: - Query vector (q). - Filter predicate (F). - Filter selectivity
(s). - Local filter rate. - Global filter rate. - Correlation feature. -
Candidate execution strategies (P = {P\_{exact}, P\_{HNSW},
P\_{IVF}}). - Recall@10. - Query latency and selector overhead.

State the optimization objective:

Choose the lowest-latency eligible strategy subject to:

`recall@10 >= 0.95`

Clarify whether latency refers to query execution alone or end-to-end
selector latency. Report both in the evaluation.

Define recall consistently:

`recall@10 = |approximate_top_10 intersect exact_top_10| / 10`

Explain the treatment of filters with fewer than ten eligible rows.

## 4. Proposed Method

### 4.1 System overview

Describe the actual pipeline: 1. Receive query and filter. 2. Obtain
selectivity and local-correlation features. 3. Predict a strategy. 4.
Execute the chosen PostgreSQL query. 5. Return results and record
measurements.

Include an architecture diagram generated from the implemented system.

### 4.2 Workload features

Explain the actual selectivity estimation method and the local-to-global
correlation feature.

If the implemented feature is:

`correlation_ratio = local_filter_rate / global_filter_rate`

define the local neighborhood independently of the filter predicate.
Explain how zero denominators and empty neighborhoods are handled.

### 4.3 Strategy selection model

Describe the Decision Tree configuration actually used. Include the
final feature set, depth, random seed and training procedure.

If XGBoost was not implemented, do not describe it as part of the
proposed deployed method. It may be mentioned as planned or excluded
only if relevant.

### 4.4 Label generation

Explain: - Recall-based eligibility. - Selection of the lowest-latency
eligible strategy. - Tie tolerance, if used. - Exact-search fallback
when no approximate method meets the recall threshold.

### 4.5 Runtime overhead

Explain how feature extraction, prediction and query execution are
measured separately and combined into end-to-end latency.

## 5. Experimental Setup

This section must describe the experiment as actually run.

### 5.1 Dataset

Report SIFT1M source, number of vectors loaded, dimensions, query count
and distance metric. Include GloVe only if the optional experiment was
actually completed.

### 5.2 Hardware and software

Use values from `environment.json`. Report CPU, RAM, storage, operating
system, PostgreSQL, pgvector, Python and relevant package versions.

### 5.3 Workload construction

Describe: - Random/uncorrelated filters. - Correlated cluster-based
filters. - Actual selectivity levels and any deviations from target
levels. - Query vector selection and random seeds. - How the local
correlation feature was computed.

### 5.4 Index configuration

Report exact index definitions and the final HNSW and IVFFlat settings
selected through the tuning procedure. Explain which queries were used
for tuning and confirm that the final test set was not used to choose
configurations.

### 5.5 Benchmark protocol

Report: - Number of query/filter instances. - Warm-up procedure. -
Number of timed repetitions. - Strategy execution-order randomization or
rotation. - Cache policy. - Timing statistics. - How invalid access-path
runs were detected. - How results were persisted.

### 5.6 Data splitting and leakage prevention

Explain query-ID grouping, the training/test split and GroupKFold
validation. State how all instances derived from the same query vector
were kept in one partition.

## 6. Results

Populate this section only from saved benchmark outputs.

### 6.1 Execution strategy performance

Compare exact, HNSW and IVFFlat latency across actual selectivity
levels, separately for random and correlated filters.

Discuss observed crossover behavior only where supported by the
measurements.

### 6.2 Recall behavior

Report recall@10 distributions and recall-target success rates. Identify
configurations and workload conditions that fail the 0.95 target.

Do not report only average recall if some workload categories have
important failures.

### 6.3 Effect of filter/vector correlation

Compare random and correlated filters at similar actual selectivity.
Discuss whether local correlation changes latency, recall or the
preferred strategy.

Be explicit if actual selectivities are not perfectly matched.

### 6.4 Selector and baseline comparison

Compare: - PostgreSQL default. - PostgreSQL default with iterative
scanning. - Always exact. - Always HNSW. - Always IVFFlat. -
Selectivity-only heuristic. - Selectivity-plus-correlation heuristic. -
Decision Tree selector. - XGBoost, only if implemented. - Oracle
reference.

The oracle is an idealized reference, not a deployable baseline.

### 6.5 End-to-end overhead

Report feature extraction, model inference and query execution
separately. Compare query-only latency with end-to-end latency.

Discuss whether selector overhead offsets the execution-time savings.

### 6.6 Generalization

Report grouped cross-validation and held-out query performance. Include
held-out selectivity results only if that experiment was actually
performed.

Do not imply generalization to unseen datasets or database
configurations unless they were tested.

## 7. Discussion

Interpret the findings in relation to the research questions.

Address: - Whether selectivity is sufficient to explain strategy
performance. - Whether local correlation adds useful information. -
Whether the Decision Tree provides a useful trade-off between
interpretability and performance. - Whether the selector improves over
simple heuristics. - Whether the recall constraint is maintained. -
Whether feature extraction overhead is acceptable. - Which workload
categories benefit most and least. - Whether the observed results
support each hypothesis.

Separate measured findings from possible explanations. Avoid treating
correlation as proof of causation.

## 8. Threats to Validity and Limitations

Discuss at least: - Synthetic random and cluster-based filters may not
represent all application workloads. - Results depend on the tested
PostgreSQL/pgvector versions and hardware. - The primary experiment uses
one dataset and one distance metric. - The primary k value is 10. -
Selectivity estimates may be inaccurate. - Local correlation feature
acquisition may be costly. - ANN parameter tuning affects observed
crossover points. - Cache state and timing noise affect latency. - The
selector may not generalize to other distributions or database
configurations. - The oracle reference does not include
feature-acquisition overhead.

Be clear about what was not tested. Do not disguise limitations as
future-work claims.

## 9. Conclusion and Future Work

Summarize: - The problem studied. - The implemented selector. - The most
important measured findings. - Whether the research questions were
answered. - The contribution supported by the evidence. - The main
limitations.

Future work may include: - Additional datasets and distance metrics. -
More realistic application filters. - Other k values. - Improved feature
estimation. - Per-query ANN parameter selection. - Additional database
configurations.

Only suggest extensions that logically follow from the observed
limitations.

## References

Use the required citation style consistently. Verify every reference
against the original publication or authoritative bibliographic source.

------------------------------------------------------------------------

# 5. Required tables and figures

Generate all tables and figures from the technical experiment outputs.

## 5.1 Figures

**Figure 1 --- System architecture** - Query and filter input. - Feature
extraction. - Selector. - PostgreSQL execution strategy. - Result and
measurement output.

**Figure 2 --- Latency versus actual selectivity** - Separate panels for
random and correlated filters. - Exact, HNSW and IVFFlat series. - State
whether values are medians, means or another statistic. - Include units
and sample counts.

**Figure 3 --- Recall@10 versus actual selectivity** - Separate panels
for filter family. - Show the 0.95 recall target.

**Figure 4 --- Baseline and selector comparison** - Compare
recall-target success and latency. - Include the heuristic baselines and
PostgreSQL defaults. - Clearly distinguish the oracle.

**Figure 5 --- Decision Tree** - Show the final trained tree or a
readable simplified rendering. - Explain feature splits in the text.

**Figure 6 --- End-to-end latency breakdown** - Feature acquisition. -
Model inference. - Query execution.

Optional: - Generalization plot for held-out selectivity levels. -
Feature-distribution or feature-importance analysis, if methodologically
justified.

## 5.2 Tables

**Table 1 --- Dataset and environment** - Dataset, dimensions, vector
count, query count, distance metric, hardware and software versions.

**Table 2 --- Index configurations** - HNSW and IVFFlat definitions and
final ANN settings.

**Table 3 --- Workload characteristics** - Filter family, target
selectivity, actual selectivity distribution, and instance counts.

**Table 4 --- Baseline and selector results** - Recall-target success,
median/p95 latency and relevant end-to-end measurements.

**Table 5 --- Cross-validation and held-out evaluation** - Grouped CV
results and final test metrics.

Do not fill tables with values copied manually from console output.
Generate them from saved result files.

------------------------------------------------------------------------

# 6. Statistical and reporting standards

-   Report sample counts for every result category.
-   Use median/p50 and p95 latency, plus a dispersion measure such as
    IQR.
-   Explain cache policy and repetition procedure.
-   Avoid claiming significance based only on small differences in
    averages.
-   If statistical tests or confidence intervals are used, state the
    method and why it is appropriate.
-   Report failed recall cases, invalid runs and excluded instances with
    reasons.
-   Keep target selectivity distinct from actual selectivity.
-   Keep query execution latency distinct from end-to-end selector
    latency.
-   Keep live demonstration measurements distinct from offline benchmark
    results.
-   Report the actual workload size if it differs from the proposed
    workload.

If the measurements do not show an improvement, report that outcome
honestly. A negative or mixed result can still be academically useful if
the methodology is sound.

------------------------------------------------------------------------

# 7. Literature review and citation workflow

The original research direction includes work on filter-agnostic vector
search in PostgreSQL, filtered ANN, attribute filtering, HNSW, ACORN and
Milvus.

For every source: - Verify title and author list. - Verify publication
venue and year. - Verify DOI or arXiv identifier. - Identify whether it
is peer-reviewed or a preprint. - Read the relevant method and
evaluation sections. - Record the problem addressed, assumptions,
datasets, metrics and limitations. - Identify exactly how it differs
from this project.

Use official pgvector and PostgreSQL documentation for
implementation-specific behavior. Do not treat product documentation as
a substitute for academic related work.

Build a comparison matrix:

  -----------------------------------------------------------------------------
  Prior work  Problem     Filtering   Index/DB    Recall/latency   Difference
              addressed   approach    context     evaluation       from this
                                                                   study
  ----------- ----------- ----------- ----------- ---------------- ------------

  -----------------------------------------------------------------------------

Do not claim novelty until the closest related work has been compared
directly.

------------------------------------------------------------------------

# 8. Academic presentation derived from the paper

Prepare the presentation only after the final analysis and paper claims
are stable.

## 8.1 Slide structure

1.  **Title and research context** --- title, researcher, institution,
    supervisor and date.
2.  **Problem statement** --- filtered vector search and why one
    strategy may not always be best.
3.  **Technical background** --- exact search, HNSW and IVFFlat.
4.  **Research gap and questions** --- the specific gap supported by the
    literature review.
5.  **Proposed approach** --- recall-constrained plan selection.
6.  **System architecture** --- PostgreSQL, feature extraction,
    classifier and execution.
7.  **Experimental methodology** --- dataset, filters, selectivity,
    correlation, hardware and metrics.
8.  **Execution strategy results** --- observed crossover and recall
    behavior.
9.  **Selector evaluation** --- comparison with defaults and heuristic
    baselines.
10. **Interpretability and demonstration** --- one actual decision
    traced from features to execution.
11. **Limitations and threats to validity** --- based on the completed
    experiment.
12. **Conclusion and questions** --- answer the research questions and
    state the evidence-backed contribution.

Use actual final results. Preliminary or incomplete findings must be
labelled as such.

## 8.2 Demonstration narrative

The technical dashboard should support this explanation: 1. Submit a
query vector and filter. 2. Change selectivity or filter family. 3.
Display extracted features. 4. Show the selector's decision path. 5.
Execute the selected strategy. 6. Show the actual PostgreSQL access
path. 7. Display latency and top-10 results. 8. Compare with
alternatives using live measurements or clearly labelled historical
benchmark data. 9. Show recall only when exact ground truth is
available.

The demonstration illustrates the implementation; the paper's
conclusions must come from the controlled evaluation, not from one
hand-picked demo query.

------------------------------------------------------------------------

# 9. Writing and verification workflow

Follow this dependency order:

1.  **Freeze the experiment record.** Identify the final dataset,
    workload, index configuration, model and evaluation artifacts.
2.  **Validate the evidence.** Check raw data, query counts, access
    paths, missing values, exclusions and configuration consistency.
3.  **Complete the related-work matrix.** Verify references and
    establish the research gap.
4.  **Write the methodology.** Describe only the implementation and
    benchmark protocol actually used.
5.  **Generate tables and figures.** Use scripts that read the saved
    result files.
6.  **Write the results.** Describe the observed patterns without
    speculation.
7.  **Write the discussion.** Interpret findings in relation to the
    research questions and hypotheses.
8.  **Write limitations and conclusion.** Ensure every claim is
    supported.
9.  **Write the introduction and abstract.** Align the framing with the
    actual contribution and findings.
10. **Prepare the presentation.** Reuse the verified figures and claims
    from the paper.
11. **Audit the final document.** Check citations, equations, labels,
    units, sample counts and consistency across sections.

------------------------------------------------------------------------

# 10. Claim-to-evidence audit

Before submission, create a claim-to-evidence table.

  -----------------------------------------------------------------------
  Paper claim                         Required evidence
  ----------------------------------- -----------------------------------
  Strategy performance changes with   Per-strategy latency and recall
  selectivity                         grouped by actual selectivity

  Correlation affects filtered vector Comparable random/correlated
  search                              workloads and local/global feature
                                      measurements

  Local correlation adds predictive   Evaluation against selectivity-only
  value                               baseline and/or controlled feature
                                      ablation

  Selector improves latency           Held-out comparison against
                                      PostgreSQL defaults and heuristics

  Recall constraint is maintained     Held-out recall-target success rate
                                      and per-category recall

  Selector overhead is acceptable     Feature, inference and query
                                      execution timings

  Model generalizes to unseen queries Query-grouped held-out evaluation

  Model generalizes to unseen         Separate held-out-selectivity
  selectivity levels                  experiment, if performed

  Method is reproducible              Environment metadata, seeds,
                                      configurations, raw results and
                                      scripts
  -----------------------------------------------------------------------

If the evidence for a claim is missing, remove or qualify the claim. Do
not use a dashboard screenshot or a single demonstration query as
evidence for a general performance claim.

------------------------------------------------------------------------

# 11. Final paper acceptance checklist

## Research framing

-   [ ] Problem statement is precise.
-   [ ] Research questions match the implemented evaluation.
-   [ ] Contribution is narrow and supported by related work.
-   [ ] Hypotheses are treated as hypotheses, not assumed findings.

## Methodology

-   [ ] Dataset and environment details match the experiment record.
-   [ ] Filter construction and actual selectivity are explained.
-   [ ] Correlation feature is independently defined.
-   [ ] Ground truth and recall calculation are documented.
-   [ ] ANN tuning and final settings are reported.
-   [ ] Query grouping and leakage prevention are explained.
-   [ ] Benchmark repetitions and cache policy are reported.

## Results and discussion

-   [ ] All result values come from saved benchmark artifacts.
-   [ ] Sample counts and units are present.
-   [ ] Recall failures are not hidden.
-   [ ] Query-only and end-to-end latency are separated.
-   [ ] Baselines are compared on the same held-out instances.
-   [ ] Oracle is identified as an idealized reference.
-   [ ] Conclusions answer the research questions.
-   [ ] Claims do not exceed the evidence.

## Academic quality

-   [ ] Related-work references are verified.
-   [ ] Novelty is compared with the closest prior work.
-   [ ] Figures and tables are legible and consistently labelled.
-   [ ] Limitations and threats to validity are explicit.
-   [ ] Abstract reflects final results.
-   [ ] Citation style and institution formatting are consistent.
-   [ ] Presentation uses the same final results and claims as the
    paper.

------------------------------------------------------------------------

# 12. Writing principle

The paper is not a description of what the project intended to build. It
is a scientific account of what was implemented, how it was evaluated,
what the measurements show and what can reasonably be concluded.

The technical implementation produces the evidence. The paper explains
and critically evaluates that evidence. The presentation communicates
the same conclusions without overstating them.
