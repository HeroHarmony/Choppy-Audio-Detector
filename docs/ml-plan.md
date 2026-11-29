# ML Detection Plan

## Goal
Build an experimental ML-based audio glitch classifier that improves recall on hard real-world cases without replacing the current rule-based detector immediately.

The ML path should start as an analysis and comparison tool, then graduate into an optional second-opinion path, and only later be considered for production alerting.

## Why This Exists

Current rule-based tuning has reached a predictable limit:

- obvious glitch cases are often recoverable
- some subtle or bursty cases remain near-threshold and never escalate
- pushing thresholds harder tends to trade recall for more false positives
- the detector is being tuned for live usefulness, not perfect offline classification

An ML classifier may combine weak signals more effectively than fixed threshold logic, especially for cases like:

- subtle low-ambient glitching
- bursty silence-gap patterns that do not cleanly trip current promotions
- content-dependent edge cases where no single rule is decisive

## Non-Goals

This plan does **not** aim to:

- train a large language model
- build a huge end-to-end audio foundation model
- replace the current detector in one step
- depend on cloud inference
- require a GPU in phase 1

The first successful version should be:

- small
- local
- reproducible
- explainable enough to compare with the current detector

## Constraints

- Labeled data is limited and currently hand-curated.
- Human markers are helpful but not perfect ground truth.
- Live usefulness matters more than perfect offline metrics.
- The current codebase already produces valuable structured features and reports; the plan should reuse them.

## Existing Assets

The project already has the foundations of an ML dataset pipeline:

- original sample WAVs
- live-captured WAVs
- baseline sidecars (`.wav.baseline.json`)
- filename expectation tags:
  - `[no glitch]`
  - `[glitch]`
  - `[glitchy]`
  - `[continuous glitchy]`
- human markers (`.markers.json`)
- full diagnostic Playground reports
- rule-based per-window telemetry:
  - confidence
  - active methods
  - silence ratio
  - gap count / max gap
  - envelope score
  - modulation strength / depth / concentration
  - cluster summaries
  - prod alert simulation summaries

## Design Principles

1. Use the current detector as a feature generator first.
- Do not throw away existing feature engineering.

2. Keep labeling provenance explicit.
- Distinguish filename label, marker-derived label, and derived report label.

3. Optimize for production usefulness.
- The evaluation target is not just `TP/TN/FP/FN`.
- “Would this likely alert in a useful way?” matters.

4. Start with interpretable local models.
- Prefer tabular models first.

5. Add ML as comparison before replacement.
- The first integration should be analysis-only or advisory.

## Proposed Phases

## Phase 1: Dataset Definition

### Objective
Define exactly what one ML training example is.

### Recommended initial unit
One training row per analyzed window.

Each row should include:

- source file path
- source type:
  - original sample
  - live capture
- expected outcome label
- marker overlap label if available
- baseline metadata
- window metadata:
  - start ms
  - end ms
  - window ms
  - step ms
- current detector outputs:
  - confidence
  - high confidence flag
  - dedup/count status if available
  - active methods
- raw features:
  - RMS / dBFS
  - silence ratio
  - gap count
  - max gap ms
  - envelope discontinuity score
  - modulation strength
  - modulation depth
  - modulation peak concentration
- optional context:
  - neighboring-window rolling stats
  - local burst index / cluster id

### Labels

Keep multiple labels instead of pretending there is only one truth:

- `expected_file_label`
- `marker_overlap_label`
- `rule_detected_label`
- `prod_sim_counted_label`

For phase 1, the best target label is likely:

- `marker_overlap_label` when markers exist
- otherwise fallback to file-level expected label with caution

### Deliverable

- documented CSV or parquet schema
- one exporter that generates the dataset from current reports and sidecars

## Phase 2: Dataset Export Tooling

### Objective
Create a reproducible local export step.

### Proposed outputs

- `ml_data/windows.csv` or `ml_data/windows.parquet`
- `ml_data/files.csv`
- `ml_data/README.md`

### Export responsibilities

The exporter should:

- scan `Reports/`
- parse report metadata and per-window rows
- join in:
  - baseline sidecars
  - marker sidecars
  - filename tags
- emit stable row ids
- record label provenance

### Suggested implementation

Start with a script such as:

- `tools/export_ml_dataset.py`

## Phase 3: Baseline Models

### Objective
Prove whether a small local classifier learns anything useful from the existing features.

### First model candidates

Use tabular models first:

- logistic regression
- random forest
- gradient boosting
- XGBoost / LightGBM if dependencies are acceptable
- small MLP only if simpler models plateau

### Why tabular first

- fast to train locally
- small data requirement
- easier feature importance inspection
- easier debugging when outputs are wrong

### Inputs

Use engineered features from reports first, not raw waveform.

### Outputs

Initial output can be:

- binary probability: `glitchy window probability`

Optional later outputs:

- `none / subtle / obvious`
- `countable / non-countable / uncertain`

## Phase 4: Evaluation

### Objective
Measure usefulness against the real product goal.

### Offline metrics

Track:

- precision
- recall
- ROC-AUC / PR-AUC
- confusion matrix

But also track operational metrics:

- burst recall on marker clusters
- false-positive windows per minute on clean files
- predicted counted events per loop
- predicted “would alert” judgement

### Evaluation splits

Avoid leakage by splitting by sample file, not by random window:

- train on some files
- validate on different files

Otherwise overlapping windows will massively overstate accuracy.

### Key comparisons

Compare ML against:

- current detector confidence
- current rule-based high-conf decision
- current prod alert simulation judgement

## Phase 5: Second-Opinion Integration

### Objective
Use ML safely before giving it production authority.

### First integration target
Playground only.

Possible additions:

- `ML score` per window in reports
- file-level `ML alert projection`
- ML vs rule disagreement summary

### Why Playground first

- easier to debug
- no risk to live alerts
- lets the dataset grow while the model is being judged

## Phase 6: Runtime Experiment

### Objective
Try ML in the live detector without making it the only path.

### Safe rollout options

1. Advisory mode
- ML logs “would count” events but does not alert.

2. Fusion mode
- alert when either:
  - rule detector is strong enough, or
  - ML score and rule evidence agree

3. Override mode
- only after strong validation

### Recommended first runtime use

Use ML as a promotion or tie-breaker for near-threshold windows, not as a total replacement.

## Future Phase: Spectrogram Model

If feature-based models plateau, the next step is not an LLM. It is a small audio model:

- mel spectrogram input
- compact CNN
- local binary or multi-class classifier

This should only happen after the tabular baseline is built and measured.

## Data Risks

1. Too little data
- A tiny dataset will overfit.

2. Label noise
- Human markers are useful but incomplete.

3. Window overlap leakage
- Random train/test splits across overlapping windows will produce misleadingly good scores.

4. Sample bias
- If most training data comes from only a few glitch styles, the model will inherit that narrow view.

## Immediate Next Steps

1. Finalize the training-row schema.
2. Build dataset exporter from existing reports and sidecars.
3. Generate the first local dataset from current sample library.
4. Train a simple tabular baseline.
5. Compare its predictions against:
- current detector confidence
- current prod alert simulation
- human marker overlap where available

## Proposed Success Criteria

Phase 1 is successful if:

- a reproducible dataset export exists
- label provenance is explicit
- one simple model can be trained locally and evaluated honestly

Phase 2 is successful if:

- the model recovers at least some hard cases better than the current rules
- while not exploding false positives on known clean controls

Phase 3 is successful if:

- Playground can show ML-vs-rule comparisons on saved captures
- and those comparisons actually help tuning decisions

## Open Questions

1. Should the first ML target be:
- per-window classification
- per-cluster classification
- or file-level alertability?

2. Should human markers be:
- hard positive labels
- soft labels
- or evaluation-only signals?

3. Should baseline-profile values be included as model inputs directly?

4. Should live captures and original WAVs be trained together or evaluated separately at first?

## Initial Recommendation

Start with:

- per-window tabular classification
- label provenance preserved
- feature reuse from current reports
- Playground-only comparison before runtime integration

That is the lowest-risk path from today’s rule-based system to an actually testable ML detector.
