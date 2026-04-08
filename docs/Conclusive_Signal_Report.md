# From Sensor Ambiguity to Reliable Gas Event Detection

This report documents a conclusive analysis of a 16-channel gas-sensing system designed to monitor ambient air, identify different gas signatures, and detect fire-related disturbances. The goal is to determine whether the system can reliably separate normal background air from gas exposures and combustion-like events under real operating noise and drift.

The analysis is anchored on one labeled reference run and two unlabeled field scenarios. Together they answer a practical question: does the sensor stack contain enough structured signal to support deployable event detection logic, or is the observed behavior too unstable and ambiguous to trust?

## What the Analysis Proves

- The labeled reference dataset is strongly separable in normalized feature space. A cross-validated random-forest model reaches **AUROC 0.998**, **accuracy 0.983**, and **F1 0.989**.
- Drift is not the dominant blocker once the signal is expressed as a rolling-baseline relative response. In both field scenarios, event energy separates cleanly from background after normalization.
- The field runs do not collapse into a single ambiguous pattern. They split into two distinct operational regimes:
  - **Field Scenario A**: a repeatable exposure cycle with fixed-duration events and consistent recurrence.
  - **Field Scenario B**: a short, lower-count disturbance regime with broader event windows and weaker recurrence.

## From Sense-Making to Measurable Evidence

The earlier [Sense-Making Report](Sense_Making_Report.md) established the first working hypotheses for this system:

- healthy baseline behavior should show strong redundancy across channels
- drift should be treated as slow-moving context rather than a direct alert condition
- gas exposure should appear as a repeatable multi-channel response pattern
- fire-like disturbances should appear as high-energy, system-wide events

The current analysis reinforces those ideas with quantitative evidence: cross-validated reference classification, repeatable event segmentation, recurrence metrics, and event geometry across the field runs.

## The Visual Story Behind the Detection Logic

The original sense-making work remains important because it shows the raw behavioral patterns that motivated the later detection logic.

### A Stable Baseline Across the Sensor Stack

The baseline lab run shows strong structural similarity across channels. That is the first signal that the stack behaves like a coordinated sensing system rather than a collection of unrelated noisy probes.

![Baseline Channel Health](../analysis_plots/QC_Lab_Data_time_series.png)
*Figure: The baseline run shows the channels recovering with the same overall shape, which is the foundation for any reliable consensus-based detector.*

### Drift Is Context, Not the Event

The field drift plot makes the main operating challenge obvious: baselines move over time. This is why the final detection logic is built around rolling normalization and event-relative behavior instead of fixed thresholds.

![Field Drift](../analysis_plots/Field_NH3_drift.png)
*Figure: The background level wanders over time, which makes absolute thresholds fragile and pushes the design toward rolling-baseline normalization.*

### Fire Behaves Like a Whole-System Disturbance

The fire heatmap shows the channels moving together as a coherent, high-energy event rather than an isolated spike on one or two sensors.

![Fire Heatmap](../analysis_plots/Field_Fire_heatmap.png)
*Figure: A fire-like disturbance activates the stack as a coordinated event, producing strong channel-to-channel agreement rather than sparse isolated changes.*

The PCA view of the same fire run shows dimensional collapse into a dominant shared mode, which is exactly the kind of structure expected from a strong combustion-related disturbance.

![Fire PCA](../analysis_plots/Field_Fire_pca.png)
*Figure: The fire run collapses into a dominant shared direction in feature space, which is a compact signature of a system-wide event.*

## Controlled Validation in the Reference Run

The strongest discriminative channels are S15 (S/N 3.29), S14 (S/N 2.24), S12 (S/N 1.71). This confirms that the platform already contains enough structured signal to separate baseline from exposure in a repeatable way.

![Reference Lab Effect Size](../outputs/sanitized/figures/reference_lab_effect_size.png)
*Figure: A small subset of channels carries especially strong separation power, but the stack as a whole contains enough structure to support robust classification.*

## Two Distinct Field Operating Modes

### Field Scenario A
- Interpretation: **repeatable exposure cycle**
- Event count: **7**
- Mean event duration: **159.4 samples**
- Inter-event spacing: **3349.3 +/- 63.3 samples**
- Event-to-background energy ratio: **1801.5x**
- Dominant channels: **S03, S06, S01**

![Field Scenario A Timeline](../outputs/sanitized/figures/field_scenario_a_timeline.png)
### Field Scenario B
- Interpretation: **short, high-confidence disturbance burst**
- Event count: **2**
- Mean event duration: **196.0 samples**
- Inter-event spacing: **552.0 +/- 0.0 samples**
- Event-to-background energy ratio: **26.6x**
- Dominant channels: **S02, S16, S15**

![Field Scenario B Timeline](../outputs/sanitized/figures/field_scenario_b_timeline.png)

## Event Geometry That Separates the Modes

The geometry plot below summarizes each segmented event using normalized descriptors. The x-axis is peak normalized event energy, and the y-axis is the fraction of within-event variance explained by the first principal component.

![Field Event Geometry](../outputs/sanitized/figures/field_event_geometry.png)
*Figure: Once events are reduced to normalized shape and energy, the field runs separate into distinct operating modes rather than blending into one noisy cluster.*

## What This Means for Deployment

1. The reference data supports a reliable detection layer, not just exploratory visualization.
2. Rolling-baseline normalization is sufficient to separate slow context drift from eventful behavior.
3. The system exhibits at least two distinct field operating regimes: a repeatable exposure cycle and a shorter disturbance regime.
4. The next device-side implementation should focus on normalized energy, channel participation, event duration, and event geometry rather than fixed raw thresholds.

## A Practical Detection Blueprint

1. Maintain a rolling per-channel baseline.
2. Convert each channel into a relative response against that local baseline.
3. Aggregate into three online statistics: mean absolute response, participation ratio, and event duration.
4. Trigger an event only when participation crosses a minimum channel count for a minimum duration.
5. Route each event into a regime label using recurrence and event geometry instead of raw-value heuristics.

## What Would Strengthen It Further

- Only the reference dataset is explicitly labeled.
- The field conclusions are strong on segmentation and regime separation, but not yet a supervised taxonomy for every possible real-world gas class.
- If additional labeled field data becomes available, the current pipeline can be extended into a full deployment classifier and a broader gas taxonomy.
