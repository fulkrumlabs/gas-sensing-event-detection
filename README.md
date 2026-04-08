# From Sensor Ambiguity to Reliable Gas Event Detection

This repository packages the article, supporting reports, charts, and analysis code for a 16-channel gas-sensing system designed to monitor ambient air, identify different gas signatures, and detect fire-related disturbances.

The central write-up is the conclusive article:

- [Conclusive Signal Report](docs/Conclusive_Signal_Report.md)

It is reinforced by the earlier exploratory narrative:

- [Sense-Making Report](docs/Sense_Making_Report.md)

## What the Work Shows

- A labeled reference run is strongly separable in normalized feature space, reaching `AUROC 0.998`, `accuracy 0.983`, and `F1 0.989`.
- Drift is manageable once the stack is analyzed using a rolling baseline and relative response instead of fixed raw thresholds.
- The field runs split into two distinct operating modes rather than collapsing into one ambiguous pattern:
  - a repeatable exposure cycle
  - a shorter disturbance regime consistent with high-confidence fire-like behavior

## Article Figures

![Baseline Channel Health](analysis_plots/QC_Lab_Data_time_series.png)

![Field Drift](analysis_plots/Field_NH3_drift.png)

![Fire Heatmap](analysis_plots/Field_Fire_heatmap.png)

![Fire PCA](analysis_plots/Field_Fire_pca.png)

![Reference Lab Effect Size](outputs/sanitized/figures/reference_lab_effect_size.png)

![Field Event Geometry](outputs/sanitized/figures/field_event_geometry.png)

## Repository Layout

- `docs/Conclusive_Signal_Report.md`: polished article-style report
- `docs/Sense_Making_Report.md`: original exploratory report
- `analysis_plots/`: supporting visual evidence from the exploratory phase
- `outputs/sanitized/`: summary metrics, event table, and publishable figures
- `scripts/conclusive_analysis.py`: main analysis pipeline
- `scripts/analysis_scratchpad.py`: original EDA script
- `scripts/generate_notebook.py`: notebook generator used during the project

## Reproducing the Analysis

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Then place the local CSV inputs under `data/` and run:

```bash
python3 scripts/conclusive_analysis.py
```

The script writes the generated figures and summary artifacts into `outputs/sanitized/` and refreshes `docs/Conclusive_Signal_Report.md`.
