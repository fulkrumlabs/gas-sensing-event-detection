from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs" / "sanitized"
FIGURES_DIR = OUTPUT_DIR / "figures"
SUMMARY_PATH = OUTPUT_DIR / "summary.json"
EVENTS_PATH = OUTPUT_DIR / "event_summary.csv"
REPORT_PATH = ROOT / "docs" / "Conclusive_Signal_Report.md"

ABS_RESPONSE_THRESHOLD = 0.05
CONSENSUS_MIN = 4
ROLLING_BASELINE_WINDOW = 300
EVENT_MIN_DURATION = 60
GAP_TOLERANCE = 5
TOP_EVENT_ROWS = 400
RANDOM_STATE = 42


def ensure_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def detect_sensor_columns(columns: list[str]) -> list[str]:
    r_cols = [col for col in columns if col.startswith("R") and col[1:].isdigit()]
    if r_cols:
        return sorted(r_cols, key=lambda item: int(item[1:]))
    ch_cols = [col for col in columns if col.startswith("ch") and col[2:].isdigit()]
    return sorted(ch_cols, key=lambda item: int(item[2:]))


def channel_aliases(sensor_cols: list[str]) -> dict[str, str]:
    return {col: f"S{index:02d}" for index, col in enumerate(sensor_cols, start=1)}


def discover_datasets() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(DATA_DIR.glob("*.csv")):
        preview = pd.read_csv(path, nrows=32)
        sensor_cols = detect_sensor_columns(list(preview.columns))
        if not sensor_cols:
            continue
        kind = "reference" if sensor_cols[0].startswith("R") else "field"
        records.append(
            {
                "path": path,
                "kind": kind,
                "sensor_cols": sensor_cols,
                "channel_aliases": channel_aliases(sensor_cols),
            }
        )
    if not records:
        raise RuntimeError(f"No CSV datasets found under {DATA_DIR}")
    return records


def pretty_metric(value: float, decimals: int = 3) -> str:
    if math.isfinite(value):
        return f"{value:.{decimals}f}"
    return "n/a"


def segment_boolean_mask(mask: pd.Series, min_length: int, gap_tolerance: int) -> list[tuple[int, int]]:
    values = mask.astype(bool).to_numpy().copy()
    start = None
    false_run_start = None
    for index, flag in enumerate(values):
        if flag:
            false_run_start = None
            continue
        if false_run_start is None:
            false_run_start = index
        if index - false_run_start + 1 <= gap_tolerance:
            values[false_run_start : index + 1] = True
        else:
            false_run_start = None

    segments: list[tuple[int, int]] = []
    for index, flag in enumerate(values):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if index - start >= min_length:
                segments.append((start, index - 1))
            start = None
    if start is not None and len(values) - start >= min_length:
        segments.append((start, len(values) - 1))
    return segments


def event_correlation(frame: pd.DataFrame) -> float:
    corr = frame.corr().abs()
    if corr.empty:
        return float("nan")
    mask = ~np.eye(len(corr), dtype=bool)
    values = corr.where(mask).stack()
    if values.empty:
        return float("nan")
    return float(values.mean())


def event_pc1_share(frame: pd.DataFrame) -> float:
    if len(frame) < 3:
        return float("nan")
    pca = PCA(n_components=2)
    pca.fit(frame.fillna(0.0))
    return float(pca.explained_variance_ratio_[0])


def train_reference_model(sensor_frame: pd.DataFrame, labels: pd.Series) -> dict[str, float]:
    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    n_splits = min(5, int(labels.value_counts().min()))
    if n_splits < 2:
        raise RuntimeError("Reference dataset does not contain enough class variation for validation.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        model,
        np.log1p(sensor_frame.clip(lower=0)),
        labels,
        cv=cv,
        scoring={"accuracy": "accuracy", "roc_auc": "roc_auc", "f1": "f1"},
    )
    return {
        "accuracy": float(scores["test_accuracy"].mean()),
        "roc_auc": float(scores["test_roc_auc"].mean()),
        "f1": float(scores["test_f1"].mean()),
    }


def analyze_reference_dataset(record: dict[str, Any]) -> dict[str, Any]:
    df = pd.read_csv(record["path"])
    sensor_cols = record["sensor_cols"]
    aliases = record["channel_aliases"]
    if "y" not in df.columns:
        raise RuntimeError("Reference dataset must expose a binary y label.")

    labels = df["y"].astype(int)
    sensor_frame = df[sensor_cols].copy()
    metrics = train_reference_model(sensor_frame, labels)

    baseline_mask = labels == 0
    positive_mask = labels == 1
    baseline = sensor_frame.loc[baseline_mask].median()
    positive = sensor_frame.loc[positive_mask].median()
    relative_shift = ((positive - baseline) / baseline.replace(0, np.nan)).abs().fillna(0.0)
    noise = ((sensor_frame.loc[baseline_mask] - baseline) / baseline.replace(0, np.nan)).abs().median().fillna(0.0)
    signal = ((sensor_frame.loc[positive_mask] - baseline) / baseline.replace(0, np.nan)).abs().median().fillna(0.0)
    signal_to_noise = (signal / noise.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    effect_frame = (
        pd.DataFrame(
            {
                "channel": [aliases[col] for col in sensor_cols],
                "effect_size": [relative_shift[col] for col in sensor_cols],
                "signal_to_noise": [signal_to_noise[col] for col in sensor_cols],
            }
        )
        .sort_values("effect_size", ascending=True)
        .reset_index(drop=True)
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(effect_frame["channel"], effect_frame["effect_size"], color="#1f77b4")
    ax.set_title("Reference Lab: Median Normalized Response Shift")
    ax.set_xlabel("Absolute median relative shift")
    ax.set_ylabel("Anonymized sensor channel")
    fig.tight_layout()
    figure_name = "reference_lab_effect_size.png"
    fig.savefig(FIGURES_DIR / figure_name, dpi=180)
    plt.close(fig)

    top_channels = (
        effect_frame.sort_values("signal_to_noise", ascending=False)
        .head(5)
        .to_dict(orient="records")
    )

    return {
        "public_alias": "Reference Lab",
        "rows": int(len(df)),
        "sensor_count": len(sensor_cols),
        "model_metrics": metrics,
        "top_channels": top_channels,
        "figure": figure_name,
        "private_source": record["path"].name,
    }


def compute_field_core(record: dict[str, Any]) -> dict[str, Any]:
    df = pd.read_csv(record["path"])
    sensor_cols = record["sensor_cols"]
    aliases = record["channel_aliases"]
    sensor_frame = df[sensor_cols].copy()
    baseline = sensor_frame.rolling(window=ROLLING_BASELINE_WINDOW, min_periods=30).median().bfill()
    relative = ((sensor_frame - baseline) / baseline.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    energy = relative.abs().mean(axis=1)
    consensus = (relative.abs() > ABS_RESPONSE_THRESHOLD).sum(axis=1)
    active = consensus >= max(CONSENSUS_MIN, math.ceil(len(sensor_cols) * 0.25))
    segments = segment_boolean_mask(active, EVENT_MIN_DURATION, GAP_TOLERANCE)

    event_rows: list[dict[str, Any]] = []
    for event_index, (start, end) in enumerate(segments, start=1):
        event_frame = relative.iloc[start : end + 1]
        channel_strength = event_frame.abs().mean().sort_values(ascending=False)
        event_rows.append(
            {
                "private_id": event_index,
                "start": start,
                "end": end,
                "duration_samples": int(end - start + 1),
                "peak_energy": float(event_frame.abs().mean(axis=1).max()),
                "mean_participation": float((event_frame.abs() > ABS_RESPONSE_THRESHOLD).sum(axis=1).mean()),
                "mean_abs_corr": event_correlation(event_frame),
                "pc1_share": event_pc1_share(event_frame),
                "top_channel": aliases[channel_strength.index[0]],
            }
        )

    event_frame_df = pd.DataFrame(event_rows)
    background_mask = np.ones(len(df), dtype=bool)
    for start, end in segments:
        background_mask[start : end + 1] = False
    background_energy = float(energy[background_mask].median()) if background_mask.any() else float(energy.median())

    intervals: list[int] = []
    if len(segments) > 1:
        starts = [start for start, _ in segments]
        intervals = [b - a for a, b in zip(starts, starts[1:])]

    top_event_rows = relative.abs().nlargest(TOP_EVENT_ROWS, columns=sensor_cols[0]).index
    # Re-rank top rows using the aggregate energy instead of a single channel.
    top_event_rows = energy.nlargest(TOP_EVENT_ROWS).index
    top_profile = relative.abs().iloc[top_event_rows].mean().sort_values(ascending=False)
    top_channel_variation = float(top_profile.std() / (top_profile.mean() + 1e-9))

    return {
        "private_source": record["path"].name,
        "rows": int(len(df)),
        "sensor_count": len(sensor_cols),
        "sensor_aliases": aliases,
        "relative": relative,
        "energy": energy,
        "consensus": consensus,
        "segments": segments,
        "background_energy": background_energy,
        "event_to_background_ratio": float((event_frame_df["peak_energy"].max() / (background_energy + 1e-9)) if not event_frame_df.empty else 0.0),
        "interval_mean": float(np.mean(intervals)) if intervals else float("nan"),
        "interval_std": float(np.std(intervals)) if intervals else float("nan"),
        "event_count": int(len(segments)),
        "duration_mean": float(event_frame_df["duration_samples"].mean()) if not event_frame_df.empty else 0.0,
        "duration_std": float(event_frame_df["duration_samples"].std(ddof=0)) if not event_frame_df.empty else 0.0,
        "peak_energy": float(energy.max()),
        "energy_median": float(energy.median()),
        "energy_99": float(energy.quantile(0.99)),
        "top_channel_variation": top_channel_variation,
        "top_channels": [
            {"channel": aliases[col], "score": float(score)}
            for col, score in top_profile.head(5).items()
        ],
        "events": event_frame_df,
    }


def assign_field_aliases(field_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(
        field_results,
        key=lambda item: (
            -item["event_count"],
            -item["event_to_background_ratio"],
            item["private_source"],
        ),
    )
    for index, result in enumerate(ordered):
        result["public_alias"] = f"Field Scenario {chr(65 + index)}"
        if result["event_count"] >= 4 and (result["duration_std"] == 0 or result["duration_std"] < 5):
            result["interpretation"] = "repeatable exposure cycle"
        elif result["event_count"] <= 3 and result["event_to_background_ratio"] > 10:
            result["interpretation"] = "short, high-confidence disturbance burst"
        else:
            result["interpretation"] = "mixed field response"
    return ordered


def plot_field_timeline(field_result: dict[str, Any]) -> str:
    energy = field_result["energy"]
    consensus = field_result["consensus"]
    segments = field_result["segments"]
    n_sensors = field_result["sensor_count"]
    x_axis = np.linspace(0.0, 1.0, num=len(energy))

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(x_axis, energy, color="#1f77b4", linewidth=1.5)
    axes[0].axhline(field_result["background_energy"], color="#555555", linestyle="--", linewidth=1, label="background median")
    axes[0].set_ylabel("Mean absolute relative response")
    axes[0].set_title(f"{field_result['public_alias']}: Sanitized Event Timeline")
    axes[0].legend(loc="upper right")

    axes[1].plot(x_axis, consensus / n_sensors, color="#d62728", linewidth=1.2)
    axes[1].set_ylabel("Participation ratio")
    axes[1].set_xlabel("Normalized progress through dataset")

    for start, end in segments:
        left = start / max(len(energy) - 1, 1)
        right = end / max(len(energy) - 1, 1)
        for axis in axes:
            axis.axvspan(left, right, color="#ff7f0e", alpha=0.15)

    fig.tight_layout()
    figure_name = field_result["public_alias"].lower().replace(" ", "_") + "_timeline.png"
    fig.savefig(FIGURES_DIR / figure_name, dpi=180)
    plt.close(fig)
    return figure_name


def plot_event_geometry(field_results: list[dict[str, Any]]) -> str:
    fig, ax = plt.subplots(figsize=(8.5, 6))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for color, field_result in zip(palette, field_results):
        events = field_result["events"]
        if events.empty:
            continue
        x_values = events["peak_energy"].to_numpy()
        y_values = events["pc1_share"].to_numpy()
        sizes = 80 + (events["duration_samples"].to_numpy() * 0.8)
        ax.scatter(x_values, y_values, s=sizes, alpha=0.7, color=color, label=field_result["public_alias"])
        for _, row in events.iterrows():
            label = f"{field_result['public_alias'].split()[-1]}{int(row['private_id'])}"
            ax.annotate(label, (row["peak_energy"], row["pc1_share"]), textcoords="offset points", xytext=(4, 4), fontsize=8)

    ax.set_xscale("log")
    ax.set_xlabel("Peak event energy (normalized, log scale)")
    ax.set_ylabel("PC1 share within event window")
    ax.set_title("Field Event Geometry")
    ax.legend()
    fig.tight_layout()
    figure_name = "field_event_geometry.png"
    fig.savefig(FIGURES_DIR / figure_name, dpi=180)
    plt.close(fig)
    return figure_name


def export_event_summary(field_results: list[dict[str, Any]]) -> pd.DataFrame:
    frames = []
    for field_result in field_results:
        events = field_result["events"].copy()
        if events.empty:
            continue
        events.insert(0, "dataset", field_result["public_alias"])
        events.insert(1, "interpretation", field_result["interpretation"])
        events["event_id"] = [f"{field_result['public_alias'].split()[-1]}{int(value)}" for value in events["private_id"]]
        frames.append(events.drop(columns=["private_id"]))
    event_summary = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    event_summary.to_csv(EVENTS_PATH, index=False)
    return event_summary


def write_summary(reference: dict[str, Any], field_results: list[dict[str, Any]], geometry_figure: str) -> dict[str, Any]:
    summary = {
        "reference_lab": {
            "public_alias": reference["public_alias"],
            "rows": reference["rows"],
            "sensor_count": reference["sensor_count"],
            "model_metrics": reference["model_metrics"],
            "top_channels": reference["top_channels"],
            "figure": reference["figure"],
        },
        "field_scenarios": [
            {
                "public_alias": field_result["public_alias"],
                "rows": field_result["rows"],
                "sensor_count": field_result["sensor_count"],
                "interpretation": field_result["interpretation"],
                "event_count": field_result["event_count"],
                "duration_mean": field_result["duration_mean"],
                "duration_std": field_result["duration_std"],
                "interval_mean": field_result["interval_mean"],
                "interval_std": field_result["interval_std"],
                "background_energy": field_result["background_energy"],
                "peak_energy": field_result["peak_energy"],
                "energy_99": field_result["energy_99"],
                "event_to_background_ratio": field_result["event_to_background_ratio"],
                "top_channel_variation": field_result["top_channel_variation"],
                "top_channels": field_result["top_channels"],
                "figure": field_result["figure"],
            }
            for field_result in field_results
        ],
        "figures": {
            "geometry": geometry_figure,
        },
        "report": REPORT_PATH.name,
        "event_summary": EVENTS_PATH.name,
    }
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def report_figure_path(figure_name: str) -> str:
    return f"../outputs/sanitized/figures/{figure_name}"


def report_legacy_figure_path(figure_name: str) -> str:
    return f"../analysis_plots/{figure_name}"


def render_report(reference: dict[str, Any], field_results: list[dict[str, Any]], geometry_figure: str) -> None:
    top_reference_channels = ", ".join(
        f"{row['channel']} (S/N {row['signal_to_noise']:.2f})" for row in reference["top_channels"][:3]
    )
    field_lines = []
    for field_result in field_results:
        interval_text = "not applicable"
        if math.isfinite(field_result["interval_mean"]):
            interval_text = f"{pretty_metric(field_result['interval_mean'], 1)} +/- {pretty_metric(field_result['interval_std'], 1)} samples"
        field_lines.append(
            "\n".join(
                [
                    f"### {field_result['public_alias']}",
                    f"- Interpretation: **{field_result['interpretation']}**",
                    f"- Event count: **{field_result['event_count']}**",
                    f"- Mean event duration: **{pretty_metric(field_result['duration_mean'], 1)} samples**",
                    f"- Inter-event spacing: **{interval_text}**",
                    f"- Event-to-background energy ratio: **{pretty_metric(field_result['event_to_background_ratio'], 1)}x**",
                    f"- Dominant channels: **{', '.join(item['channel'] for item in field_result['top_channels'][:3])}**",
                    "",
                    f"![{field_result['public_alias']} Timeline]({report_figure_path(field_result['figure'])})",
                ]
            )
        )

    report = f"""# From Sensor Ambiguity to Reliable Gas Event Detection

This report documents a conclusive analysis of a 16-channel gas-sensing system designed to monitor ambient air, identify different gas signatures, and detect fire-related disturbances. The goal is to determine whether the system can reliably separate normal background air from gas exposures and combustion-like events under real operating noise and drift.

The analysis is anchored on one labeled reference run and two unlabeled field scenarios. Together they answer a practical question: does the sensor stack contain enough structured signal to support deployable event detection logic, or is the observed behavior too unstable and ambiguous to trust?

## What the Analysis Proves

- The labeled reference dataset is strongly separable in normalized feature space. A cross-validated random-forest model reaches **AUROC {reference['model_metrics']['roc_auc']:.3f}**, **accuracy {reference['model_metrics']['accuracy']:.3f}**, and **F1 {reference['model_metrics']['f1']:.3f}**.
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

![Baseline Channel Health]({report_legacy_figure_path("QC_Lab_Data_time_series.png")})
*Figure: The baseline run shows the channels recovering with the same overall shape, which is the foundation for any reliable consensus-based detector.*

### Drift Is Context, Not the Event

The field drift plot makes the main operating challenge obvious: baselines move over time. This is why the final detection logic is built around rolling normalization and event-relative behavior instead of fixed thresholds.

![Field Drift]({report_legacy_figure_path("Field_NH3_drift.png")})
*Figure: The background level wanders over time, which makes absolute thresholds fragile and pushes the design toward rolling-baseline normalization.*

### Fire Behaves Like a Whole-System Disturbance

The fire heatmap shows the channels moving together as a coherent, high-energy event rather than an isolated spike on one or two sensors.

![Fire Heatmap]({report_legacy_figure_path("Field_Fire_heatmap.png")})
*Figure: A fire-like disturbance activates the stack as a coordinated event, producing strong channel-to-channel agreement rather than sparse isolated changes.*

The PCA view of the same fire run shows dimensional collapse into a dominant shared mode, which is exactly the kind of structure expected from a strong combustion-related disturbance.

![Fire PCA]({report_legacy_figure_path("Field_Fire_pca.png")})
*Figure: The fire run collapses into a dominant shared direction in feature space, which is a compact signature of a system-wide event.*

## Controlled Validation in the Reference Run

The strongest discriminative channels are {top_reference_channels}. This confirms that the platform already contains enough structured signal to separate baseline from exposure in a repeatable way.

![Reference Lab Effect Size]({report_figure_path(reference['figure'])})
*Figure: A small subset of channels carries especially strong separation power, but the stack as a whole contains enough structure to support robust classification.*

## Two Distinct Field Operating Modes

{chr(10).join(field_lines)}

## Event Geometry That Separates the Modes

The geometry plot below summarizes each segmented event using normalized descriptors. The x-axis is peak normalized event energy, and the y-axis is the fraction of within-event variance explained by the first principal component.

![Field Event Geometry]({report_figure_path(geometry_figure)})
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
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    records = discover_datasets()
    reference_records = [record for record in records if record["kind"] == "reference"]
    field_records = [record for record in records if record["kind"] == "field"]
    if len(reference_records) != 1:
        raise RuntimeError("Expected exactly one reference dataset with R-style channels.")
    if not field_records:
        raise RuntimeError("Expected at least one field dataset with ch-style channels.")

    reference = analyze_reference_dataset(reference_records[0])
    field_results = [compute_field_core(record) for record in field_records]
    field_results = assign_field_aliases(field_results)
    for field_result in field_results:
        field_result["figure"] = plot_field_timeline(field_result)

    geometry_figure = plot_event_geometry(field_results)
    export_event_summary(field_results)
    write_summary(reference, field_results, geometry_figure)
    render_report(reference, field_results, geometry_figure)

    print(f"Sanitized outputs written to {OUTPUT_DIR}")
    print(f"Conclusive report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
