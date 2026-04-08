# Sense-Making Report: E-Nose Signal Analysis
## Under Conditions of Extreme Ambiguity

### 1. Objective & Purpose
This report details the technical reasoning used to separate **True Signal** from **Environmental Artifacts** in an underspecified 16-channel chemical sensor system. The goal is to demonstrate "Sense-Making" by identifying patterns, repeatability, and cross-channel relationships purely from the raw data.

---

### 2. Lab Baseline: Redundancy and Health
Establishing the "Clean" state behavior provides the foundation for identifying anomalies.

![Lab Time Series](../analysis_plots/QC_Lab_Data_time_series.png)

**Observations:**
- **Coherence**: All 16 sensors exhibit high structural similarity, following the same recovery curves.
- **Redundancy**: In a healthy state, any single sensor's deviation can be validated against its 15 neighbors.
- **Noise Floor**: The random fluctuation in resistance is <1%, setting a clear threshold for what constitutes a "real" signal vs. electronic jitter.

---

### 3. The Drift Problem: Context Over Thresholds
Field data reveals massive baseline instability that makes fixed alerts impossible.

![NH3 Drift](../analysis_plots/Field_NH3_drift.png)

**Observations:**
- **Wander**: The baseline shifts by ~3000Ω over several hours.
- **Sense-Making**: Looking at the *absolute* value of $R$ is misleading. We must observe the **relative rate of change** $(\Delta R/R)$ against a local rolling baseline.
- **Conclusion**: Artifacts (drift) are slow and continuous; real signals are sudden and transient.

---

### 4. Dominant Behaviors & Repeatability (Field NH3)
Analyzing the `smell_board_data_nh3` reveals structural patterns that suggest real environmental events rather than artifacts.

- **Event Detection**: Using a 20% $(\Delta R/R)$ drop threshold, we detect **5 distinct clusters** of signal activity.
- **Repeatability**: The signal is not a "one-off" glitch. It recurs with similar magnitude and duration, indicating a systematic response to an external stimulus (Ammonia).
- **Lead-Lag Relationships**: Analysis identifies **`ch5`** as a consistent "Lead Indicator." During onset, `ch5` frequently registers the drop fractionally sooner or deeper than other channels. 
- **Insight**: This cross-channel lead indicates that `ch5` might be physically positioned or chemically tuned to be more sensitive, providing a "early warning" feature for the detection logic.

---

### 5. High-Energy Events: Fire & Dimensional Collapse
Fire events represent a unique extreme in sense-making.

![Fire Heatmap](../analysis_plots/Field_Fire_heatmap.png)

**Observations:**
- **Global Saturation**: Unlike specific gas leaks, Fire causes a simultaneous 100% correlation across all 16 channels.
- **Dimensional Collapse**: PCA analysis (below) shows the data points collapsing into a near-perfect linear trend.
- **Uncertainty Resolution**: When all 16 channels move in total lockstep, the probability of it being a local "artifact" drops to near zero.

![Fire PCA](../analysis_plots/Field_Fire_pca.png)

---

### 6. Confidence and Uncertainty Metrics
How do we know a "Sense Event" is real under uncertainty?

| Evidence Type | Effect on Confidence | Rationale |
| :--- | :--- | :--- |
| **High Coherence** | Increases | Probability of 16 independent sensors glitching simultaneously is negligible. |
| **Recovery Profile** | Increases | Real chemical signals show a slow "exponential recovery" as air clears, unlike digital spikes. |
| **`ch5` Lead** | Increases | Repeatable lead behavior indicates a physical stimulus propagation. |
| **Isolated Spikes** | Decreases | Single-channel drops without neighbor correlation are likely electronic noise. |
| **Slow Wander** | Decreases | Multi-hour baseline shifts are classified as environmental drift (thermal/humidity). |

---

### 7. Proposed "Delta-Consensus" Strategy
Final logic to be implemented on-device:
1. **Remove Drift**: Continuous calculation of $R(t) / \text{RollingBaseline}(t-5min)$.
2. **Consensus Trigger**: Event valid only if $>4$ channels cross a 10% drop threshold.
3. **Event Classification**:
    - **Gas**: High variance between channels (some react, some don't).
    - **Fire**: Low variance (all channels react identically).
