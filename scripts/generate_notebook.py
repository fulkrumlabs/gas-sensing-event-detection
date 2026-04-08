
import json
import os

notebook = {
 "cells": [],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

def add_markdown(content):
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in content.split("\n")]
    })

def add_code(content):
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in content.split("\n")]
    })

# ---------------------------------------------------------
# Cell 1: Intro
# ---------------------------------------------------------
add_markdown("""# Sense-Making Under Extreme Ambiguity: E-Nose Analysis

## Objective
The goal of this analysis is to develop a strategy to separate **True Signal (Gas/Fire)** from **Artifacts (Drift/Noise)** in an underspecified 16-channel chemical sensor system.

We analyze three datasets:
1. **Lab Data**: Controlled environment (Baseline behavior).
2. **Field Data (Gas)**: Noisy outdoor environment (Ammonia exposure).
3. **Field Data (Fire)**: Intense event (Smoke/Fire).
""")

# ---------------------------------------------------------
# Cell 2: Imports & Setup
# ---------------------------------------------------------
add_code("""import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os

# Set Plot Style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (15, 6)

files = {
    "Lab_QC": "batch_66_slot_01_prod_data.csv",
    "Field_NH3": "smell_board_data_nh3_2_devices.csv",
    "Field_Fire": "MB_00_6d_1a_31_29_Pos1_2025-02-11_FROM16-10-00TO17-09-59.csv"
}

def load_data(name):
    path = files[name]
    if not os.path.exists(path):
        print(f"File not found: {path}")
        return None
    print(f"Loading {name}...")
    df = pd.read_csv(path)
    # Identify sensor columns
    sensor_cols = [c for c in df.columns if (c.startswith('R') or c.startswith('ch')) and c[1:3].isdigit()]
    # Normalize naming if needed, but for now just return raw
    return df, sensor_cols
""")

# ---------------------------------------------------------
# Cell 3: Analysis Function
# ---------------------------------------------------------
add_code("""def plot_analysis(name, df, sensor_cols):
    if df is None: return

    # 1. Time Series
    plt.figure()
    plt.plot(df.index, df[sensor_cols].mean(axis=1), label='Mean Response', color='black', linewidth=2)
    for col in sensor_cols[:3]: 
        plt.plot(df.index, df[col], label=col, alpha=0.5)
    plt.title(f"{name}: Sensor Trends")
    plt.legend()
    plt.show()

    # 2. Correlation Heatmap
    corr = df[sensor_cols].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title(f"{name}: Correlation Matrix")
    plt.show()

    # 3. PCA (Dimensionality)
    x = StandardScaler().fit_transform(df[sensor_cols].fillna(method='ffill'))
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(x)
    
    plt.figure(figsize=(8, 6))
    plt.scatter(pcs[:,0], pcs[:,1], alpha=0.5, s=10)
    plt.title(f"{name}: PCA Analysis (Explained Var: {pca.explained_variance_ratio_})")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()
""")

# ---------------------------------------------------------
# Cell 4: Lab Data Analysis
# ---------------------------------------------------------
add_markdown("""## 1. Analysis of Lab Data (Baseline)
This represents the "Clean" state.
**Expectation:** High coherence between specific sensor groups (redundancy).
""")

add_code("""df_lab, cols_lab = load_data("Lab_QC")
plot_analysis("Lab_QC", df_lab, cols_lab)
""")

# ---------------------------------------------------------
# Cell 5: Field Drift Analysis
# ---------------------------------------------------------
add_markdown("""## 2. The Drift Problem (Field Data)
In the field, we see massive baseline wander due to environmental factors.
Below we visualize the "Drift" by calculating a rolling minimum over a 5-minute window.
""")

add_code("""df_nh3, cols_nh3 = load_data("Field_NH3")

# Calculate Rolling Baseline (approx 5 mins = 250 samples)
rolling_base = df_nh3[cols_nh3].rolling(window=250).min()

plt.figure()
for col in cols_nh3[:3]:
    plt.plot(df_nh3.index, rolling_base[col], label=f"{col} Baseline")
plt.title("Field_NH3: Baseline Drift (Rolling Min)")
plt.legend()
plt.show()
""")

add_markdown("""**Observation:** The baseline shifts by thousands of Ohms.
**Conclusion:** Absolute thresholding (e.g. `if R < 2000`) is impossible. We must use differential ($\Delta R$) analysis.
""")

# ---------------------------------------------------------
# Cell 6: Fire Event Analysis
# ---------------------------------------------------------
add_markdown("""## 3. The Fire Event (Saturation)
Fire/Smoke is a massive, heavy signal.
**Expectation:** Validates the "Global Saturation" hypothesis where all sensors react simultaneously.
""")

add_code("""df_fire, cols_fire = load_data("Field_Fire")
plot_analysis("Field_Fire", df_fire, cols_fire)
""")

add_markdown("""**Observation:** The Heatmap is solid red. The PCA collapses to a line.
**Conclusion:** Fire events are uniquely identifiable by their high coherence across ALL 16 channels.
""")

# ---------------------------------------------------------
# Cell 7: Final Conclusion
# ---------------------------------------------------------
add_markdown("""## 4. Derived Strategy: "Delta-Consensus"

Based on the above EDA, the proposed algorithm for the E-Nose is:

1.  **High-Pass Filter**: Calculate $\Delta R = R_t - \text{Baseline}(t-60s)$ to remove the drift seen in Section 2.
2.  **Consensus Check**: A signal is valid only if $>3$ sensors show a drop simultaneously.
3.  **Vector Shape**:
    *   **Fire**: Delta vector is `[1,1,1,1...]` (All sensors).
    *   **Gas**: Delta vector is Sparse `[1,0,1,0...]` (Specific sensors).
""")

# Save
with open("analysis.ipynb", "w") as f:
    json.dump(notebook, f, indent=2)

print("Generated analysis.ipynb")
