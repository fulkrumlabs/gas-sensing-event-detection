
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set up output directory for plots
output_dir = "analysis_plots"
os.makedirs(output_dir, exist_ok=True)

# File paths
files = {
    "QC_Lab_Data": "data/batch_66_slot_01_prod_data.csv",
    "Field_NH3": "data/smell_board_data_nh3_2_devices.csv",
    "Field_Fire": "data/MB_00_6d_1a_31_29_Pos1_2025-02-11_FROM16-10-00TO17-09-59.csv"
}

def analyze_file(name, filepath):
    print(f"\n{'='*20} Analyzing: {name} {'='*20}")
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return

    # Basic Info
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Identify Sensor Channels (usually R1-R16 or ch1-ch16)
    sensor_cols = [c for c in df.columns if c.startswith('R') and c[1:].isdigit()]
    if not sensor_cols:
        sensor_cols = [c for c in df.columns if c.startswith('ch') and c[2:].isdigit()]
    
    print(f"Identified Sensor Channels: {len(sensor_cols)} channels")
    
    # Statistical Summary of Sensors
    if sensor_cols:
        desc = df[sensor_cols].describe().T[['mean', 'std', 'min', 'max']]
        print("\nSensor Statistics (First 5):")
        print(desc.head())
        
        # Correlation Analysis (Do channels move together?)
        corr = df[sensor_cols].corr()
        high_corr_pairs = (corr.abs() > 0.9).sum().sum() - len(sensor_cols)
        print(f"\nHigh Correlation Pairs (>0.9): {high_corr_pairs // 2} pairs")

        # Plotting Time Series
        plt.figure(figsize=(15, 6))
        # Plot mean of all sensors to see overlapping trend
        plt.plot(df.index, df[sensor_cols].mean(axis=1), label='Mean of All Channels', color='black', linewidth=2)
        # Plot a few individual sensors to see variance
        for col in sensor_cols[:3]: # First 3
            plt.plot(df.index, df[col], label=col, alpha=0.6)
        
        plt.title(f"{name} - Sensor Trends")
        plt.xlabel("Sample Index")
        plt.ylabel("Resistance/Value")
        plt.legend()
        plt.grid(True)
        plot_path = f"{output_dir}/{name}_time_series.png"
        plt.savefig(plot_path)
        print(f"Saved time-series plot to: {plot_path}")
        plt.close()

        # Boxplot to see distribution/noise levels
        plt.figure(figsize=(15, 6))
        df[sensor_cols].boxplot()
        plt.title(f"{name} - Sensor Distributions")
        plt.xticks(rotation=45)
        plt.grid(True)
        plot_path = f"{output_dir}/{name}_boxplot.png"
        plt.savefig(plot_path)
        print(f"Saved boxplot to: {plot_path}")
        plt.close()

        # Correlation Heatmap
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr, annot=False, cmap='coolwarm', vmin=-1, vmax=1)
        plt.title(f"{name} - Sensor Correlation Matrix")
        plot_path = f"{output_dir}/{name}_heatmap.png"
        plt.savefig(plot_path)
        print(f"Saved heatmap to: {plot_path}")
        plt.close()

        # ---------------------------
        # NEW: Deeper EDA (PCA)
        # ---------------------------
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        
        # Standardize Data (Mean=0, Var=1)
        x = df[sensor_cols].values
        x = StandardScaler().fit_transform(x)
        
        pca = PCA(n_components=2)
        principalComponents = pca.fit_transform(x)
        
        plt.figure(figsize=(10, 8))
        plt.scatter(principalComponents[:, 0], principalComponents[:, 1], alpha=0.5, s=10)
        plt.title(f"{name} - PCA (First 2 Components)\nExplained Variance: {pca.explained_variance_ratio_}")
        plt.xlabel('Principal Component 1')
        plt.ylabel('Principal Component 2')
        plt.grid(True)
        plot_path = f"{output_dir}/{name}_pca.png"
        plt.savefig(plot_path)
        print(f"Saved PCA plot to: {plot_path}")
        plt.close()

        # ---------------------------
        # NEW: Drift Analysis (Rolling Mean)
        # ---------------------------
        # Calculate rolling min/mean (sliding window ~5 mins approx depending on sampling rate)
        # Sampling is 1.2s or 2s. 5 mins = ~150-250 samples. Let's use window=200
        window = 200
        rolling_base = df[sensor_cols].rolling(window=window).min()
        
        plt.figure(figsize=(15, 6))
        for col in sensor_cols[:3]: # First 3
            plt.plot(df.index, rolling_base[col], label=f"{col} Baseline", linestyle='--')
        
        plt.title(f"{name} - Baseline Drift (Rolling Min, w={window})")
        plt.legend()
        plt.grid(True)
        plot_path = f"{output_dir}/{name}_drift.png"
        plt.savefig(plot_path)
        print(f"Saved Drift plot to: {plot_path}")
        plt.close()


    else:
        print("No sensor columns (R# or ch#) found!")

for name, path in files.items():
    if os.path.exists(path):
        analyze_file(name, path)
    else:
        print(f"File not found: {path}")
