
# ==========================================
# SUPERCONDUCTOR ML PROJECT
# STEP 3: EXPLORATORY DATA ANALYSIS
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("train.csv")

sns.set_theme(style="whitegrid")


# GRAPH 1: Distribution of Critical Temperature

plt.figure(figsize=(10, 5))

sns.histplot(
    df["critical_temp"],
    bins=50,
    kde=True
)

plt.title("Distribution of Critical Temperature")
plt.xlabel("Critical Temperature (K)")
plt.ylabel("Number of Materials")

plt.tight_layout()
plt.savefig("critical_temperature_distribution.png")
plt.show()


# GRAPH 2: Boxplot of Critical Temperature

plt.figure(figsize=(10, 4))

sns.boxplot(x=df["critical_temp"])

plt.title("Boxplot of Critical Temperature")
plt.xlabel("Critical Temperature (K)")

plt.tight_layout()
plt.savefig("critical_temperature_boxplot.png")
plt.show()


# GRAPH 3: Correlation Heatmap

selected_features = [
    "mean_atomic_mass",
    "mean_atomic_radius",
    "mean_Density",
    "mean_ElectronAffinity",
    "mean_FusionHeat",
    "mean_ThermalConductivity",
    "mean_Valence",
    "critical_temp"
]

correlation = df[selected_features].corr()

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Between Material Properties and Critical Temperature")

plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()


# GRAPH 4: Atomic Mass vs Critical Temperature

plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="mean_atomic_mass",
    y="critical_temp",
    alpha=0.4
)

plt.title("Mean Atomic Mass vs Critical Temperature")
plt.xlabel("Mean Atomic Mass")
plt.ylabel("Critical Temperature (K)")

plt.tight_layout()
plt.savefig("atomic_mass_vs_temperature.png")
plt.show()


print("EDA completed successfully!")
