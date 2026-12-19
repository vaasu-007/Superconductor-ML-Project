import pandas as pd
import matplotlib.pyplot as plt

# Load model evaluation results
results = pd.read_csv("model_results.csv")

# Display comparison table
print("MACHINE LEARNING MODEL COMPARISON")
print("---------------------------------")
print(results.to_string(index=False))

# Compare R2 scores
plt.figure(figsize=(8, 5))

plt.bar(results["Model"], results["R2 Score"])

plt.title("Comparison of R2 Scores")
plt.xlabel("Machine Learning Algorithms")
plt.ylabel("R2 Score")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.show()

# Compare MAE values
plt.figure(figsize=(8, 5))

plt.bar(results["Model"], results["MAE"])

plt.title("Comparison of Mean Absolute Error")
plt.xlabel("Machine Learning Algorithms")
plt.ylabel("MAE (Kelvin)")

plt.tight_layout()
plt.savefig("mae_comparison.png", dpi=300)
plt.show()

# Identify the best model based on R2
best_model = results.loc[results["R2 Score"].idxmax()]

print("\nBEST PERFORMING MODEL")
print("---------------------")
print("Model:", best_model["Model"])
print("R2 Score:", best_model["R2 Score"])
print("MAE:", best_model["MAE"])
