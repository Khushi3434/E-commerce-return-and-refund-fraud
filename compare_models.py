
import matplotlib.pyplot as plt
import numpy as np

# Evaluation metrics collected from your result files
metrics = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]

baseline_scores = [0.9995, 1.0000, 0.9983, 0.9991, 1.0000]
ablation_scores = [0.9951, 1.0000, 0.9831, 0.9915, 0.9999]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(x - width / 2, baseline_scores, width, label="Baseline Model")
ax.bar(x + width / 2, ablation_scores, width, label="Ablation Model")

ax.set_ylabel("Score")
ax.set_title("Baseline vs. Ablation Model Performance")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0.95, 1.005)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.show()

print("Saved visualization as model_comparison.png")
