import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

HERE = Path(__file__).parent

labels = [
    "GMM\n(Tzanetakis &\nCook, 2002)",
    "Random Forest\n(initial —\nthis project)",
    "SVM — GTZAN\ndefault dataset\n(this project)",
    "SVM — GTZAN\nextended dataset\n(this project)",
    "CNN-based\n(Li et al.,\n2024)"
]
scores  = [61, 66, 68, 73, 79]
colors  = ["#888780", "#888780", "#C47B1A", "#C47B1A", "#888780"]
edges   = ["#5F5E5A", "#5F5E5A", "#A86515", "#7A4A10", "#5F5E5A"]
hatches = ["",        "",        "",        "////",    ""]

fig, ax = plt.subplots(figsize=(11, 5.5))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

bars = ax.bar(labels, scores, color=colors, edgecolor=edges,
              linewidth=0.8, width=0.5, hatch=hatches)

for bar, score in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{score}%",
            ha="center", va="bottom",
            fontsize=12, fontweight="bold",
            color="#1A1612")

ax.set_ylim(50, 86)
ax.set_ylabel("Classification accuracy (%)", fontsize=12, labelpad=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x)}%"))

baseline_patch  = mpatches.Patch(color="#888780", label="Published baseline")
svm_default     = mpatches.Patch(facecolor="#C47B1A", label="This project — default dataset")
svm_extended    = mpatches.Patch(facecolor="#C47B1A", hatch="////",
                                  edgecolor="#7A4A10", label="This project — extended dataset")
ax.legend(handles=[baseline_patch, svm_default, svm_extended],
          loc="lower right", fontsize=10, framealpha=0.9)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#D8D2C8")
ax.spines["bottom"].set_color("#D8D2C8")
ax.tick_params(colors="#7A6E60", labelsize=10)

ax.set_title("GTZAN Genre Classification — Accuracy Comparison",
             fontsize=13, pad=14, color="#1A1612")

plt.tight_layout()
out = HERE / "gtzan_accuracy_comparison.png"
plt.savefig(out, dpi=300, bbox_inches="tight")
print(f"Saved to {out}")
plt.show()