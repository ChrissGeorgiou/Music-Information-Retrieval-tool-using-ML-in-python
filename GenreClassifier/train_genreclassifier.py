import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.preprocessing import StandardScaler
from pathlib import Path

HERE   = Path(__file__).parent
GRAPHS = HERE / "graphs"
PKLS   = HERE / "pklfiles"
GRAPHS.mkdir(exist_ok=True)
PKLS.mkdir(exist_ok=True)

df = pd.read_csv(HERE / 'features.csv')

X = df.drop('genre', axis=1)
y = df['genre']
GENRES = sorted(y.unique().tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print(f"Training samples: {len(X_train)}")
print(f"Test samples:     {len(X_test)}")

rf = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
print("\nTraining classifier...")
rf.fit(X_train, y_train)

y_pred   = rf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.2%}")
print("\nDetailed results:")
print(classification_report(y_test, y_pred, target_names=GENRES))

# ── Confusion matrix ─────────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred, labels=rf.classes_)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=rf.classes_, yticklabels=rf.classes_,
            cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('Actual Genre')
plt.xlabel('Predicted Genre')
plt.tight_layout()
plt.savefig(GRAPHS / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("Confusion matrix saved to graphs/confusion_matrix.png")

# ── Classification report heatmap ────────────────────────────────────────────
report = classification_report(y_test, y_pred, target_names=GENRES, output_dict=True)
df_report = pd.DataFrame(report).T

# Keep per-class rows + summary rows in order
row_order = GENRES + ["accuracy", "macro avg", "weighted avg"]
df_report = df_report.reindex([r for r in row_order if r in df_report.index])

# Accuracy row — leave precision and recall as NaN (they don't apply)
# just fix the support to match the total test samples
if "accuracy" in df_report.index:
    total_support = df_report.loc["macro avg", "support"] if "macro avg" in df_report.index else len(y_test)
    df_report.loc["accuracy", "support"]   = total_support
    df_report.loc["accuracy", "precision"] = float("nan")
    df_report.loc["accuracy", "recall"]    = float("nan")

df_report = df_report[["precision", "recall", "f1-score", "support"]]
df_report.columns = ["Precision", "Recall", "F1-Score", "Support"]

# Normalise support to 0-1 range for heatmap colouring only
support_raw   = df_report["Support"].copy()
support_norm  = (support_raw - support_raw.min()) / (support_raw.max() - support_raw.min() + 1e-9)
df_heatmap    = df_report[["Precision", "Recall", "F1-Score"]].copy()
df_heatmap["Support (norm)"] = support_norm

# Annotation matrix — show real values
annot = df_report.copy().astype(str)
for col in ["Precision", "Recall", "F1-Score"]:
    annot[col] = df_report[col].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
annot["Support"] = support_raw.map(lambda x: str(int(x)))

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(df_heatmap, annot=annot, fmt="",
            cmap="YlOrBr", vmin=0.0, vmax=1.0,
            linewidths=0.5, linecolor="#D8D2C8",
            ax=ax)

# Horizontal separator line before summary rows
n_genres = len(GENRES)
ax.axhline(n_genres, color="#888780", linewidth=1.5, linestyle="--")

ax.set_title("Per-Class Classification Results — Precision, Recall, F1-Score, Support",
             fontsize=12, pad=12)
ax.set_ylabel("")
ax.xaxis.set_label_position("top")
ax.xaxis.tick_top()
ax.set_xticklabels(["Precision", "Recall", "F1-Score", "Support"], fontsize=11)
plt.tight_layout()
plt.savefig(GRAPHS / 'classification_report_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print("Classification report heatmap saved to graphs/classification_report_heatmap.png")

# ── Save model and scaler ────────────────────────────────────────────────────
joblib.dump(rf,     PKLS / 'genre_classifier.pkl')
joblib.dump(scaler, PKLS / 'scaler.pkl')
print("Model saved to pklfiles/genre_classifier.pkl")
print("Scaler saved to pklfiles/scaler.pkl")