import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import seaborn as sns
import joblib
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

HERE   = Path(__file__).parent
GRAPHS = HERE / "graphs"
GRAPHS.mkdir(exist_ok=True)


def plot_features(file_path):
    file_path = Path(file_path)
    y, sr     = librosa.load(file_path, duration=30)
    filename  = file_path.name

    fig, axes = plt.subplots(7, 1, figsize=(12, 18))
    fig.suptitle(f'Audio Feature Visualisation — {filename}', fontsize=14, y=0.995)

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    librosa.display.specshow(mfccs, x_axis='time', sr=sr, ax=axes[0])
    axes[0].set_title('MFCCs (13 coefficients)')
    axes[0].set_ylabel('MFCC coefficient')

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    librosa.display.specshow(chroma, x_axis='time', y_axis='chroma', sr=sr, ax=axes[1])
    axes[1].set_title('Chroma features')

    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    frames = range(len(spectral_centroid))
    t      = librosa.frames_to_time(frames, sr=sr)
    axes[2].plot(t, spectral_centroid, color='steelblue')
    axes[2].set_title('Spectral centroid')
    axes[2].set_ylabel('Hz')
    axes[2].set_xlabel('Time (s)')

    zcr = librosa.feature.zero_crossing_rate(y)[0]
    axes[3].plot(t[:len(zcr)], zcr, color='darkgreen')
    axes[3].set_title('Zero-crossing rate')
    axes[3].set_ylabel('Rate')
    axes[3].set_xlabel('Time (s)')

    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    axes[4].plot(t[:len(spectral_bandwidth)], spectral_bandwidth, color='darkorange')
    axes[4].set_title('Spectral bandwidth')
    axes[4].set_ylabel('Hz')
    axes[4].set_xlabel('Time (s)')

    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    librosa.display.specshow(spectral_contrast, x_axis='time', sr=sr, ax=axes[5])
    axes[5].set_title('Spectral contrast')
    axes[5].set_ylabel('Frequency bands')

    S    = librosa.feature.melspectrogram(y=y, sr=sr)
    S_db = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_db, x_axis='time', y_axis='mel', sr=sr, ax=axes[6])
    axes[6].set_title('Mel spectrogram')
    axes[6].set_ylabel('Frequency (mel scale)')
    axes[6].set_xlabel('Time (s)')

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.subplots_adjust(hspace=0.5)
    out = GRAPHS / 'feature_plots.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved to graphs/feature_plots.png")
    return out


def plot_pca():
    csv_path = HERE / "features.csv"
    if not csv_path.exists():
        print("features.csv not found — run extract_features.py first.")
        return

    df     = pd.read_csv(csv_path)
    X      = df.drop("genre", axis=1).values
    labels = df["genre"].values
    genres = sorted(df["genre"].unique())

    X_scaled = StandardScaler().fit_transform(X)
    pca      = PCA(n_components=2, random_state=42)
    X_pca    = pca.fit_transform(X_scaled)
    var1     = pca.explained_variance_ratio_[0] * 100
    var2     = pca.explained_variance_ratio_[1] * 100

    sample_idx = []
    for genre in genres:
        idx = np.where(labels == genre)[0]
        sample_idx.extend(np.random.RandomState(42).choice(idx, min(100, len(idx)), replace=False))
    sample_idx = np.array(sample_idx)
    X_pca_s    = X_pca[sample_idx]
    labels_s   = labels[sample_idx]

    colours    = ["#C47B1A","#1A7A5E","#2A5F9E","#C04040","#7A3E9D",
                  "#2E8B57","#D4891F","#5F9EA0","#8B4513","#4682B4"]
    colour_map = {g: colours[i % len(colours)] for i, g in enumerate(genres)}

    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F9F7F3")
    for genre in genres:
        mask = labels_s == genre
        ax.scatter(X_pca_s[mask, 0], X_pca_s[mask, 1],
                   c=colour_map[genre], label=genre.capitalize(),
                   alpha=0.75, s=55, edgecolors="white", linewidths=0.4)

    ax.set_xlabel(f"Principal Component 1 ({var1:.1f}% variance)", fontsize=11)
    ax.set_ylabel(f"Principal Component 2 ({var2:.1f}% variance)", fontsize=11)
    ax.set_title("PCA Visualisation — 39-Feature Genre Representation", fontsize=13, pad=12)
    ax.legend(title="Genre", loc="upper right", fontsize=9, title_fontsize=10,
              framealpha=0.9, markerscale=1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D8D2C8")
    ax.spines["bottom"].set_color("#D8D2C8")
    plt.tight_layout()
    out = GRAPHS / "pca_scatter.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved to graphs/pca_scatter.png")


def plot_tsne():
    csv_path = HERE / "features.csv"
    if not csv_path.exists():
        print("features.csv not found — run extract_features.py first.")
        return

    df     = pd.read_csv(csv_path)
    X      = df.drop("genre", axis=1).values
    labels = df["genre"].values
    genres = sorted(df["genre"].unique())

    sample_idx = []
    for genre in genres:
        idx = np.where(labels == genre)[0]
        sample_idx.extend(
            np.random.RandomState(42).choice(idx, min(150, len(idx)), replace=False))
    sample_idx = np.array(sample_idx)
    X_s        = X[sample_idx]
    labels_s   = labels[sample_idx]

    print("Running t-SNE — this may take a minute...")
    X_scaled = StandardScaler().fit_transform(X_s)
    X_tsne   = TSNE(n_components=2, perplexity=40, random_state=42,
                    max_iter=1000, learning_rate="auto", init="pca").fit_transform(X_scaled)

    colours    = ["#C47B1A","#1A7A5E","#2A5F9E","#C04040","#7A3E9D",
                  "#2E8B57","#D4891F","#5F9EA0","#8B4513","#4682B4"]
    colour_map = {g: colours[i % len(colours)] for i, g in enumerate(genres)}

    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F9F7F3")
    for genre in genres:
        mask = labels_s == genre
        ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                   c=colour_map[genre], label=genre.capitalize(),
                   alpha=0.8, s=55, edgecolors="white", linewidths=0.4)

    ax.set_xlabel("t-SNE Dimension 1", fontsize=11)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=11)
    ax.set_title("t-SNE Visualisation — 39-Feature Genre Representation", fontsize=13, pad=12)
    ax.legend(title="Genre", loc="upper right", fontsize=9, title_fontsize=10,
              framealpha=0.9, markerscale=1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D8D2C8")
    ax.spines["bottom"].set_color("#D8D2C8")
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    out = GRAPHS / "tsne_scatter.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved to graphs/tsne_scatter.png")


def plot_feature_importance():
    model_path  = HERE / "pklfiles" / "genre_classifier.pkl"
    scaler_path = HERE / "pklfiles" / "scaler.pkl"
    csv_path    = HERE / "features.csv"

    if not all([model_path.exists(), scaler_path.exists(), csv_path.exists()]):
        print("Missing model, scaler or features.csv — skipping feature importance.")
        return

    rf     = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    df     = pd.read_csv(csv_path)
    X      = df.drop("genre", axis=1)
    y      = df["genre"]
    fnames = list(X.columns)

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2,
                                             random_state=42, stratify=y)
    X_test_s = scaler.transform(X_test)

    print("Computing permutation importance — this may take a minute...")
    result = permutation_importance(rf, X_test_s, y_test,
                                    n_repeats=10, random_state=42, n_jobs=-1)

    groups = {
        "MFCCs\n(timbral texture)":         [f for f in fnames if f.startswith("mfcc")],
        "Chroma\n(harmonic content)":        [f for f in fnames if f.startswith("chroma")],
        "Spectral centroid\n(brightness)":   [f for f in fnames if f.startswith("spectral_centroid")],
        "Spectral rolloff\n(energy dist.)":  [f for f in fnames if f.startswith("spectral_rolloff")],
        "Spectral bandwidth\n(freq. range)": [f for f in fnames if f.startswith("spectral_bandwidth")],
        "Spectral contrast\n(dyn. range)":   [f for f in fnames if f.startswith("spectral_contrast")],
        "Zero-crossing rate\n(noisiness)":   [f for f in fnames if f.startswith("zcr")],
        "Tempo":                             [f for f in fnames if f == "tempo"],
    }

    group_importance, group_std = {}, {}
    for label, feats in groups.items():
        idxs = [fnames.index(f) for f in feats if f in fnames]
        if idxs:
            group_importance[label] = result.importances_mean[idxs].mean()
            group_std[label]        = result.importances_std[idxs].mean()

    sorted_items  = sorted(group_importance.items(), key=lambda x: x[1], reverse=True)
    labels_sorted = [x[0] for x in sorted_items]
    vals_sorted   = [group_importance[x[0]] for x in sorted_items]
    stds_sorted   = [group_std[x[0]] for x in sorted_items]
    bar_colours   = ["#C47B1A" if i == 0 else "#1A7A5E" if i == 1 else "#888780"
                     for i in range(len(labels_sorted))]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F9F7F3")
    ax.barh(labels_sorted[::-1], vals_sorted[::-1],
            xerr=stds_sorted[::-1], color=bar_colours[::-1],
            edgecolor="white", linewidth=0.5,
            error_kw={"elinewidth": 1, "ecolor": "#AAAAAA", "capsize": 3})
    ax.set_xlabel("Mean permutation importance (accuracy drop)", fontsize=11)
    ax.set_title("Feature Group Importance — SVM Genre Classifier", fontsize=13, pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D8D2C8")
    ax.spines["bottom"].set_color("#D8D2C8")
    plt.tight_layout()
    out = GRAPHS / "feature_importance.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved to graphs/feature_importance.png")


def plot_genre_similarity_heatmap():
    csv_path = HERE / "features.csv"
    if not csv_path.exists():
        print("features.csv not found.")
        return

    df     = pd.read_csv(csv_path)
    X      = df.drop("genre", axis=1).values
    labels = df["genre"].values
    genres = sorted(df["genre"].unique())

    X_scaled = StandardScaler().fit_transform(X)

    sample_idx = []
    for genre in genres:
        idx = np.where(labels == genre)[0]
        sample_idx.extend(
            np.random.RandomState(42).choice(idx, min(80, len(idx)), replace=False))
    sample_idx = np.array(sample_idx)
    X_s        = X_scaled[sample_idx]
    labels_s   = labels[sample_idx]

    sim_matrix = np.zeros((len(genres), len(genres)))
    for i, g1 in enumerate(genres):
        for j, g2 in enumerate(genres):
            mask1 = labels_s == g1
            mask2 = labels_s == g2
            X1, X2 = X_s[mask1], X_s[mask2]
            sims = [max(0.0, 100 - np.linalg.norm(v1 - v2) * 10)
                    for v1 in X1 for v2 in X2]
            sim_matrix[i, j] = np.mean(sims) if sims else 0

    df_sim = pd.DataFrame(sim_matrix,
                          index=[g.capitalize() for g in genres],
                          columns=[g.capitalize() for g in genres])

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df_sim, annot=True, fmt=".1f", cmap="YlOrBr",
                vmin=0, vmax=100,
                linewidths=0.5, linecolor="#D8D2C8",
                ax=ax, annot_kws={"size": 9})
    ax.set_title("Average Track Similarity (%) Between Genre Pairs", fontsize=13, pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()
    out = GRAPHS / "genre_similarity_heatmap.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved to graphs/genre_similarity_heatmap.png")


def plot_key_distribution():
    keys_path = HERE / "keys.csv"
    if not keys_path.exists():
        print("keys.csv not found — run scan_keys.py first.")
        return

    df = pd.read_csv(keys_path)
    if "key" not in df.columns:
        print("keys.csv missing 'key' column.")
        return

    df         = df[df["key"] != "?"]
    key_counts = df["key"].value_counts().head(20)
    colours    = ["#C47B1A" if "maj" in k else "#1A7A5E" for k in key_counts.index]

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F9F7F3")
    ax.bar(key_counts.index, key_counts.values,
           color=colours, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Key", fontsize=11)
    ax.set_ylabel("Number of tracks", fontsize=11)
    ax.set_title("Key Distribution Across Expanded GTZAN Dataset", fontsize=13, pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=10)
    maj_patch = mpatches.Patch(color="#C47B1A", label="Major")
    min_patch = mpatches.Patch(color="#1A7A5E", label="Minor")
    ax.legend(handles=[maj_patch, min_patch], fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D8D2C8")
    ax.spines["bottom"].set_color("#D8D2C8")
    plt.tight_layout()
    out = GRAPHS / "key_distribution.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved to graphs/key_distribution.png")


if __name__ == "__main__":
    file_path = HERE / "genredataset" / "Data" / "genres_original" / "jazz" / "jazz.00005.wav"
    plot_features(file_path)
    plot_pca()
    plot_tsne()
    plot_feature_importance()
    plot_genre_similarity_heatmap()
    plot_key_distribution()