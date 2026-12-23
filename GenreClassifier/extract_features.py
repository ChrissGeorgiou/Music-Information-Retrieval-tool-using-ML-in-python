import os
import librosa
import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import Pool, cpu_count

HERE         = Path(__file__).parent
DATASET_PATH = HERE / "genredataset" / "Data" / "genres_original"


def extract_features(file_path):
    """Extract audio features from a WAV file using librosa."""
    try:
        # Load audio file — 30 seconds at 22050 Hz
        y, sr = librosa.load(file_path, duration=30)

        features = {}

        # MFCCs — 13 coefficients capturing timbre
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        for i in range(13):
            features[f'mfcc{i+1}_mean'] = np.mean(mfccs[i])
            features[f'mfcc{i+1}_std'] = np.std(mfccs[i])

        # Chroma — harmonic content across 12 pitch classes
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features['chroma_mean'] = np.mean(chroma)
        features['chroma_std'] = np.std(chroma)

        # Spectral centroid — brightness of sound
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        features['spectral_centroid_mean'] = np.mean(spectral_centroid)
        features['spectral_centroid_std'] = np.std(spectral_centroid)

        # Spectral rolloff — frequency distribution
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        features['spectral_rolloff_std'] = np.std(spectral_rolloff)

        # Spectral bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
        features['spectral_bandwidth_std'] = np.std(spectral_bandwidth)

        # Spectral contrast
        spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        features['spectral_contrast_mean'] = np.mean(spectral_contrast)
        features['spectral_contrast_std'] = np.std(spectral_contrast)

        # Zero crossing rate — noisiness
        zcr = librosa.feature.zero_crossing_rate(y)
        features['zcr_mean'] = np.mean(zcr)
        features['zcr_std'] = np.std(zcr)

        # Tempo — beats per minute
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        features['tempo'] = float(tempo)

        return features

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


def build_dataset():
    """Loop through all GTZAN genres and extract features from every file."""
    all_features = []

    genres = os.listdir(DATASET_PATH)
    print(f"Found genres: {genres}")

    for genre in genres:
        genre_path = DATASET_PATH / genre
        if not genre_path.is_dir():
            continue

        files = os.listdir(genre_path)
        print(f"Processing {genre} — {len(files)} files")

        for file in files:
            if not file.endswith('.wav'):
                continue

            file_path = genre_path / file
            features = extract_features(file_path)

            if features is not None:
                features['genre'] = genre
                all_features.append(features)

    df = pd.DataFrame(all_features)
    df.to_csv(HERE / 'features.csv', index=False)
    print(f"\nDone! Extracted features from {len(df)} files.")
    print(f"Saved to features.csv")
    return df


if __name__ == "__main__":
    build_dataset()