import numpy as np
import pandas as pd
import librosa
import joblib
import lime
import lime.lime_tabular
import subprocess
import io
from pathlib import Path


HERE   = Path(__file__).parent
PKLDIR = HERE / "pklfiles"

# Load the trained model and scaler
rf     = joblib.load(PKLDIR / 'genre_classifier.pkl')
scaler = joblib.load(PKLDIR / 'scaler.pkl')

# Load feature names from our training data
df = pd.read_csv(HERE / 'features.csv')
feature_names = [col for col in df.columns if col != 'genre']
GENRES = sorted(rf.classes_.tolist())

# Musical descriptions for each feature
feature_descriptions = {
    'mfcc': 'timbral texture',
    'chroma': 'harmonic content',
    'spectral_centroid': 'brightness',
    'spectral_rolloff': 'frequency distribution',
    'zcr': 'noisiness',
    'tempo': 'speed and rhythm',
    'spectral_bandwidth': 'frequency range',
    'spectral_contrast': 'dynamic range'
}


def extract_features_single(file_path):
    # get duration via ffprobe
    result = subprocess.run([
        'ffprobe', '-v', 'quiet',
        '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        str(file_path)
    ], capture_output=True, text=True)

    duration = float(result.stdout.strip())
    offset = max(0, duration / 2 - 15)

    # pipe ffmpeg output directly into librosa — nothing saved to disk
    ffmpeg = subprocess.run([
        'ffmpeg', '-v', 'quiet',
        '-i', str(file_path),
        '-ss', str(offset), '-t', '30',
        '-ar', '22050', '-ac', '1',
        '-acodec', 'pcm_s16le',
        '-f', 'wav', 'pipe:1'
    ], capture_output=True)

    y, sr = librosa.load(io.BytesIO(ffmpeg.stdout), sr=None, mono=False)

    features = {}

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    for i in range(13):
        features[f'mfcc{i+1}_mean'] = np.mean(mfccs[i])
        features[f'mfcc{i+1}_std'] = np.std(mfccs[i])

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features['chroma_mean'] = np.mean(chroma)
    features['chroma_std'] = np.std(chroma)

    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features['spectral_centroid_mean'] = np.mean(spectral_centroid)
    features['spectral_centroid_std'] = np.std(spectral_centroid)

    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
    features['spectral_rolloff_std'] = np.std(spectral_rolloff)

    zcr = librosa.feature.zero_crossing_rate(y)
    features['zcr_mean'] = np.mean(zcr)
    features['zcr_std'] = np.std(zcr)

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    features['tempo'] = float(tempo)

    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
    features['spectral_bandwidth_std'] = np.std(spectral_bandwidth)

    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    features['spectral_contrast_mean'] = np.mean(spectral_contrast)
    features['spectral_contrast_std'] = np.std(spectral_contrast)

    return np.array([features[f] for f in feature_names])


def get_musical_explanation(explanation, predicted_genre, label_idx):
    exp_list = explanation.as_list(label=label_idx)
    top_features = sorted(exp_list, key=lambda x: abs(x[1]), reverse=True)[:6]

    reasons = []
    seen = set()
    for feature_condition, weight in top_features:
        for key, description in feature_descriptions.items():
            if key in feature_condition.lower():
                direction = "high" if weight > 0 else "low"
                reason = f"{direction} {description}"
                if reason not in seen:
                    seen.add(reason)
                    reasons.append(reason)
                break

    if reasons:
        return f"This track was classified as {predicted_genre.capitalize()} due to its {', '.join(reasons)}."
    return f"This track was classified as {predicted_genre.capitalize()}."


def explain_prediction(file_path):
    print(f"Analysing: {file_path}")

    features = extract_features_single(file_path)
    features_scaled = scaler.transform(features.reshape(1, -1))

    predicted_genre = rf.predict(features_scaled)[0]
    probabilities = rf.predict_proba(features_scaled)[0]
    confidence = max(probabilities) * 100

    print(f"\nPredicted genre: {predicted_genre.capitalize()}")
    print(f"Confidence: {confidence:.1f}%")

    X_train = scaler.transform(df.drop('genre', axis=1).values)
    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        class_names=rf.classes_,
        mode='classification'
    )

    explanation = explainer.explain_instance(
        features_scaled[0],
        rf.predict_proba,
        num_features=10,
        top_labels=1
    )

    predicted_label_idx = list(rf.classes_).index(predicted_genre)
    musical_explanation = get_musical_explanation(explanation, predicted_genre, predicted_label_idx)
    print(f"\nExplanation: {musical_explanation}")

    return predicted_genre, confidence, musical_explanation


if __name__ == "__main__":
    test_file = str(HERE / "genredataset" / "Data" / "genres_original" / "pop" / "pop_Whitechapel_-_Nothing_is_Coming_for_Any_of_Us_Official_Video.wav")
    explain_prediction(test_file)