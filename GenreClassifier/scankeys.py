"""
scan_keys.py — Pre-compute tempo and key for every track in the GTZAN dataset.
Run this ONCE from any location. Saves keys.json to GenreClassifier/.

Usage:
    python scan_keys.py
"""

import json
import librosa
import numpy as np
from pathlib import Path

HERE         = Path(__file__).parent
DATASET_PATH = HERE / "genredataset" / "Data" / "genres_original"
OUTPUT_FILE  = HERE / "keys.json"

KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def get_tempo_key(path):
    try:
        y, sr    = librosa.load(str(path), duration=30)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        chroma   = librosa.feature.chroma_stft(y=y, sr=sr)
        key      = KEYS[int(np.argmax(np.mean(chroma, axis=1)))]
        return float(np.squeeze(tempo)), key
    except Exception as e:
        print(f"  Error: {e}")
        return 0.0, "?"


def scan():
    if not DATASET_PATH.exists():
        print(f"Dataset not found at: {DATASET_PATH}")
        return

    genres = sorted([g.name for g in DATASET_PATH.iterdir() if g.is_dir()])
    print(f"Found genres: {genres}")
    print(f"Scanning all tracks — this takes a few minutes...\n")

    data = {}
    total = 0
    errors = 0

    for genre in genres:
        genre_path = DATASET_PATH / genre
        wav_files  = sorted(genre_path.glob("*.wav"))
        print(f"{genre} — {len(wav_files)} files")

        for wav in wav_files:
            tempo, key = get_tempo_key(wav)
            rel_path   = str(wav.relative_to(DATASET_PATH))
            data[rel_path] = {
                "genre": genre,
                "tempo": round(tempo, 2),
                "key":   key,
            }
            total += 1
            if key == "?":
                errors += 1
            else:
                print(f"  {wav.name:<35}  {tempo:>6.1f} BPM  {key}")

        print()

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(f"Done! Scanned {total} tracks ({errors} errors).")
    print(f"Saved to {OUTPUT_FILE}")

    # Print key distribution
    from collections import Counter
    key_counts = Counter(v["key"] for v in data.values())
    print("\nKey distribution across dataset:")
    for k, count in sorted(key_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:<4} {count}")


if __name__ == "__main__":
    scan()