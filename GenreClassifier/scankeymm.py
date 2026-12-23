"""
scan_keys.py — Pre-compute tempo and key for every GTZAN track.
Uses Madmom CNN key detection + multiprocessing (all cores).
Saves results to keys.csv in GenreClassifier/.
Place in GenreClassifier/ and run once.

Usage:
    python scan_keys.py
"""

import csv
import librosa
import numpy as np
from pathlib import Path
from multiprocessing import Pool, cpu_count
from madmom.features.key import CNNKeyRecognitionProcessor, key_prediction_to_label

HERE         = Path(__file__).parent
DATASET_PATH = HERE / "genredataset" / "Data" / "genres_original"
OUTPUT_FILE  = HERE / "keys.csv"


def process_file(rel_path_str):
    try:
        full_path = DATASET_PATH / rel_path_str
        genre     = Path(rel_path_str).parts[0]

        proc   = CNNKeyRecognitionProcessor()
        result = proc(str(full_path))
        key    = key_prediction_to_label(result)

        y, sr    = librosa.load(str(full_path), duration=30)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        tempo    = round(float(np.squeeze(tempo)), 2)

        return rel_path_str, genre, tempo, key

    except Exception as e:
        genre = Path(rel_path_str).parts[0] if rel_path_str else "?"
        return rel_path_str, genre, 0.0, "?"


def scan():
    if not DATASET_PATH.exists():
        print(f"Dataset not found at: {DATASET_PATH}")
        return

    genres    = sorted([g.name for g in DATASET_PATH.iterdir() if g.is_dir()])
    all_files = []

    for genre in genres:
        genre_path = DATASET_PATH / genre
        for wav in sorted(genre_path.glob("*.wav")):
            all_files.append(str(wav.relative_to(DATASET_PATH)))

    total = len(all_files)
    cores = cpu_count()
    print(f"Found {total} files across {len(genres)} genres.")
    print(f"Using {cores} CPU cores.\n")

    rows   = []
    errors = 0
    done   = 0

    with Pool(processes=cores) as pool:
        for rel, genre, tempo, key in pool.imap_unordered(process_file, all_files):
            rows.append([rel, genre, tempo, key])
            done += 1
            if key == "?":
                errors += 1
            if done % 50 == 0 or done == total:
                print(f"  [{done}/{total}]  {rel}  —  {tempo:.1f} BPM  {key}")

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "genre", "tempo", "key"])
        writer.writerows(rows)

    print(f"\nDone! Scanned {total} tracks ({errors} errors).")
    print(f"Saved to {OUTPUT_FILE}")

    from collections import Counter
    key_counts = Counter(r[3] for r in rows if r[3] != "?")
    print("\nKey distribution:")
    for k, count in sorted(key_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:<14} {count}")


if __name__ == "__main__":
    scan()