import shutil
from pathlib import Path

HERE       = Path(__file__).parent
SOURCE_DIR = HERE.parent / "songextractor" / "tracks_uploaded"
DEST_DIR   = HERE.parent / "GenreClassifier" / "genredataset" / "Data" / "genres_original"


def copy_tracks():
    if not SOURCE_DIR.exists():
        print(f"Source folder not found: {SOURCE_DIR}")
        return

    genre_folders = [f for f in SOURCE_DIR.iterdir() if f.is_dir()]

    if not genre_folders:
        print("No genre folders found in tracks_uploaded.")
        return

    print(f"Found genres: {[f.name for f in genre_folders]}")
    print()

    total_copied = 0

    for genre_folder in genre_folders:
        dest_genre = DEST_DIR / genre_folder.name

        if not dest_genre.exists():
            print(f"Skipping {genre_folder.name} — no matching folder in dataset")
            continue

        wav_files = list(genre_folder.glob("*.wav"))

        if not wav_files:
            print(f"{genre_folder.name} — no WAV files found, skipping")
            continue

        print(f"{genre_folder.name} — copying {len(wav_files)} files...")

        copied = 0
        for wav_file in wav_files:
            dest_file = dest_genre / wav_file.name
            if dest_file.exists():
                print(f"  Skipping {wav_file.name} — already exists")
                continue
            shutil.copy2(wav_file, dest_file)
            copied += 1

        print(f"{genre_folder.name} — {copied} files copied")
        total_copied += copied

    print(f"\nDone! Total files copied: {total_copied}")


if __name__ == "__main__":
    copy_tracks()