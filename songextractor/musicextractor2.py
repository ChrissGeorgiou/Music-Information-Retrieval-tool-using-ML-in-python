from yt_dlp import YoutubeDL
from pathlib import Path
import subprocess

HERE = Path(__file__).parent
TEMP_DIR = HERE / "temp_downloads"
TEMP_DIR.mkdir(exist_ok=True)

PLAYLIST_URL = "https://www.youtube.com/playlist?list=PLEDABCB2129226952"

genre = input("Enter genre name for subfolder (e.g. pop, blues, metal): ").strip().lower()
OUTPUT_DIR = HERE.parent / "songextractor" / "tracks_uploaded" / genre
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_middle_30(input_path, output_path):
    result = subprocess.run([
        'ffprobe', '-v', 'quiet',
        '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        input_path
    ], capture_output=True, text=True)

    duration = float(result.stdout.strip())
    offset = max(0, duration / 2 - 15)

    subprocess.run([
        'ffmpeg', '-y', '-i', input_path,
        '-ss', str(offset), '-t', '30',
        '-ar', '22050', '-ac', '1', '-acodec', 'pcm_s16le',
        output_path
    ], capture_output=True)


def sanitize(name):
    keep = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -_')
    return ''.join(c for c in name if c in keep).strip().replace(' ', '_')


def download_playlist():
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': str(TEMP_DIR / '%(title)s.%(ext)s'),
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
        }],
        'ignoreerrors': True,
        'playlistend': None,
        'retries': 3,
    }

    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(PLAYLIST_URL, download=True)
        entries = info.get('entries', [])
        print(f"\nDownloaded {len(entries)} tracks")

    wav_files = list(TEMP_DIR.glob('*.wav'))
    print(f"\nTrimming {len(wav_files)} files to 30 seconds...")

    for i, wav_file in enumerate(wav_files, 1):
        clean_name = sanitize(wav_file.stem)
        output_path = str(OUTPUT_DIR / f"{genre}_{clean_name}.wav")
        get_middle_30(str(wav_file), output_path)
        wav_file.unlink()
        print(f"Processed {i}/{len(wav_files)} — {wav_file.name}")

    print(f"\nDone! Files saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    download_playlist()