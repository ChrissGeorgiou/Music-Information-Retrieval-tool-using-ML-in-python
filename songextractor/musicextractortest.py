from yt_dlp import YoutubeDL
from pathlib import Path   
HERE = Path(__file__).parent

url = input("Enter URL: ").strip()
filename = input("Enter output filename (without extension): ").strip()

ydl_opts = {
    "format": "bestaudio/best",
    "outtmpl": str(HERE / "tracks_uploaded" / f"{filename}.%(ext)s"),
    "postprocessors": [
        {
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
        }
    ],
    "postprocessor_args": [
        "-ar", "22050",
        "-ac", "1",
        "-acodec", "pcm_s16le"
    ]
}

with YoutubeDL(ydl_opts) as ydl:
    ydl.download([url])

print(f"Saved as {filename}.wav")