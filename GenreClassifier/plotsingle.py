import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

HERE   = Path(__file__).parent
GRAPHS = HERE / "graphs"
GRAPHS.mkdir(exist_ok=True)

file_path = HERE / "genredataset" / "Data" / "genres_original" / "jazz" / "jazz.00099.wav"
filename = file_path.name

y, sr = librosa.load(file_path, duration=30)

# MFCCs
fig, ax = plt.subplots(figsize=(12, 3))
mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
librosa.display.specshow(mfccs, x_axis='time', sr=sr, ax=ax)
ax.set_title(f'MFCCs — {filename}')
ax.set_ylabel('MFCC coefficient')
plt.tight_layout()
plt.savefig(GRAPHS / 'plot_mfcc.png', dpi=150, bbox_inches='tight')
plt.show()

# Chroma
fig, ax = plt.subplots(figsize=(12, 3))
chroma = librosa.feature.chroma_stft(y=y, sr=sr)
librosa.display.specshow(chroma, x_axis='time', y_axis='chroma', sr=sr, ax=ax)
ax.set_title(f'Chroma features — {filename}')
plt.tight_layout()
plt.savefig(GRAPHS / 'plot_chroma.png', dpi=150, bbox_inches='tight')
plt.show()

# Spectral centroid and rolloff
fig, ax = plt.subplots(figsize=(12, 3))
spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
frames = range(len(spectral_centroid))
t = librosa.frames_to_time(frames, sr=sr)
ax.plot(t, spectral_centroid, color='steelblue', label='Spectral centroid')
ax.plot(t[:len(spectral_rolloff)], spectral_rolloff, color='red', label='Spectral rolloff')
ax.legend()
ax.set_title(f'Spectral centroid and rolloff — {filename}')
ax.set_ylabel('Hz')
ax.set_xlabel('Time (s)')
plt.tight_layout()
plt.savefig(GRAPHS / 'plot_spectral_centroid_rolloff.png', dpi=150, bbox_inches='tight')
plt.show()

# Zero-crossing rate
fig, ax = plt.subplots(figsize=(12, 3))
zcr = librosa.feature.zero_crossing_rate(y)[0]
ax.plot(t[:len(zcr)], zcr, color='darkgreen')
ax.set_title(f'Zero-crossing rate — {filename}')
ax.set_ylabel('Rate')
ax.set_xlabel('Time (s)')
plt.tight_layout()
plt.savefig(GRAPHS / 'plot_zcr.png', dpi=150, bbox_inches='tight')
plt.show()

# Spectral bandwidth
fig, ax = plt.subplots(figsize=(12, 3))
spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
ax.plot(t[:len(spectral_bandwidth)], spectral_bandwidth, color='darkorange')
ax.set_title(f'Spectral bandwidth — {filename}')
ax.set_ylabel('Hz')
ax.set_xlabel('Time (s)')
plt.tight_layout()
plt.savefig(GRAPHS / 'plot_spectral_bandwidth.png', dpi=150, bbox_inches='tight')
plt.show()

# Spectral contrast
fig, ax = plt.subplots(figsize=(12, 3))
spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
librosa.display.specshow(spectral_contrast, x_axis='time', sr=sr, ax=ax)
ax.set_title(f'Spectral contrast — {filename}')
ax.set_ylabel('Frequency bands')
plt.tight_layout()
plt.savefig(GRAPHS / 'plot_spectral_contrast.png', dpi=150, bbox_inches='tight')
plt.show()

# Mel spectrogram
fig, ax = plt.subplots(figsize=(12, 3))
S = librosa.feature.melspectrogram(y=y, sr=sr)
S_db = librosa.power_to_db(S, ref=np.max)
librosa.display.specshow(S_db, x_axis='time', y_axis='mel', sr=sr, ax=ax)
ax.set_title(f'Mel spectrogram — {filename}')
ax.set_ylabel('Frequency (mel scale)')
ax.set_xlabel('Time (s)')
plt.tight_layout()
plt.savefig(GRAPHS / 'plot_mel_spectrogram.png', dpi=150, bbox_inches='tight')
plt.show()

print("All plots saved to graphs/")