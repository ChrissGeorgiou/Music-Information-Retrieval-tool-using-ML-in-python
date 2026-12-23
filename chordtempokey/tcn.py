import madmom
import numpy as np
import subprocess
import os

def convert_audio(input_path):
    """Convert audio to 44100Hz mono 16-bit WAV for Madmom compatibility."""
    output_path = input_path.replace('.wav', '_converted.wav')
    subprocess.run([
        'ffmpeg', '-y', '-i', input_path,
        '-ar', '44100', '-ac', '1', '-acodec', 'pcm_s16le',
        output_path
    ], capture_output=True)
    return output_path

def get_tempo_tcn(file_path):
    # Convert to standard format first
    converted = convert_audio(file_path)
    print(f"Converted file: {converted}")
    
    # TCN beat processor
    proc = madmom.features.beats.TCNBeatProcessor()
    act = proc(converted)
    
    print(f"Activations shape: {act.shape}")
    print(f"Activations length: {len(act)}")
    
    if len(act) == 0:
        print("No activations returned — model failed")
        return None
    
    # Convert activations to beat timestamps
    beat_proc = madmom.features.beats.BeatTrackingProcessor(fps=100)
    beats = beat_proc(act)
    
    print(f"Beats found: {len(beats)}")
    print(f"First 10 beats: {beats[:10]}")
    
    if len(beats) > 1:
        intervals = np.diff(beats)
        avg_interval = np.mean(intervals)
        tempo = 60.0 / avg_interval
        return round(tempo, 1)
    return None

# Test
file_path = r"C:/Users/chris/Documents/finalyearproject/finalprojbackup/FinalYearProj/bobdylan.wav"
tempo = get_tempo_tcn(file_path)
print(f"\nDetected tempo: {tempo} BPM")