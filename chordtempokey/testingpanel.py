import subprocess
from pathlib import Path

HERE    = Path(__file__).parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

TEMPO_SCR     = HERE / "tempoScript.py"
CHORD_SCR     = HERE / "chordScript.py"
KEY_SCR       = HERE / "keyScript.py"
CHORDPROG_SCR = HERE / "chordprogfinal.py"

TEMPO_OUT     = RESULTS / "tempo.txt"
CHORD_OUT     = RESULTS / "chord.txt"
KEY_OUT       = RESULTS / "key.txt"
CHORDPROG_OUT = RESULTS / "ChordProgResults.txt"


def run_tempo(input_file):
    print("Tempo in progress...")
    subprocess.check_output(
        ["python", str(TEMPO_SCR), "single", str(input_file), "-o", str(TEMPO_OUT)],
        text=True
    )
    print("Tempo completed")
    return TEMPO_OUT.read_text()


def run_chord(input_file):
    print("Chord in progress...")
    subprocess.check_output(
        ["python", str(CHORD_SCR), "single", str(input_file), "-o", str(CHORD_OUT)],
        text=True
    )
    print("Chord recognition completed")
    print("Running chord progression algorithm...")
    subprocess.check_output(
        ["python", str(CHORDPROG_SCR)],
        text=True
    )
    print("Chord progression completed")
    return CHORDPROG_OUT.read_text()


def run_key(input_file):
    print("Key in progress...")
    subprocess.check_output(
        ["python", str(KEY_SCR), "single", str(input_file), "-o", str(KEY_OUT)],
        text=True
    )
    print("Key completed")
    return KEY_OUT.read_text()


def run_all(input_file):
    tempo     = run_tempo(input_file)
    chordprog = run_chord(input_file)
    key       = run_key(input_file)
    print("All completed")
    return tempo, chordprog, key


if __name__ == "__main__":
    TRACKS = HERE.parent / "songextractor" / "tracks_uploaded" 
    input_file = TRACKS / (input("Enter file name (without .wav): ").strip() + ".wav")
    print(input_file)

    user_dec = input("Tempo / Chord / Key / All: ")

    if user_dec == "Tempo":
        run_tempo(input_file)
    elif user_dec == "Chord":
        run_chord(input_file)
    elif user_dec == "Key":
        run_key(input_file)
    elif user_dec == "All":
        run_all(input_file)

