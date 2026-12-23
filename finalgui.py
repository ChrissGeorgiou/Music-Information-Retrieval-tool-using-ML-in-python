"""
pythongui_3tab.py  —  Ear Training Music Analysis App
Light mode + Educational Similarity Game in Tab 3
Place at finalyearproject/ root level
"""

import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
import random
import subprocess
import io

import customtkinter as ctk
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Try importing pygame for audio playback 
try:
    import pygame
    pygame.mixer.init()
    AUDIO_AVAILABLE = True
except Exception:
    AUDIO_AVAILABLE = False

# ── path setup 
HERE = Path(__file__).parent
from chordtempokey.testingpanel import run_all
from GenreClassifier.lime_explanation import (
    explain_prediction, extract_features_single,
    rf, scaler, feature_names, GENRES
)

DATASET_PATH = HERE / "GenreClassifier" / "genredataset" / "Data" / "genres_original"
KEYS_FILE    = HERE / "GenreClassifier" / "keys.csv"

# Load pre-computed keys/tempos if available
_TRACK_DATA = {}
try:
    import csv as _csv
    with open(KEYS_FILE, "r", encoding="utf-8") as _f:
        for row in _csv.DictReader(_f):
            _TRACK_DATA[row["path"]] = {
                "genre": row["genre"],
                "tempo": float(row["tempo"]),
                "key":   row["key"],
            }
    print(f"Loaded key/tempo data for {len(_TRACK_DATA)} tracks.")
except Exception:
    print("keys.csv not found — run scan_keys.py first for smarter candidate selection.")

# Krumhansl-Schmuckler key profiles for accurate major/minor detection
_NOTES = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]
_MAJ   = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
_MIN   = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])

def _detect_key(chroma_mean):
    best_score, best_key = -np.inf, "C maj"
    for i, note in enumerate(_NOTES):
        for profile, quality in [(_MAJ, "maj"), (_MIN, "min")]:
            score = np.corrcoef(chroma_mean, np.roll(profile, i))[0, 1]
            if score > best_score:
                best_score = score
                best_key   = f"{note} {quality}"
    return best_key

def get_track_info(path):
    """Return (tempo, key) from pre-computed data or compute on the fly."""
    try:
        rel = str(Path(path).relative_to(DATASET_PATH))
    except Exception:
        rel = None
    if rel and rel in _TRACK_DATA:
        d = _TRACK_DATA[rel]
        return d["tempo"], d["key"]
    # Fallback: compute live
    try:
        y, sr    = librosa.load(str(path), duration=30)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        chroma   = librosa.feature.chroma_stft(y=y, sr=sr)
        key      = _detect_key(np.mean(chroma, axis=1))
        return float(np.squeeze(tempo)), key
    except Exception:
        return 0.0, "?"

def get_files_by_key(genre, key):
    """Return all files in a genre that match a given key."""
    result = []
    for rel_path, info in _TRACK_DATA.items():
        if info["genre"] == genre and info["key"] == key:
            full = DATASET_PATH / rel_path
            if full.exists():
                result.append(full)
    return result

def get_files_by_tempo(genre, target_bpm, tolerance=15):
    """Return all files in a genre within tempo tolerance."""
    result = []
    for rel_path, info in _TRACK_DATA.items():
        if info["genre"] == genre and abs(info["tempo"] - target_bpm) <= tolerance:
            full = DATASET_PATH / rel_path
            if full.exists():
                result.append(full)
    return result

#  colour palette — Light mode 
C = {
    "bg":      "#F5F2EC",
    "panel":   "#FFFFFF",
    "card":    "#F0EDE6",
    "card2":   "#E8E4DC",
    "accent":  "#C47B1A",
    "accent2": "#D4891F",
    "glow":    "#A86515",
    "teal":    "#1A7A5E",
    "red":     "#C04040",
    "text":    "#1A1612",
    "muted":   "#7A6E60",
    "border":  "#D8D2C8",
    "success": "#2D7A4F",
    "info":    "#2A5F9E",
}

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

#  fonts 
def F(size=12, bold=False):
    return ctk.CTkFont("Georgia", size, "bold" if bold else "normal")



#  UI HELPERS

def lbl(parent, text, size=12, bold=False, color=None, **kw):
    return ctk.CTkLabel(parent, text=text, font=F(size, bold),
                        text_color=color or C["text"], **kw)

def muted(parent, text, size=11, **kw):
    return lbl(parent, text, size=size, color=C["muted"], **kw)

def sep(parent):
    return ctk.CTkFrame(parent, fg_color=C["border"], height=1)

def placeholder(parent, text):
    lbl(parent, text, size=13, color=C["muted"],
        justify="center").pack(expand=True, pady=80)

def accent_bar(parent, value, color=None):
    bar = ctk.CTkProgressBar(parent, height=6, corner_radius=3,
                              fg_color=C["border"],
                              progress_color=color or C["accent"])
    bar.set(max(0.0, min(1.0, value)))
    return bar

def animate_value(widget, start, end, unit="", steps=20, delay=30):
    def step(i=0):
        if i <= steps:
            val = start + (end - start) * (i / steps)
            try:
                widget.configure(text=f"{val:.1f}{unit}")
            except Exception:
                return
            widget.after(delay, lambda: step(i + 1))
    step()



#  MINI MUSIC PLAYER WIDGET

class MiniPlayer(ctk.CTkFrame):
    """A compact play/stop audio player for a WAV file."""

    _current_player = None  # class-level so only one plays at a time

    def __init__(self, parent, file_path, label_text="Play", display_name=None, **kw):
        super().__init__(parent, fg_color=C["card2"], corner_radius=8,
                         border_width=1, border_color=C["border"], **kw)
        self._file   = str(file_path)
        self._playing = False
        self._display_name = display_name
        self._build(label_text)

    def _build(self, label_text):
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=8)

        self._play_btn = ctk.CTkButton(
            row, text="▶  Play",
            font=F(11), height=28, width=90,
            corner_radius=6,
            fg_color=C["teal"], hover_color=C["success"],
            text_color="#FFFFFF",
            command=self._toggle
        )
        self._play_btn.pack(side="left", padx=(0, 10))

        name_to_show = self._display_name if self._display_name is not None else Path(self._file).name
        muted(row, name_to_show, size=10,
              wraplength=300, anchor="w").pack(side="left")

    def _toggle(self):
        if not AUDIO_AVAILABLE:
            messagebox.showinfo("Audio",
                "Install pygame to enable playback:\n  pip install pygame")
            return

        if self._playing:
            self._stop()
        else:
            self._play()

    def _play(self):
        # Stop any currently playing player
        if MiniPlayer._current_player and MiniPlayer._current_player is not self:
            MiniPlayer._current_player._stop()

        try:
            pygame.mixer.music.load(self._file)
            pygame.mixer.music.play()
            self._playing = True
            MiniPlayer._current_player = self
            self._play_btn.configure(text="■  Stop",
                                      fg_color=C["red"],
                                      hover_color="#A03030")
            # Poll for end
            self._poll()
        except Exception as e:
            messagebox.showerror("Playback error", str(e))

    def _stop(self):
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass
        self._playing = False
        if MiniPlayer._current_player is self:
            MiniPlayer._current_player = None
        try:
            self._play_btn.configure(text="▶  Play",
                                      fg_color=C["teal"],
                                      hover_color=C["success"])
        except Exception:
            pass

    def _poll(self):
        if not self._playing:
            return
        try:
            if not pygame.mixer.music.get_busy():
                self._stop()
                return
            self._play_btn.after(500, self._poll)
        except Exception:
            self._stop()



#  MUSIC FEATURE PLOTS


def embed_plots(parent, y, sr):
    plt.style.use("default")
    plots = [
        ("MFCCs",                       _plot_mfcc),
        ("Chroma Features",             _plot_chroma),
        ("Spectral Centroid & Rolloff", _plot_centroid_rolloff),
        ("Zero-Crossing Rate",          _plot_zcr),
        ("Spectral Bandwidth",          _plot_bandwidth),
        ("Spectral Contrast",           _plot_contrast),
        ("Mel Spectrogram",             _plot_mel),
    ]
    for title, fn in plots:
        c = ctk.CTkFrame(parent, fg_color=C["panel"], corner_radius=10,
                         border_width=1, border_color=C["border"])
        c.pack(fill="x", padx=16, pady=(6, 0))
        header = ctk.CTkFrame(c, fg_color="transparent")
        header.pack(fill="x", padx=14, pady=(10, 2))
        ctk.CTkFrame(header, fg_color=C["accent"], width=3, height=14,
                     corner_radius=2).pack(side="left", padx=(0, 8))
        muted(header, title, size=11).pack(side="left")
        fig, ax = plt.subplots(figsize=(7, 1.8))
        fig.patch.set_facecolor(C["panel"])
        ax.set_facecolor(C["card"])
        fn(y, sr, ax)
        ax.tick_params(colors=C["muted"], labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor(C["border"])
        plt.tight_layout(pad=0.3)
        canvas = FigureCanvasTkAgg(fig, master=c)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="x", padx=10, pady=(0, 10))
        plt.close(fig)

def _plot_mfcc(y, sr, ax):
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    librosa.display.specshow(mfccs, x_axis="time", sr=sr, ax=ax, cmap="magma")
    ax.set_ylabel("Coeff", color=C['muted'], fontsize=7)

def _plot_chroma(y, sr, ax):
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    librosa.display.specshow(chroma, x_axis="time", y_axis="chroma", sr=sr, ax=ax, cmap="viridis")

def _plot_centroid_rolloff(y, sr, ax):
    sc  = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    sro = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    t   = librosa.frames_to_time(range(len(sc)), sr=sr)
    ax.plot(t, sc,             color=C["accent2"], label="Centroid", linewidth=0.9)
    ax.plot(t[:len(sro)], sro, color=C['teal'],    label="Rolloff",  linewidth=0.9)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_ylabel("Hz", color=C["muted"], fontsize=7)

def _plot_zcr(y, sr, ax):
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    t   = librosa.frames_to_time(range(len(zcr)), sr=sr)
    ax.plot(t, zcr, color=C["teal"], linewidth=0.9)
    ax.set_ylabel("Rate", color=C["muted"], fontsize=7)

def _plot_bandwidth(y, sr, ax):
    sb = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    t  = librosa.frames_to_time(range(len(sb)), sr=sr)
    ax.plot(t, sb, color=C["accent"], linewidth=0.9)
    ax.set_ylabel("Hz", color=C["muted"], fontsize=7)

def _plot_contrast(y, sr, ax):
    scon = librosa.feature.spectral_contrast(y=y, sr=sr)
    librosa.display.specshow(scon, x_axis="time", sr=sr, ax=ax, cmap="plasma")
    ax.set_ylabel("Bands", color=C["muted"], fontsize=7)

def _plot_mel(y, sr, ax):
    S    = librosa.feature.melspectrogram(y=y, sr=sr)
    S_db = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_db, x_axis="time", y_axis="mel", sr=sr, ax=ax, cmap="inferno")
    ax.set_ylabel("Mel", color=C["muted"], fontsize=7)



#  SHARED LEFT PANEL BUILDER


def build_left_panel(parent, title, subtitle, on_browse, on_submit,
                     submit_text="Analyse Track", extra_widgets_fn=None):
    lbl(parent, "Audio File", size=13, bold=True).pack(padx=20, pady=(20, 6), anchor="w")
    file_card = ctk.CTkFrame(parent, fg_color=C["card"], corner_radius=8,
                              border_width=1, border_color=C["border"])
    file_card.pack(fill="x", padx=20, pady=(0, 4))
    file_label = muted(file_card, "No file selected", wraplength=200)
    file_label.pack(padx=12, pady=(10, 4), anchor="w")
    ctk.CTkButton(file_card, text="Browse WAV", command=on_browse,
                  fg_color=C["accent"], hover_color=C["glow"],
                  text_color="#FFFFFF", font=F(12), corner_radius=8, height=34
                  ).pack(padx=12, pady=(4, 12), fill="x")
    sep(parent).pack(fill="x", padx=20, pady=(8, 0))
    title_row = ctk.CTkFrame(parent, fg_color="transparent")
    title_row.pack(fill="x", padx=20, pady=(16, 4))
    ctk.CTkFrame(title_row, fg_color=C["accent"], width=4, height=20,
                 corner_radius=2).pack(side="left", padx=(0, 10))
    lbl(title_row, title, size=14, bold=True).pack(side="left")
    muted(parent, subtitle, wraplength=220).pack(padx=20, anchor="w", pady=(0, 8))
    if extra_widgets_fn:
        sep(parent).pack(fill="x", padx=20, pady=(4, 0))
        extra_widgets_fn(parent)
    sep(parent).pack(fill="x", padx=20, pady=(8, 0))
    ctk.CTkButton(parent, text=submit_text, command=on_submit,
                  fg_color=C["glow"], hover_color=C["accent"],
                  text_color="#FFFFFF", font=F(13, bold=True),
                  corner_radius=8, height=42
                  ).pack(padx=20, pady=(16, 8), fill="x")
    status = muted(parent, "", wraplength=220)
    status.pack(padx=20, pady=(4, 20))
    return file_label, status



#  RESULT CARDS

def result_card(parent, title_text, value_text, sub_text=None,
                value_color=None, value_size=26, delay=0):
    c = ctk.CTkFrame(parent, fg_color=C["panel"], corner_radius=12,
                     border_width=1, border_color=C["border"])
    def build():
        inner = ctk.CTkFrame(c, fg_color="transparent")
        inner.pack(fill="x", padx=18, pady=14)
        muted(inner, title_text.upper(), size=9).pack(anchor="w")
        lbl(inner, value_text, size=value_size, bold=True,
            color=value_color or C["accent"]).pack(anchor="w", pady=(2, 0))
        if sub_text:
            muted(inner, sub_text, size=10).pack(anchor="w", pady=(2, 0))
    c.after(delay, build)
    return c

def prediction_card(parent, predicted, confidence, top3, delay=0):
    c = ctk.CTkFrame(parent, fg_color=C["panel"], corner_radius=12,
                     border_width=1, border_color=C["border"])
    def build():
        inner = ctk.CTkFrame(c, fg_color="transparent")
        inner.pack(fill="x", padx=18, pady=14)
        muted(inner, "PREDICTED GENRE", size=9).pack(anchor="w")
        conf_lbl = lbl(inner, "0.0%", size=11, color=C["muted"])
        lbl(inner, predicted.capitalize(), size=32, bold=True,
            color=C["accent"]).pack(anchor="w", pady=(2, 2))
        conf_lbl.pack(anchor="w", pady=(0, 10))
        animate_value(conf_lbl, 0, confidence, unit="%")
        ctk.CTkFrame(inner, fg_color=C["border"], height=1).pack(fill="x", pady=(4, 10))
        muted(inner, "TOP PREDICTIONS", size=9).pack(anchor="w", pady=(0, 6))
        for i, (genre, prob) in enumerate(top3):
            row = ctk.CTkFrame(inner, fg_color="transparent")
            row.pack(fill="x", pady=3)
            lbl(row, genre.capitalize(), size=11,
                color=C["accent"] if i == 0 else C["text"],
                width=110, anchor="w").pack(side="left")
            bar_color = C["accent"] if i == 0 else C["teal"] if i == 1 else C["muted"]
            bar = accent_bar(row, 0, color=bar_color)
            bar.pack(side="left", padx=(6, 8), fill="x", expand=True)
            muted(row, f"{prob:.1f}%", size=10).pack(side="right")
            def animate_bar(b=bar, p=prob, step=0):
                if step <= 20:
                    b.set(p / 100 * step / 20)
                    b.after(25, lambda: animate_bar(b, p, step + 1))
            inner.after(200 + i * 80, lambda b=bar, p=prob: animate_bar(b, p))
    c.after(delay, build)
    return c

def feedback_card(parent, correct, user_guess, predicted, delay=0):
    c = ctk.CTkFrame(parent, fg_color=C["panel"], corner_radius=12,
                     border_width=2,
                     border_color=C["success"] if correct else C["red"])
    def build():
        inner = ctk.CTkFrame(c, fg_color="transparent")
        inner.pack(fill="x", padx=18, pady=14)
        icon  = "✓" if correct else "✗"
        color = C["success"] if correct else C["red"]
        msg   = "Correct! Well done." if correct else f"You guessed {user_guess.capitalize()}"
        lbl(inner, f"{icon}  {msg}", size=14, bold=True, color=color).pack(anchor="w")
    c.after(delay, build)
    return c

def explanation_card(parent, explanation, delay=0):
    c = ctk.CTkFrame(parent, fg_color=C["panel"], corner_radius=12,
                     border_width=1, border_color=C["border"])
    def build():
        inner = ctk.CTkFrame(c, fg_color="transparent")
        inner.pack(fill="x", padx=18, pady=14)
        header = ctk.CTkFrame(inner, fg_color="transparent")
        header.pack(fill="x", pady=(0, 8))
        ctk.CTkFrame(header, fg_color=C["accent"], width=3, height=14,
                     corner_radius=2).pack(side="left", padx=(0, 8))
        muted(header, "WHY THIS GENRE?", size=9).pack(side="left")
        lbl(inner, explanation, size=12, wraplength=520,
            justify="left").pack(anchor="w")
    c.after(delay, build)
    return c

def parse_chord_output(text):
    result = {"total_chords": None, "duration": None,
              "unique_chords": None, "sections": []}
    if not text:
        return result
    current_section = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Total chords"):
            try: result["total_chords"] = line.split(":", 1)[1].strip()
            except Exception: pass
        elif line.startswith("Duration"):
            try: result["duration"] = line.split(":", 1)[1].strip()
            except Exception: pass
        elif line.startswith("Unique chords"):
            try: result["unique_chords"] = line.split(":", 1)[1].strip()
            except Exception: pass
        elif line.startswith("SECTION"):
            current_section = {"title": line, "lines": []}
            result["sections"].append(current_section)
        elif current_section is not None and line and not line.startswith("=") and not line.startswith("-"):
            current_section["lines"].append(line)
    return result

def chord_result_card(parent, tempo_str, key_str, chord_output, delay=0):
    c = ctk.CTkFrame(parent, fg_color=C["panel"], corner_radius=12,
                     border_width=1, border_color=C["border"])
    def build():
        inner = ctk.CTkFrame(c, fg_color="transparent")
        inner.pack(fill="x", padx=18, pady=14)

        parsed = parse_chord_output(chord_output)

        # ── Row 1: Tempo + Key ────────────────────────────────────────────────
        row1 = ctk.CTkFrame(inner, fg_color="transparent")
        row1.pack(fill="x", pady=(0, 8))
        for title, value, color in [
            ("TEMPO", tempo_str or "N/A", C["accent"]),
            ("KEY",   key_str   or "N/A", C["teal"]),
        ]:
            col = ctk.CTkFrame(row1, fg_color=C["card"], corner_radius=8,
                               border_width=1, border_color=C["border"])
            col.pack(side="left", expand=True, fill="x", padx=(0, 8))
            muted(col, title, size=9).pack(padx=12, pady=(10, 0), anchor="w")
            lbl(col, value, size=20, bold=True, color=color).pack(
                padx=12, pady=(2, 10), anchor="w")

        # ── Row 2: Chords Identified ──────────────────────────────────────────
        # Parse unique chords from the raw string e.g. "['A:min', 'C:maj', 'G:maj']"
        raw_chords = parsed["unique_chords"] or ""
        try:
            import re as _re
            chord_names = _re.findall(r"'([^']+)'", raw_chords)
            # Clean up e.g. A:min -> Am, C:maj -> C
            def _fmt(ch):
                if ":min" in ch:
                    return ch.replace(":min", "m")
                if ":maj" in ch:
                    return ch.replace(":maj", "")
                return ch
            chord_display = "  |  ".join(_fmt(ch) for ch in chord_names) if chord_names else raw_chords or "N/A"
        except Exception:
            chord_display = raw_chords or "N/A"

        chords_card = ctk.CTkFrame(inner, fg_color=C["card"], corner_radius=8,
                                    border_width=1, border_color=C["border"])
        chords_card.pack(fill="x", pady=(0, 12))
        muted(chords_card, "CHORDS IDENTIFIED", size=9).pack(padx=12, pady=(10, 0), anchor="w")
        lbl(chords_card, chord_display, size=16, bold=True,
            color=C["info"]).pack(padx=12, pady=(2, 10), anchor="w")

        # ── Loop pattern section ──────────────────────────────────────────────
        ctk.CTkFrame(inner, fg_color=C["border"], height=1).pack(fill="x", pady=(0, 12))
        hdr = ctk.CTkFrame(inner, fg_color="transparent")
        hdr.pack(fill="x", pady=(0, 10))
        ctk.CTkFrame(hdr, fg_color=C["accent"], width=3, height=14,
                     corner_radius=2).pack(side="left", padx=(0, 8))
        muted(hdr, "CHORD LOOP ANALYSIS", size=9).pack(side="left")
        if not parsed["sections"]:
            muted(inner, "No chord loops detected.", size=12).pack(anchor="w", pady=8)
        else:
            for section in parsed["sections"]:
                sec_card = ctk.CTkFrame(inner, fg_color=C["card"], corner_radius=8,
                                         border_width=1, border_color=C["border"])
                sec_card.pack(fill="x", pady=(0, 8))
                title_bar = ctk.CTkFrame(sec_card, fg_color=C["card2"], corner_radius=0)
                title_bar.pack(fill="x")
                ctk.CTkFrame(title_bar, fg_color=C["accent"], width=3,
                             height=14, corner_radius=2).pack(side="left", padx=(10, 8), pady=10)
                lbl(title_bar, section["title"], size=11, bold=True,
                    color=C["accent"]).pack(side="left", pady=10)
                for line in section["lines"]:
                    if not line: continue
                    if line.startswith("Loop pattern"):
                        lbl(sec_card, line, size=13, bold=True,
                            color=C["teal"]).pack(padx=14, pady=(8, 2), anchor="w")
                    elif line.startswith("No repeating") or "failed" in line:
                        muted(sec_card, line, size=11).pack(padx=14, pady=(8, 8), anchor="w")
                    else:
                        muted(sec_card, line, size=10).pack(padx=14, pady=(2, 2), anchor="w")
                ctk.CTkFrame(sec_card, fg_color="transparent", height=6).pack()
    c.after(delay, build)
    return c



#  TAB 1 — GENRE PREDICTION


class GenreTab(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, fg_color=C["bg"])
        self.file_path = None
        self.guess_var = tk.StringVar(value=GENRES[0])
        self._build()

    def _build(self):
        self.columnconfigure(0, weight=0, minsize=260)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        left = ctk.CTkFrame(self, fg_color=C["panel"], corner_radius=0,
                             border_width=1, border_color=C["border"])
        left.grid(row=0, column=0, sticky="nsew")

        def extra(p):
            lbl(p, "Your Guess", size=13, bold=True).pack(padx=20, pady=(16, 6), anchor="w")
            muted(p, "What genre do you think this is?",
                  wraplength=220).pack(padx=20, anchor="w", pady=(0, 6))
            ctk.CTkOptionMenu(p, values=GENRES, variable=self.guess_var,
                              fg_color=C["card"], button_color=C["accent"],
                              button_hover_color=C["glow"], text_color=C["text"],
                              font=F(12), corner_radius=8,
                              dropdown_fg_color=C["panel"]
                              ).pack(padx=20, fill="x")

        self.file_label, self.status = build_left_panel(
            left, title="Genre Prediction",
            subtitle="Upload a track, make your guess, and see how the model analyses it.",
            on_browse=self._browse, on_submit=self._submit,
            submit_text="Submit Guess & Analyse", extra_widgets_fn=extra)

        self.right = ctk.CTkScrollableFrame(self, fg_color=C["bg"], corner_radius=0)
        self.right.grid(row=0, column=1, sticky="nsew", padx=(1, 0))
        placeholder(self.right, "Upload a WAV file and submit your guess\nto see the analysis here.")

    def _browse(self):
        path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
        if path:
            self.file_path = path
            self.file_label.configure(text=Path(path).name, text_color=C["text"])
            self._clear_right()
            placeholder(self.right, "File loaded. Make your guess and click Analyse.")
            self.status.configure(text="Ready.")

    def _submit(self):
        if not self.file_path:
            messagebox.showwarning("No file", "Please upload a WAV file first.")
            return
        self.status.configure(text="Analysing...")
        self._clear_right()
        muted(self.right, "Analysing your track...", size=13).pack(pady=60)
        threading.Thread(target=self._analyse, daemon=True).start()

    def _analyse(self):
        try:
            y, sr       = librosa.load(self.file_path, duration=30)
            predicted, confidence, explanation = explain_prediction(self.file_path)
            features        = extract_features_single(self.file_path)
            features_scaled = scaler.transform(features.reshape(1, -1))
            probs           = rf.predict_proba(features_scaled)[0]
            top3_idx        = np.argsort(probs)[::-1][:3]
            top3            = [(rf.classes_[i], probs[i] * 100) for i in top3_idx]
            result = dict(predicted=predicted, confidence=confidence,
                          top3=top3, explanation=explanation,
                          guess=self.guess_var.get(), y=y, sr=sr)
            self.after(0, lambda: self._show_results(result))
        except Exception as e:
            self.after(0, lambda err=str(e): self.status.configure(text=f"Error: {err}"))

    def _show_results(self, r):
        self._clear_right()
        pad = dict(padx=12, pady=(4, 0))
        correct = r["guess"].lower() == r["predicted"].lower()
        feedback_card(self.right, correct, r["guess"], r["predicted"]).pack(fill="x", **pad)
        prediction_card(self.right, r["predicted"], r["confidence"], r["top3"], delay=80).pack(fill="x", **pad)
        explanation_card(self.right, r["explanation"], delay=160).pack(fill="x", **pad)
        def show_plots():
            lbl(self.right, "Audio Feature Analysis", size=14, bold=True,
                color=C["accent"]).pack(padx=12, pady=(16, 6), anchor="w")
            embed_plots(self.right, r["y"], r["sr"])
        self.right.after(300, show_plots)
        self.status.configure(text="Analysis complete.")

    def _clear_right(self):
        for w in self.right.winfo_children(): w.destroy()



#  TAB 2 — CHORD & TEMPO

class ChordTab(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, fg_color=C["bg"])
        self.file_path = None
        self._build()

    def _build(self):
        self.columnconfigure(0, weight=0, minsize=260)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        left = ctk.CTkFrame(self, fg_color=C["panel"], corner_radius=0,
                             border_width=1, border_color=C["border"])
        left.grid(row=0, column=0, sticky="nsew")
        self.file_label, self.status = build_left_panel(
            left, title="Chord & Tempo",
            subtitle="Upload a track to detect its tempo, key, and chord progression.",
            on_browse=self._browse, on_submit=self._submit,
            submit_text="Analyse Track")
        self.right = ctk.CTkScrollableFrame(self, fg_color=C["bg"], corner_radius=0)
        self.right.grid(row=0, column=1, sticky="nsew", padx=(1, 0))
        placeholder(self.right, "Upload a WAV file to analyse\ntempo, key and chord progression.")

    def _browse(self):
        path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
        if path:
            self.file_path = path
            self.file_label.configure(text=Path(path).name, text_color=C["text"])
            self._clear_right()
            placeholder(self.right, "File loaded. Click Analyse Track.")
            self.status.configure(text="Ready.")

    def _submit(self):
        if not self.file_path:
            messagebox.showwarning("No file", "Please upload a WAV file first.")
            return
        self.status.configure(text="Running pipeline...")
        self._clear_right()
        muted(self.right, "Running Madmom pipeline...", size=13).pack(pady=60)
        threading.Thread(target=self._analyse, daemon=True).start()

    def _analyse(self):
        try:
            tempo_txt, chordprog_txt, key_txt = run_all(self.file_path)
            try:
                parts = tempo_txt.strip().split()
                tempo_str = parts[0] + " BPM" if parts else "N/A"
            except Exception:
                tempo_str = "N/A"
            key_str   = (key_txt.strip()      or "N/A")
            chord_str = (chordprog_txt.strip() or "No chord loops detected.")
            self.after(0, lambda: self._show_results(tempo_str, chord_str, key_str))
        except Exception as e:
            self.after(0, lambda err=str(e): self.status.configure(text=f"Error: {err}"))

    def _show_results(self, tempo_str, chord_output, key_str):
        self._clear_right()
        chord_result_card(self.right, tempo_str, key_str, chord_output).pack(
            fill="x", padx=12, pady=(4, 0))
        self.status.configure(text="Analysis complete.")

    def _clear_right(self):
        for w in self.right.winfo_children(): w.destroy()



#  GENRE FACTS


GENRE_FACTS = {
    "blues":     "Blues is characterised by call-and-response patterns, the blues scale, and a melancholic feel. It typically has a slow tempo, high zero-crossing rate from guitar bends, and distinctive harmonic content.",
    "classical": "Classical music features acoustic instruments, complex harmonics, and wide dynamic range. It has very low zero-crossing rate and distinctive spectral contrast compared to popular genres.",
    "country":   "Country music shares roots with blues and folk, featuring acoustic guitars and twangy vocals. It has moderate tempo and characteristic chroma patterns from chord-based progressions.",
    "disco":     "Disco is defined by its steady four-on-the-floor beat, syncopated bass lines, and bright orchestration. It has a consistent tempo and elevated spectral centroid from brass and string sections.",
    "hiphop":    "Hip-hop is characterised by sampled beats, rhythmic speech and bass-heavy production. It has distinctive zero-crossing patterns, consistent tempo and low spectral centroid from bass-heavy mixing.",
    "jazz":      "Jazz features improvisation, complex chord voicings and distinctive swing rhythm. It has high timbral complexity in MFCCs, rich harmonic content in chroma features, and variable tempo.",
    "metal":     "Metal is defined by distorted guitars, fast tempos and high dynamic contrast. It has the highest zero-crossing rate and spectral bandwidth of all genres due to heavy distortion.",
    "pop":       "Pop music is production-driven with strong hooks and polished mixing. It has moderate spectral centroid, consistent tempo and balanced features — making it one of the harder genres to classify.",
    "reggae":    "Reggae has a distinctive offbeat rhythm (the skank), bass-heavy production and moderate tempo. Its chroma features show consistent chord patterns and its ZCR is lower than rock or metal.",
    "rock":      "Rock shares many acoustic properties with blues and metal but typically has moderate distortion, mid-range tempo and balanced spectral features.",
}



#  TAB 3 — TRACK SIMILARITY (with Educational Game)


class SimilarityTab(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, fg_color=C["bg"])
        self.file_a   = None
        self.file_b   = None
        self._mode    = tk.StringVar(value="free")
        self._score   = 0
        self._round   = 0
        self._edu_state = {}
        self._build()

    def _build(self):
        self.columnconfigure(0, weight=0, minsize=260)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        left = ctk.CTkFrame(self, fg_color=C["panel"], corner_radius=0,
                             border_width=1, border_color=C["border"])
        left.grid(row=0, column=0, sticky="nsew")
        self._build_left(left)
        self.right = ctk.CTkScrollableFrame(self, fg_color=C["bg"], corner_radius=0)
        self.right.grid(row=0, column=1, sticky="nsew", padx=(1, 0))
        placeholder(self.right, "Choose a mode and start comparing tracks.")

    def _build_left(self, p):
        lbl(p, "Mode", size=13, bold=True).pack(padx=20, pady=(20, 8), anchor="w")
        mode_card = ctk.CTkFrame(p, fg_color=C["card"], corner_radius=8,
                                  border_width=1, border_color=C["border"])
        mode_card.pack(fill="x", padx=20, pady=(0, 4))
        ctk.CTkRadioButton(mode_card, text="Compare Mode",
                           variable=self._mode, value="free",
                           font=F(12), text_color=C["text"], fg_color=C["accent"],
                           command=self._on_mode_change).pack(padx=12, pady=(10, 2), anchor="w")
        muted(mode_card, "Upload any two tracks and compare them.",
              size=10).pack(padx=28, anchor="w", pady=(0, 8))
        ctk.CTkRadioButton(mode_card, text="Educational Game",
                           variable=self._mode, value="edu",
                           font=F(12), text_color=C["text"], fg_color=C["accent"],
                           command=self._on_mode_change).pack(padx=12, pady=(4, 2), anchor="w")
        muted(mode_card, "Listen to tracks and guess which sounds most similar.",
              size=10).pack(padx=28, anchor="w", pady=(0, 10))
        sep(p).pack(fill="x", padx=20, pady=(8, 0))

        # Free controls (shown by default)
        self._free_frame = ctk.CTkFrame(p, fg_color="transparent")
        self._free_frame.pack(fill="x")
        self._build_free_controls(self._free_frame)

        # Edu controls (hidden by default)
        self._edu_frame = ctk.CTkFrame(p, fg_color="transparent")

        self.status = muted(p, "", wraplength=220)
        self.status.pack(padx=20, pady=(4, 20), anchor="w")

    def _build_free_controls(self, p):
        for which, letter in [("a", "A"), ("b", "B")]:
            lbl(p, f"Track {letter}", size=13, bold=True).pack(
                padx=20, pady=(16 if which == "a" else 8, 6), anchor="w")
            fc = ctk.CTkFrame(p, fg_color=C["card"], corner_radius=8,
                              border_width=1, border_color=C["border"])
            fc.pack(fill="x", padx=20, pady=(0, 4))
            fl = muted(fc, "No file selected", wraplength=200)
            fl.pack(padx=12, pady=(10, 4), anchor="w")
            setattr(self, f"label_{which}", fl)
            ctk.CTkButton(fc, text=f"Browse Track {letter}",
                          command=lambda w=which: self._browse(w),
                          fg_color=C["accent"], hover_color=C["glow"],
                          text_color="#FFFFFF", font=F(12), corner_radius=8, height=32
                          ).pack(padx=12, pady=(4, 10), fill="x")
        sep(p).pack(fill="x", padx=20, pady=(8, 0))
        ctk.CTkButton(p, text="Compare Tracks", command=self._free_submit,
                      fg_color=C["glow"], hover_color=C["accent"],
                      text_color="#FFFFFF", font=F(13, bold=True),
                      corner_radius=8, height=42
                      ).pack(padx=20, pady=(16, 8), fill="x")

    def _build_edu_controls(self, p):
        info_card = ctk.CTkFrame(p, fg_color=C["card"], corner_radius=8,
                                  border_width=1, border_color=C["border"])
        info_card.pack(fill="x", padx=20, pady=(16, 8))
        lbl(info_card, "How it works", size=12, bold=True).pack(padx=12, pady=(10, 4), anchor="w")
        muted(info_card,
              "1. A random reference track is shown.\n"
              "2. Four candidate tracks from different genres appear.\n"
              "3. Listen using the play buttons and guess which sounds most similar.\n"
              "4. See real similarity scores and learn why.",
              size=10, justify="left", wraplength=200).pack(padx=12, pady=(0, 10), anchor="w")
        score_card = ctk.CTkFrame(p, fg_color=C["card"], corner_radius=8,
                                   border_width=1, border_color=C["border"])
        score_card.pack(fill="x", padx=20, pady=(8, 0))
        score_inner = ctk.CTkFrame(score_card, fg_color="transparent")
        score_inner.pack(fill="x", padx=14, pady=10)
        muted(score_inner, "SCORE", size=9).pack(anchor="w")
        self._score_lbl = lbl(score_inner, "0 / 0", size=28, bold=True, color=C["accent"])
        self._score_lbl.pack(anchor="w")

        round_card = ctk.CTkFrame(p, fg_color=C["card"], corner_radius=8,
                                   border_width=1, border_color=C["border"])
        round_card.pack(fill="x", padx=20, pady=(6, 0))
        round_inner = ctk.CTkFrame(round_card, fg_color="transparent")
        round_inner.pack(fill="x", padx=14, pady=10)
        muted(round_inner, "ROUND", size=9).pack(anchor="w")
        self._round_lbl = lbl(round_inner, "—", size=28, bold=True, color=C["teal"])
        self._round_lbl.pack(anchor="w")
        sep(p).pack(fill="x", padx=20, pady=(8, 0))
        ctk.CTkButton(p, text="Start New Round", command=self._edu_start,
                      fg_color=C["glow"], hover_color=C["accent"],
                      text_color="#FFFFFF", font=F(13, bold=True),
                      corner_radius=8, height=42
                      ).pack(padx=20, pady=(16, 8), fill="x")

    def _on_mode_change(self):
        if self._mode.get() == "free":
            self._edu_frame.pack_forget()
            self._free_frame.pack(fill="x")
            self._clear_right()
            placeholder(self.right, "Upload two tracks to compare them.")
        else:
            self._free_frame.pack_forget()
            for w in self._edu_frame.winfo_children():
                w.destroy()
            self._build_edu_controls(self._edu_frame)
            self._edu_frame.pack(fill="x")
            self._clear_right()
            self._show_edu_welcome()

    def _browse(self, which):
        path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
        if path:
            setattr(self, f"file_{which}", path)
            getattr(self, f"label_{which}").configure(
                text=Path(path).name, text_color=C["text"])

    # ── Free Compare ─────────────────────────────────────────────────────────

    def _free_submit(self):
        if not self.file_a or not self.file_b:
            messagebox.showwarning("Missing files", "Please upload both tracks.")
            return
        self.status.configure(text="Analysing both tracks...")
        self._clear_right()
        muted(self.right, "Comparing tracks...", size=13).pack(pady=60)
        threading.Thread(target=self._free_analyse, daemon=True).start()

    def _free_analyse(self):
        try:
            y_a, sr_a    = librosa.load(self.file_a, duration=30)
            y_b, sr_b    = librosa.load(self.file_b, duration=30)
            genre_a, conf_a, expl_a = explain_prediction(self.file_a)
            genre_b, conf_b, expl_b = explain_prediction(self.file_b)
            feat_a   = extract_features_single(self.file_a)
            feat_b   = extract_features_single(self.file_b)
            feat_a_s = scaler.transform(feat_a.reshape(1, -1))
            feat_b_s = scaler.transform(feat_b.reshape(1, -1))
            probs_a  = rf.predict_proba(feat_a_s)[0]
            probs_b  = rf.predict_proba(feat_b_s)[0]
            top3_a   = [(rf.classes_[i], probs_a[i] * 100)
                        for i in np.argsort(probs_a)[::-1][:3]]
            top3_b   = [(rf.classes_[i], probs_b[i] * 100)
                        for i in np.argsort(probs_b)[::-1][:3]]
            diff       = feat_a_s[0] - feat_b_s[0]
            similarity = max(0.0, 100 - np.linalg.norm(diff) * 10)
            result = dict(
                genre_a=genre_a, genre_b=genre_b,
                conf_a=conf_a,   conf_b=conf_b,
                expl_a=expl_a,   expl_b=expl_b,
                top3_a=top3_a,   top3_b=top3_b,
                similarity=similarity,
                y_a=y_a, sr_a=sr_a, y_b=y_b, sr_b=sr_b,
                path_a=self.file_a, path_b=self.file_b,
            )
            self.after(0, lambda: self._free_show(result))
        except Exception as e:
            self.after(0, lambda err=str(e): self.status.configure(text=f"Error: {err}"))

    def _free_show(self, r):
        self._clear_right()
        pad = dict(padx=12, pady=(4, 0))
        sim_color = (C["success"] if r["similarity"] > 70
                     else C["accent"] if r["similarity"] > 40 else C["red"])
        result_card(self.right, title_text="Overall Similarity",
                    value_text=f"{r['similarity']:.1f}%",
                    sub_text="Normalised Euclidean distance across all 39 features",
                    value_color=sim_color, value_size=32).pack(fill="x", **pad)
        for i, (letter, genre, top3, expl, y, sr, path) in enumerate([
            ("A", r["genre_a"], r["top3_a"], r["expl_a"], r["y_a"], r["sr_a"], r["path_a"]),
            ("B", r["genre_b"], r["top3_b"], r["expl_b"], r["y_b"], r["sr_b"], r["path_b"]),
        ]):
            lbl(self.right, f"Track {letter}", size=14, bold=True,
                color=C["accent"]).pack(padx=12, pady=(16, 4), anchor="w")
            MiniPlayer(self.right, path).pack(fill="x", padx=12, pady=(0, 4))
            prediction_card(self.right, genre, max(p for _, p in top3),
                            top3, delay=i*80).pack(fill="x", **pad)
            explanation_card(self.right, expl, delay=i*80+80).pack(fill="x", **pad)
            def show_plots(letter=letter, y=y, sr=sr, d=i*80+160):
                def inner():
                    lbl(self.right, f"Feature Plots — Track {letter}",
                        size=12, bold=True, color=C["accent"]
                        ).pack(padx=12, pady=(12, 4), anchor="w")
                    embed_plots(self.right, y, sr)
                self.right.after(d, inner)
            show_plots()
        self.status.configure(text="Comparison complete.")

    # ── Educational Game ──────────────────────────────────────────────────────

    def _show_edu_welcome(self):
        self._clear_right()
        c = ctk.CTkFrame(self.right, fg_color=C["panel"], corner_radius=12,
                         border_width=1, border_color=C["border"])
        c.pack(fill="x", padx=12, pady=12)
        inner = ctk.CTkFrame(c, fg_color="transparent")
        inner.pack(fill="x", padx=20, pady=20)
        lbl(inner, "♩  Similarity Ear Training", size=18, bold=True,
            color=C["accent"]).pack(anchor="w", pady=(0, 8))
        muted(inner,
              "Each round presents a reference track and four candidates from different genres. "
              "Use the play buttons to listen, then guess which candidate sounds most "
              "acoustically similar. After guessing, the system reveals the real similarity "
              "scores and explains the acoustic reasoning — helping you connect what you hear "
              "to measurable musical features.",
              size=12, justify="left", wraplength=580).pack(anchor="w", pady=(0, 16))
        facts_hdr = ctk.CTkFrame(inner, fg_color="transparent")
        facts_hdr.pack(fill="x", pady=(0, 8))
        ctk.CTkFrame(facts_hdr, fg_color=C["accent"], width=3, height=14,
                     corner_radius=2).pack(side="left", padx=(0, 8))
        muted(facts_hdr, "GENRE ACOUSTIC PROFILES", size=9).pack(side="left")
        for genre, fact in list(GENRE_FACTS.items())[:4]:
            fc = ctk.CTkFrame(inner, fg_color=C["card"], corner_radius=8,
                              border_width=1, border_color=C["border"])
            fc.pack(fill="x", pady=(0, 6))
            lbl(fc, genre.capitalize(), size=11, bold=True,
                color=C["accent"]).pack(padx=12, pady=(8, 2), anchor="w")
            muted(fc, fact, size=10, justify="left",
                  wraplength=550).pack(padx=12, pady=(0, 8), anchor="w")
        muted(inner, "Click 'Start New Round' in the left panel to begin.",
              size=12).pack(anchor="w", pady=(12, 0))

    def _edu_start(self):
        self._round += 1
        self.status.configure(text=f"Round {self._round} — loading tracks...")
        try:
            self._round_lbl.configure(text=str(self._round))
        except Exception:
            pass
        self._clear_right()
        muted(self.right, "Loading tracks for this round...", size=13).pack(pady=60)
        threading.Thread(target=self._edu_load, daemon=True).start()

    def _edu_load(self):
        try:
            all_genres = [g for g in GENRES if (DATASET_PATH / g).exists()]
            ref_genre  = random.choice(all_genres)
            ref_files  = list((DATASET_PATH / ref_genre).glob("*.wav"))
            ref_file   = random.choice(ref_files)

            # 1 same-genre candidate + 3 from different genres
            same_genre_files = [f for f in ref_files if f != ref_file]
            same_file        = random.choice(same_genre_files) if same_genre_files else ref_files[0]

            other_genres  = [g for g in all_genres if g != ref_genre]
            chosen_genres = random.sample(other_genres, min(3, len(other_genres)))

            import random as _rnd
            raw_candidates = [(ref_genre, same_file, True)]

            # For each other genre, try to pick a file whose key/tempo
            # is meaningfully different from the reference for harder challenges
            for genre in chosen_genres:
                genre_files = list((DATASET_PATH / genre).glob("*.wav"))
                if not genre_files:
                    continue
                # Prefer files with a different key than reference for variety
                # ref_key not yet computed here — use a placeholder
                # we just pick diverse files; key filtering happens post-assignment
                diff_key_files = []
                pick_from = diff_key_files if len(diff_key_files) >= 3 else genre_files
                raw_candidates.append((genre, random.choice(pick_from), False))

            random.shuffle(raw_candidates)

            def safe_extract(path):
                try:
                    return extract_features_single(str(path))
                except Exception:
                    y, sr = librosa.load(str(path), duration=30)
                    feat  = {}
                    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
                    for i in range(13):
                        feat[f"mfcc{i+1}_mean"] = float(np.mean(mfccs[i]))
                        feat[f"mfcc{i+1}_std"]  = float(np.std(mfccs[i]))
                    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
                    feat["chroma_mean"] = float(np.mean(chroma))
                    feat["chroma_std"]  = float(np.std(chroma))
                    sc = librosa.feature.spectral_centroid(y=y, sr=sr)
                    feat["spectral_centroid_mean"] = float(np.mean(sc))
                    feat["spectral_centroid_std"]  = float(np.std(sc))
                    sro = librosa.feature.spectral_rolloff(y=y, sr=sr)
                    feat["spectral_rolloff_mean"] = float(np.mean(sro))
                    feat["spectral_rolloff_std"]  = float(np.std(sro))
                    zcr = librosa.feature.zero_crossing_rate(y)
                    feat["zcr_mean"] = float(np.mean(zcr))
                    feat["zcr_std"]  = float(np.std(zcr))
                    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
                    feat["tempo"] = float(np.squeeze(tempo))
                    sb = librosa.feature.spectral_bandwidth(y=y, sr=sr)
                    feat["spectral_bandwidth_mean"] = float(np.mean(sb))
                    feat["spectral_bandwidth_std"]  = float(np.std(sb))
                    scon = librosa.feature.spectral_contrast(y=y, sr=sr)
                    feat["spectral_contrast_mean"] = float(np.mean(scon))
                    feat["spectral_contrast_std"]  = float(np.std(scon))
                    return np.array([feat[f] for f in feature_names])

            # get_tempo_key replaced by global get_track_info

            ref_feat   = safe_extract(ref_file)
            ref_scaled = scaler.transform(ref_feat.reshape(1, -1))
            ref_tempo, ref_key = get_track_info(ref_file)
            # Per-feature similarity helper
            FEATURE_GROUPS = [
                ("Timbral texture (MFCCs)",
                 [f for f in feature_names if f.startswith("mfcc")]),
                ("Harmonic content (Chroma)",
                 [f for f in feature_names if f.startswith("chroma")]),
                ("Brightness (Spectral centroid)",
                 [f for f in feature_names if f.startswith("spectral_centroid")]),
                ("Frequency range (Bandwidth)",
                 [f for f in feature_names if f.startswith("spectral_bandwidth")]),
                ("Dynamic range (Contrast)",
                 [f for f in feature_names if f.startswith("spectral_contrast")]),
                ("Noisiness (ZCR)",
                 [f for f in feature_names if f.startswith("zcr")]),
                ("Tempo",
                 ["tempo"]),
            ]

            def per_feature_sim(ref_s, cand_s):
                sims = {}
                fn_list = list(feature_names)
                for label, fnames in FEATURE_GROUPS:
                    idxs = [fn_list.index(f) for f in fnames if f in fn_list]
                    if not idxs:
                        continue
                    diff = ref_s[idxs] - cand_s[idxs]
                    dist = np.linalg.norm(diff)
                    sim  = max(0.0, 100 - dist * 15)
                    sims[label] = sim
                return sims

            cand_data = []
            for genre, path, is_same_genre in raw_candidates:
                feat   = safe_extract(path)
                scaled = scaler.transform(feat.reshape(1, -1))
                diff   = ref_scaled[0] - scaled[0]
                sim    = max(0.0, 100 - np.linalg.norm(diff) * 10)
                tempo, key = get_track_info(path)
                per_feat   = per_feature_sim(ref_scaled[0], scaled[0])
                cand_data.append({
                    "genre":          genre,
                    "path":           path,
                    "similarity":     sim,
                    "scaled":         scaled,
                    "is_same_genre":  is_same_genre,
                    "tempo":          tempo,
                    "key":            key,
                    "per_feat":       per_feat,
                })

            # Pick a random challenge type — capture all values explicitly
            _rt = float(ref_tempo) if ref_tempo else 0.0
            _rk = str(ref_key)     if ref_key    else "?"
            _rg = str(ref_genre)   if ref_genre   else "?"
            CHALLENGES = [
                {
                    "id":    "tempo",
                    "title": f"Find the song with the most similar tempo to the reference",
                    "ref_hint": f"Reference tempo: {_rt:.1f} BPM",
                    "hint":  "Tap along to feel the beat. Which candidate has the closest speed?",
                    "score_fn": lambda c, _rt=_rt: -abs(c["tempo"] - _rt),
                    "reveal_fn": lambda c: f"Tempo: {c['tempo']:.1f} BPM",
                },
                {
                    "id":    "key",
                    "title": f"Find the song in the same key as the reference",
                    "ref_hint": f"Reference key: {_rk}",
                    "hint":  "Listen for the tonality. Does it feel the same — same root note, same major or minor feel?",
                    "score_fn": lambda c, _rk=_rk: (2 if c["key"] == _rk else 1 if (len(c["key"]) > 0 and len(_rk) > 0 and c["key"][0] == _rk[0]) else 0),
                    "reveal_fn": lambda c: f"Key: {c['key']}",
                },
                {
                    "id":    "genre",
                    "title": f"Find the song from the same genre as the reference",
                    "ref_hint": "Reference genre: hidden — listen carefully",
                    "hint":  "Think about the overall style, instrumentation and energy. Which feels most like the same genre?",
                    "score_fn": lambda c, _rg=_rg: (1 if c["is_same_genre"] else 0),
                    "reveal_fn": lambda c: f"Genre: {c['genre'].capitalize()}",
                },
                {
                    "id":    "overall",
                    "title": f"Find the most acoustically similar song overall",
                    "ref_hint": f"Tempo: {_rt:.1f} BPM  |  Key: {_rk}",
                    "hint":  "Listen for the overall feel — energy, distortion, rhythm and brightness all together.",
                    "score_fn": lambda c: c["similarity"],
                    "reveal_fn": lambda c: f"{c['similarity']:.1f}% similar",
                },
            ]
            challenge = random.choice(CHALLENGES)
            correct_idx = max(range(len(cand_data)), key=lambda i: challenge["score_fn"](cand_data[i]))

            state = {
                "ref_file":    ref_file,
                "ref_genre":   ref_genre,
                "ref_feat":    ref_feat,
                "ref_scaled":  ref_scaled,
                "ref_tempo":   ref_tempo,
                "ref_key":     ref_key,
                "candidates":  cand_data,
                "correct_idx": correct_idx,
                "challenge":   challenge,
                "answered":    False,
            }
            self._edu_state = state
            self.after(0, lambda: self._edu_show_round(state))
        except Exception as e:
            self.after(0, lambda err=str(e):
                       self.status.configure(text=f"Error: {err}"))

    def _edu_show_round(self, state):
        self._clear_right()
        challenge = state["challenge"]
        self.status.configure(text=f"Round {self._round} — {challenge['id']} challenge.")
        pad = dict(padx=12, pady=(6, 0))

        # Challenge badge
        ch_c = ctk.CTkFrame(self.right, fg_color=C["info"], corner_radius=10)
        ch_c.pack(fill="x", **pad)
        ch_inner = ctk.CTkFrame(ch_c, fg_color="transparent")
        ch_inner.pack(fill="x", padx=18, pady=12)
        ch_hdr = ctk.CTkFrame(ch_inner, fg_color="transparent")
        ch_hdr.pack(fill="x", pady=(0, 4))
        lbl(ch_hdr, "🎯  Challenge", size=11, bold=True,
            color="#FFFFFF").pack(side="left")
        lbl(ch_inner, challenge["title"], size=13, bold=True,
            color="#FFFFFF", wraplength=560, justify="left").pack(anchor="w", pady=(0, 4))
        lbl(ch_inner, challenge["hint"], size=11,
            color="#D0E8FF", wraplength=560, justify="left").pack(anchor="w")

        # Reference card — show tempo and key
        ref_c = ctk.CTkFrame(self.right, fg_color=C["panel"], corner_radius=12,
                              border_width=2, border_color=C["accent"])
        ref_c.pack(fill="x", **pad)
        ref_inner = ctk.CTkFrame(ref_c, fg_color="transparent")
        ref_inner.pack(fill="x", padx=18, pady=14)
        ref_hdr = ctk.CTkFrame(ref_inner, fg_color="transparent")
        ref_hdr.pack(fill="x", pady=(0, 6))
        ctk.CTkFrame(ref_hdr, fg_color=C["accent"], width=4, height=18,
                     corner_radius=2).pack(side="left", padx=(0, 10))
        lbl(ref_hdr, "Reference Track", size=14, bold=True,
            color=C["accent"]).pack(side="left")

        # Show tempo and key of reference
        ref_stats = ctk.CTkFrame(ref_inner, fg_color=C["card"], corner_radius=8)
        ref_stats.pack(fill="x", pady=(0, 8))
        ref_stats_inner = ctk.CTkFrame(ref_stats, fg_color="transparent")
        ref_stats_inner.pack(fill="x", padx=12, pady=8)
        ch_id = challenge["id"]
        # Hide the challenged attribute on the reference too
        tempo_display = "?" if ch_id == "tempo" else f"{state['ref_tempo']:.1f} BPM"
        key_display   = "?" if ch_id == "key"   else state["ref_key"]
        genre_display = "Hidden until after" if ch_id in ("genre", "overall") else state["ref_genre"].capitalize()

        tempo_color = C["muted"] if ch_id == "tempo" else C["accent"]
        key_color   = C["muted"] if ch_id == "key"   else C["accent"]
        genre_color = C["muted"] if ch_id in ("genre", "overall") else C["accent"]

        for stat_title, stat_val, stat_color in [
            ("Tempo",    tempo_display,  tempo_color),
            ("Est. Key", key_display,    key_color),
            ("Genre",    genre_display,  genre_color),
        ]:
            col = ctk.CTkFrame(ref_stats_inner, fg_color="transparent")
            col.pack(side="left", expand=True, fill="x")
            muted(col, stat_title, size=9).pack(anchor="w")
            lbl(col, stat_val, size=13, bold=True,
                color=stat_color).pack(anchor="w")

        # Show hint only for overall challenge — for others the stat card already shows the value
        # or hides it appropriately
        if ch_id == "overall":
            lbl(ref_inner, challenge.get("ref_hint", ""),
                size=11, color=C["info"]).pack(anchor="w", pady=(0, 6))
        MiniPlayer(ref_inner, state["ref_file"], display_name="Reference track").pack(fill="x")

        # Question
        q_c = ctk.CTkFrame(self.right, fg_color=C["card"], corner_radius=12,
                            border_width=1, border_color=C["border"])
        q_c.pack(fill="x", **pad)
        q_inner = ctk.CTkFrame(q_c, fg_color="transparent")
        q_inner.pack(fill="x", padx=18, pady=14)
        ch_id = challenge["id"]
        hidden_attr = {"tempo": "tempo", "key": "key", "genre": "genre", "overall": "genre"}.get(ch_id, "genre")
        lbl(q_inner, f"Listen to each candidate — {hidden_attr} is hidden until you answer.",
            size=12, bold=True).pack(anchor="w", pady=(0, 4))
        muted(q_inner,
              "Use the play buttons to listen carefully. Click 'Select' when you have made your choice.",
              size=11, justify="left", wraplength=560).pack(anchor="w")

        # Candidate cards — tempo/key hidden
        for i, cand in enumerate(state["candidates"]):
            btn_frame = ctk.CTkFrame(self.right, fg_color=C["panel"],
                                      corner_radius=10,
                                      border_width=1, border_color=C["border"])
            btn_frame.pack(fill="x", **pad)
            btn_inner = ctk.CTkFrame(btn_frame, fg_color="transparent")
            btn_inner.pack(fill="x", padx=16, pady=12)

            top_row = ctk.CTkFrame(btn_inner, fg_color="transparent")
            top_row.pack(fill="x", pady=(0, 4))
            lbl(top_row, f"Candidate {i+1}", size=12, bold=True,
                color=C["text"]).pack(side="left")
            ctk.CTkButton(top_row, text="Select",
                          command=lambda idx=i: self._edu_answer(idx),
                          fg_color=C["accent"], hover_color=C["glow"],
                          text_color="#FFFFFF", font=F(11),
                          corner_radius=6, height=28, width=80
                          ).pack(side="right")

            # Show stats — only hide the attribute being challenged
            ch_id     = challenge["id"]
            tempo_val = f"{cand['tempo']:.1f} BPM" if ch_id != "tempo" else "?"
            key_val   = cand["key"]                if ch_id != "key"   else "?"
            genre_val = cand["genre"].capitalize() if ch_id not in ("genre", "overall") else "?"
            stats_str = f"Tempo: {tempo_val}  |  Key: {key_val}  |  Genre: {genre_val}"

            hidden = ctk.CTkFrame(btn_inner, fg_color=C["card"], corner_radius=6)
            hidden.pack(fill="x", pady=(4, 6))
            muted(hidden, stats_str, size=10).pack(padx=10, pady=6)

            # Player without filename shown
            player_frame = ctk.CTkFrame(btn_inner, fg_color=C["card2"], corner_radius=8,
                                         border_width=1, border_color=C["border"])
            player_frame.pack(fill="x")
            player_row = ctk.CTkFrame(player_frame, fg_color="transparent")
            player_row.pack(fill="x", padx=10, pady=8)
            play_btn = ctk.CTkButton(player_row, text="▶  Play",
                                      font=F(11), height=28, width=90,
                                      corner_radius=6,
                                      fg_color=C["teal"], hover_color=C["success"],
                                      text_color="#FFFFFF")
            play_btn.pack(side="left", padx=(0, 10))
            muted(player_row, f"Candidate {i+1}", size=10).pack(side="left")
            # Wire up play button using MiniPlayer logic
            _path = str(cand["path"])
            def make_toggle(btn=play_btn, path=_path):
                mp = MiniPlayer.__new__(MiniPlayer)
                mp._file = path
                mp._playing = False
                mp._play_btn = btn
                btn.configure(command=mp._toggle)
            make_toggle()

    def _edu_answer(self, chosen_idx):
        state = self._edu_state
        if state.get("answered"):
            return
        state["answered"] = True
        correct_idx = state["correct_idx"]
        correct     = (chosen_idx == correct_idx)
        if correct:
            self._score += 1
        try:
            self._score_lbl.configure(text=f"{self._score} / {self._round}")
            self._round_lbl.configure(text=str(self._round))
        except Exception:
            pass
        self.status.configure(
            text=f"{'Correct! ✓' if correct else 'Not quite. ✗'}  Score: {self._score}/{self._round}")
        self._edu_show_results(state, chosen_idx, correct_idx, correct)

    def _edu_show_results(self, state, chosen_idx, correct_idx, correct):
        self._clear_right()
        pad = dict(padx=12, pady=(6, 0))

        # Feedback banner
        fb = ctk.CTkFrame(self.right, fg_color=C["panel"], corner_radius=12,
                          border_width=2,
                          border_color=C["success"] if correct else C["red"])
        fb.pack(fill="x", **pad)
        fb_inner = ctk.CTkFrame(fb, fg_color="transparent")
        fb_inner.pack(fill="x", padx=18, pady=14)
        icon  = "✓" if correct else "✗"
        color = C["success"] if correct else C["red"]
        ch_id = state.get("challenge", {}).get("id", "overall")
        correct_cand  = state["candidates"][correct_idx]
        correct_genre = correct_cand["genre"].capitalize()
        correct_tempo = f"{correct_cand['tempo']:.1f} BPM"
        correct_key   = correct_cand["key"]

        correct_msgs = {
            "tempo":   f"Spot on — you found the track with the closest tempo ({correct_tempo}).",
            "key":     f"Well done — you identified the track in the same key ({correct_key}).",
            "genre":   f"Good ear — you picked the track from the same genre ({correct_genre}).",
            "overall": f"Excellent — you found the most acoustically similar track ({correct_genre}).",
        }
        wrong_msgs = {
            "tempo":   f"Not quite — Candidate {correct_idx+1} ({correct_genre}) had the closest tempo at {correct_tempo}.",
            "key":     f"Not quite — Candidate {correct_idx+1} ({correct_genre}) was in the same key ({correct_key}).",
            "genre":   f"Not quite — Candidate {correct_idx+1} was from the same genre ({correct_genre}).",
            "overall": f"Not quite — Candidate {correct_idx+1} ({correct_genre}) was the most acoustically similar.",
        }
        msg = correct_msgs.get(ch_id, correct_msgs["overall"]) if correct else wrong_msgs.get(ch_id, wrong_msgs["overall"])
        lbl(fb_inner, f"{icon}  {msg}", size=13, bold=True, color=color,
            wraplength=560, justify="left").pack(anchor="w")

        # Reveal reference
        ref_reveal = ctk.CTkFrame(fb_inner, fg_color=C["card"], corner_radius=8)
        ref_reveal.pack(fill="x", pady=(10, 0))
        ref_row = ctk.CTkFrame(ref_reveal, fg_color="transparent")
        ref_row.pack(fill="x", padx=12, pady=(10,4))
        muted(ref_row, "Reference genre:", size=11).pack(side="left")
        lbl(ref_row, "  " + state["ref_genre"].capitalize(), size=13, bold=True,
            color=C["accent"]).pack(side="left")
        muted(ref_row, f"  |  Tempo: {state['ref_tempo']:.1f} BPM  |  Est. key: {state['ref_key']}",
              size=11).pack(side="left")
        MiniPlayer(ref_reveal, state["ref_file"], display_name=state["ref_genre"].capitalize()).pack(fill="x", padx=12, pady=(0, 10))

        score_row = ctk.CTkFrame(fb_inner, fg_color="transparent")
        score_row.pack(fill="x", pady=(8, 0))
        muted(score_row, f"Session score:  {self._score} / {self._round}", size=11).pack(side="left")

        # Results for all candidates sorted by similarity
        lbl(self.right, "Similarity Scores Revealed", size=14, bold=True,
            color=C["accent"]).pack(padx=12, pady=(16, 4), anchor="w")
        muted(self.right,
              "Overall similarity uses normalised Euclidean distance across all 39 features. "
              "Per-feature breakdown shows how each acoustic dimension contributes.",
              size=11, wraplength=600).pack(padx=12, anchor="w", pady=(0, 8))

        # Always put correct answer first, then sort rest by similarity
        sorted_cands = sorted(enumerate(state["candidates"]),
                              key=lambda x: (0 if x[0] == correct_idx else 1,
                                             -x[1]["similarity"]))

        for rank, (orig_idx, cand) in enumerate(sorted_cands):
            is_correct = (orig_idx == correct_idx)
            is_chosen  = (orig_idx == chosen_idx)
            border_color = (C["success"] if is_correct else
                            C["red"] if is_chosen and not is_correct else C["border"])
            border_width = 2 if (is_correct or (is_chosen and not is_correct)) else 1

            rc = ctk.CTkFrame(self.right, fg_color=C["panel"], corner_radius=12,
                               border_width=border_width, border_color=border_color)
            rc.pack(fill="x", **pad)
            rc_inner = ctk.CTkFrame(rc, fg_color="transparent")
            rc_inner.pack(fill="x", padx=18, pady=14)

            # Header
            hdr = ctk.CTkFrame(rc_inner, fg_color="transparent")
            hdr.pack(fill="x", pady=(0,6))
            rank_c = ctk.CTkFrame(hdr,
                                   fg_color=C["accent"] if rank==0 else C["card2"],
                                   corner_radius=4, width=24, height=24)
            rank_c.pack(side="left", padx=(0,8))
            lbl(rank_c, str(rank+1), size=11, bold=True,
                color="#FFFFFF" if rank==0 else C["muted"]
                ).pack(expand=True, fill="both", padx=4)
            lbl(hdr, f"Candidate {orig_idx+1}  —  {cand['genre'].capitalize()}",
                size=13, bold=True,
                color=C["success"] if is_correct else C["text"]).pack(side="left")

            # Tags
            tags_row = ctk.CTkFrame(rc_inner, fg_color="transparent")
            tags_row.pack(fill="x", pady=(0,6))
            if cand.get("is_same_genre"):
                tag = ctk.CTkFrame(tags_row, fg_color=C["info"], corner_radius=4)
                tag.pack(side="left", padx=(0,6))
                lbl(tag, "  Same genre  ", size=10, bold=True,
                    color="#FFFFFF").pack(padx=2, pady=2)
            if is_correct:
                tag = ctk.CTkFrame(tags_row, fg_color=C["success"], corner_radius=4)
                tag.pack(side="left", padx=(0,6))
                lbl(tag, "  Most similar  ", size=10, bold=True,
                    color="#FFFFFF").pack(padx=2, pady=2)
            if is_chosen:
                tag2 = ctk.CTkFrame(tags_row,
                                     fg_color=C["success"] if correct else C["red"],
                                     corner_radius=4)
                tag2.pack(side="left", padx=(0,6))
                lbl(tag2, "  Your choice  ", size=10, bold=True,
                    color="#FFFFFF").pack(padx=2, pady=2)

            # Tempo / Key vs Reference
            tk_row = ctk.CTkFrame(rc_inner, fg_color=C["card"], corner_radius=8)
            tk_row.pack(fill="x", pady=(0,8))
            tk_inner = ctk.CTkFrame(tk_row, fg_color="transparent")
            tk_inner.pack(fill="x", padx=12, pady=8)
            for col_title, ref_val, cand_val in [
                ("Tempo (BPM)",
                 f"{state['ref_tempo']:.1f}",
                 f"{cand['tempo']:.1f}"),
                ("Est. Key",
                 state["ref_key"],
                 cand["key"]),
            ]:
                col = ctk.CTkFrame(tk_inner, fg_color="transparent")
                col.pack(side="left", expand=True, fill="x")
                muted(col, col_title, size=9).pack(anchor="w")
                val_row = ctk.CTkFrame(col, fg_color="transparent")
                val_row.pack(anchor="w")
                lbl(val_row, ref_val, size=12, bold=True,
                    color=C["accent"]).pack(side="left")
                muted(val_row, " ref  →  ", size=10).pack(side="left")
                lbl(val_row, cand_val, size=12, bold=True,
                    color=C["teal"]).pack(side="left")

            # Overall similarity bar
            sim_row = ctk.CTkFrame(rc_inner, fg_color="transparent")
            sim_row.pack(fill="x", pady=(0,8))
            muted(sim_row, "Overall:", size=11).pack(side="left")
            bar = ctk.CTkProgressBar(sim_row, height=10, corner_radius=5,
                                      fg_color=C["border"],
                                      progress_color=C["success"] if rank==0 else C["accent"])
            bar.pack(side="left", padx=(8,8), fill="x", expand=True)
            bar.set(cand["similarity"] / 100)
            lbl(sim_row, f"{cand['similarity']:.1f}%", size=12, bold=True,
                color=C["success"] if rank==0 else C["accent"]).pack(side="right")

            # Per-feature breakdown
            pf_hdr = ctk.CTkFrame(rc_inner, fg_color="transparent")
            pf_hdr.pack(fill="x", pady=(4,4))
            ctk.CTkFrame(pf_hdr, fg_color=C["teal"], width=3, height=12,
                         corner_radius=2).pack(side="left", padx=(0,6))
            muted(pf_hdr, "PER-FEATURE BREAKDOWN", size=9).pack(side="left")

            pf_card = ctk.CTkFrame(rc_inner, fg_color=C["card"], corner_radius=8)
            pf_card.pack(fill="x", pady=(0,8))
            pf_inner = ctk.CTkFrame(pf_card, fg_color="transparent")
            pf_inner.pack(fill="x", padx=12, pady=8)

            for feat_label, feat_sim in cand.get("per_feat", {}).items():
                feat_row = ctk.CTkFrame(pf_inner, fg_color="transparent")
                feat_row.pack(fill="x", pady=2)
                muted(feat_row, feat_label, size=10, width=210,
                      anchor="w").pack(side="left")
                feat_bar = ctk.CTkProgressBar(feat_row, height=8, corner_radius=4,
                                               fg_color=C["border"],
                                               progress_color=C["teal"])
                feat_bar.pack(side="left", padx=(6,6), fill="x", expand=True)
                feat_bar.set(feat_sim / 100)
                muted(feat_row, f"{feat_sim:.0f}%", size=10,
                      width=36).pack(side="right")

            # Revealed info for this candidate
            rev_card = ctk.CTkFrame(rc_inner, fg_color=C["card"], corner_radius=8)
            rev_card.pack(fill="x", pady=(0,4))
            rev_inner = ctk.CTkFrame(rev_card, fg_color="transparent")
            rev_inner.pack(fill="x", padx=12, pady=8)
            challenge = state.get("challenge", {})
            reveal_text = challenge.get("reveal_fn", lambda c: "")(cand) if callable(challenge.get("reveal_fn")) else ""
            lbl(rev_inner, reveal_text, size=12, bold=True, color=C["info"]).pack(side="left")
            
            # Player (now filename shown since round is over)
            MiniPlayer(rc_inner, cand["path"], display_name=cand["genre"].capitalize()).pack(fill="x", pady=(0,8))
            fact_c = ctk.CTkFrame(rc_inner, fg_color=C["card"], corner_radius=8)
            fact_c.pack(fill="x")
            muted(fact_c, GENRE_FACTS.get(cand["genre"], ""),
                  size=10, justify="left", wraplength=540
                  ).pack(padx=12, pady=10, anchor="w")

        # Takeaway
        ta_c = ctk.CTkFrame(self.right, fg_color=C["card"], corner_radius=12,
                             border_width=1, border_color=C["border"])
        ta_c.pack(fill="x", padx=12, pady=(16, 8))
        ta_inner = ctk.CTkFrame(ta_c, fg_color="transparent")
        ta_inner.pack(fill="x", padx=18, pady=14)
        ta_hdr = ctk.CTkFrame(ta_inner, fg_color="transparent")
        ta_hdr.pack(fill="x", pady=(0,8))
        ctk.CTkFrame(ta_hdr, fg_color=C["info"], width=3, height=14,
                     corner_radius=2).pack(side="left", padx=(0,8))
        lbl(ta_hdr, "What this round teaches", size=12, bold=True,
            color=C["info"]).pack(side="left")
        most_sim = state["candidates"][correct_idx]
        takeaway = (
            f"The same-genre candidate ({state['ref_genre'].capitalize()}) scored highest "
            f"at {most_sim['similarity']:.1f}% — confirming that tracks from the same genre "
            f"share the most consistent acoustic profiles. Notice in the per-feature breakdown "
            f"which dimensions drove that similarity most strongly. "
            f"Features like timbral texture and spectral bandwidth tend to be the most "
            f"genre-discriminative, while tempo and key can vary widely even within a genre."
        )
        muted(ta_inner, takeaway, size=11, justify="left",
              wraplength=560).pack(anchor="w")

        ctk.CTkButton(self.right, text="Play Another Round",
                      command=self._edu_start,
                      fg_color=C["accent"], hover_color=C["glow"],
                      text_color="#FFFFFF", font=F(13, bold=True),
                      corner_radius=8, height=42
                      ).pack(padx=12, pady=(8, 20), fill="x")

    def _clear_right(self):
        for w in self.right.winfo_children():
            w.destroy()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Ear Training — Music Analysis")
        self.geometry("1280x860")
        self.minsize(960, 640)
        self.configure(fg_color=C["bg"])
        self._active_tab    = 0
        self._tab_buttons   = []
        self._tab_underlines = []
        self._tab_frames    = []
        self._build()

    def _build(self):
        header = ctk.CTkFrame(self, fg_color=C["panel"], corner_radius=0, height=56)
        header.pack(fill="x")
        header.pack_propagate(False)
        ctk.CTkFrame(header, fg_color=C["border"], height=1,
                     corner_radius=0).place(x=0, rely=1.0, relwidth=1.0, y=-1)
        ctk.CTkFrame(header, fg_color=C["accent"], height=3,
                     corner_radius=0).place(x=0, y=0, relwidth=1.0)
        lbl(header, "♩  Ear Training", size=16, bold=True,
            color=C["accent"]).pack(side="left", padx=24)

        tab_names = ["Genre Prediction", "Chord & Tempo", "Track Similarity"]
        tabs_frame = ctk.CTkFrame(header, fg_color="transparent")
        tabs_frame.pack(side="right", padx=16, fill="y")

        for i, name in enumerate(tab_names):
            col = ctk.CTkFrame(tabs_frame, fg_color="transparent")
            col.pack(side="left", fill="y")
            btn = ctk.CTkButton(col, text=name, font=F(12),
                                fg_color="transparent", hover_color=C["card"],
                                text_color=C["accent"] if i == 0 else C["muted"],
                                corner_radius=0, height=52,
                                command=lambda idx=i: self._switch_tab(idx))
            btn.pack(side="top", fill="x")
            underline = ctk.CTkFrame(col,
                                      fg_color=C["accent"] if i == 0 else "transparent",
                                      height=2, corner_radius=0)
            underline.pack(fill="x", side="bottom")
            self._tab_buttons.append(btn)
            self._tab_underlines.append(underline)

        self._content = ctk.CTkFrame(self, fg_color=C["bg"], corner_radius=0)
        self._content.pack(fill="both", expand=True)
        self._tab_frames = [
            GenreTab(self._content),
            ChordTab(self._content),
            SimilarityTab(self._content),
        ]
        self._tab_frames[0].place(relx=0, rely=0, relwidth=1, relheight=1)

    def _switch_tab(self, idx):
        if idx == self._active_tab:
            return
        self._tab_frames[self._active_tab].place_forget()
        self._tab_buttons[self._active_tab].configure(text_color=C["muted"])
        self._tab_underlines[self._active_tab].configure(fg_color="transparent")
        self._tab_buttons[idx].configure(text_color=C["accent"])
        self._tab_underlines[idx].configure(fg_color=C["accent"])
        self._tab_frames[idx].place(relx=0, rely=0, relwidth=1, relheight=1)
        self._active_tab = idx


if __name__ == "__main__":
    app = App()
    app.mainloop()