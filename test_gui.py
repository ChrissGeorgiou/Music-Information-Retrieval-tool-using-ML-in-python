import customtkinter as ctk
from tkinter import filedialog
from pathlib import Path
import threading
import sys

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "chordtempokey"))

from testingpanel import run_tempo, run_chord, run_key, run_all

COLORS = {
    "bg": "#0f0f0f", "panel": "#1a1a1a", "card": "#222222",
    "accent": "#7F77DD", "accent2": "#5DCAA5", "amber": "#EF9F27",
    "red": "#E24B4A", "text": "#e8e8e8", "muted": "#888780", "border": "#333333"
}

ctk.set_appearance_mode("dark")

class TestGUI(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Test GUI — Pipeline Check")
        self.geometry("800x600")
        self.configure(fg_color=COLORS["bg"])
        self.selected_file = None

        self._build_ui()

    def _build_ui(self):
        # Title
        ctk.CTkLabel(self, text="Pipeline Test", font=("Georgia", 20, "bold"),
                     text_color=COLORS["accent"]).pack(pady=(20, 5))

        # File selector
        file_frame = ctk.CTkFrame(self, fg_color=COLORS["panel"], corner_radius=8)
        file_frame.pack(fill="x", padx=20, pady=10)

        self.file_label = ctk.CTkLabel(file_frame, text="No file selected",
                                        font=("Georgia", 12), text_color=COLORS["muted"])
        self.file_label.pack(side="left", padx=15, pady=12)

        ctk.CTkButton(file_frame, text="Browse WAV", font=("Georgia", 12),
                      fg_color=COLORS["accent"], hover_color=COLORS["accent2"],
                      command=self._browse_file).pack(side="right", padx=15, pady=8)

        # Buttons
        btn_frame = ctk.CTkFrame(self, fg_color=COLORS["bg"])
        btn_frame.pack(pady=10)

        for label, cmd in [
            ("Run Tempo",  self._run_tempo),
            ("Run Chord",  self._run_chord),
            ("Run Key",    self._run_key),
            ("Run All",    self._run_all),
        ]:
            ctk.CTkButton(btn_frame, text=label, font=("Georgia", 12),
                          fg_color=COLORS["card"], border_color=COLORS["border"],
                          border_width=1, hover_color=COLORS["accent"],
                          command=cmd, width=120).pack(side="left", padx=8)

        # Output box
        self.output_box = ctk.CTkTextbox(self, font=("Courier", 11),
                                          fg_color=COLORS["panel"],
                                          text_color=COLORS["text"],
                                          corner_radius=8)
        self.output_box.pack(fill="both", expand=True, padx=20, pady=(10, 20))

    def _browse_file(self):
        path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
        if path:
            self.selected_file = path
            self.file_label.configure(text=Path(path).name, text_color=COLORS["text"])

    def _log(self, text):
        self.output_box.insert("end", text + "\n")
        self.output_box.see("end")

    def _clear(self):
        self.output_box.delete("1.0", "end")

    def _check_file(self):
        if not self.selected_file:
            self._log("Please select a WAV file first.")
            return False
        return True

    def _run_in_thread(self, fn):
        """Runs fn in a background thread so GUI doesn't freeze."""
        threading.Thread(target=fn, daemon=True).start()

    def _run_tempo(self):
        if not self._check_file(): return
        self._clear()
        def task():
            self._log("Running tempo...")
            result = run_tempo(self.selected_file)
            self._log(f"Tempo result:\n{result}")
        self._run_in_thread(task)

    def _run_chord(self):
        if not self._check_file(): return
        self._clear()
        def task():
            self._log("Running chord + progression...")
            result = run_chord(self.selected_file)
            self._log(f"Chord progression result:\n{result}")
        self._run_in_thread(task)

    def _run_key(self):
        if not self._check_file(): return
        self._clear()
        def task():
            self._log("Running key...")
            result = run_key(self.selected_file)
            self._log(f"Key result:\n{result}")
        self._run_in_thread(task)

    def _run_all(self):
        if not self._check_file(): return
        self._clear()
        def task():
            self._log("Running full pipeline...")
            tempo, chordprog, key = run_all(self.selected_file)
            self._log(f"--- TEMPO ---\n{tempo}")
            self._log(f"--- KEY ---\n{key}")
            self._log(f"--- CHORD PROGRESSION ---\n{chordprog}")
        self._run_in_thread(task)


if __name__ == "__main__":
    app = TestGUI()
    app.mainloop()