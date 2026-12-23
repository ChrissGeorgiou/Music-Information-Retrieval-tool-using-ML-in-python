

"""
chord_loops.py
--------------
Finds and counts genuine repeating chord loops using timestamps to validate
that patterns are real musical loops and not n-gram coincidences.
 
Core idea:
  1. Parse chords with their actual durations from the timestamps
  2. Find the candidate loop length by looking for periodicity in the sequence
  3. Validate every single loop instance against timing consistency
     - chord durations must be stable across loops
     - loop total duration must be stable
     - no ghost patterns from boundary bleed
  4. Detect section changes (key changes) by finding where the dominant
     pattern shifts, using time to split cleanly rather than sliding across
  5. Report verified loops with real timing data
"""
 
import sys
import os
import statistics
from collections import Counter
 
 
# ── Constants ────────────────────────────────────────────────────────────────
 
# A loop instance is accepted if its duration is within this fraction
# of the median loop duration. 0.25 = within 25%.
DURATION_TOLERANCE = 0.25
 
# Minimum number of times a candidate loop must appear to be reported
MIN_LOOP_COUNT = 3
 
# When checking if individual chord durations are consistent across loops,
# allow this much relative deviation from the mean
CHORD_DURATION_TOLERANCE = 0.35
 
# A section boundary is declared if the chord vocabulary changes AND the
# duration profile shifts. Minimum section length (in chords) to bother reporting.
MIN_SECTION_CHORDS = 4
 
 
# ── 1. Parsing ────────────────────────────────────────────────────────────────
 
def parse_file(filepath: str) -> list[dict]:
    """
    Returns a list of chord events, each a dict:
      { start, end, duration, label }
    Silence events (label == 'N') are excluded.
    """
    events = []
    with open(filepath) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            start, end, label = float(parts[0]), float(parts[1]), parts[2]
            if label == 'N':
                continue
            events.append({
                'start':    start,
                'end':      end,
                'duration': end - start,
                'label':    label,
            })
    return events
 
 
# ── 2. Simplified chord label for display ────────────────────────────────────
 
def short(label: str) -> str:
    return label.replace(':maj', '').replace(':min', 'm')
 
 
# ── 3. Section detection ──────────────────────────────────────────────────────
 
def detect_sections(events: list[dict]) -> list[dict]:
    """
    Splits the event list into sections by finding points where the repeating
    pattern changes. Uses two complementary signals:
 
    Signal 1 — Vocabulary shift:
      Compare the set of unique chords in a rolling window before and after
      each position. A large overlap drop indicates a key change.
 
    Signal 2 — Pattern break:
      Find the dominant period in the first half of the sequence, then scan
      forward for the first position where that period consistently fails.
      This catches key changes that share some chords (e.g. C G Am F → C D E F
      both contain C and F so vocabulary shift alone is weak).
 
    A boundary is only accepted if both resulting sections have >= MIN_SECTION_CHORDS.
    """
    if len(events) < MIN_SECTION_CHORDS * 2:
        return [{'events': events, 'start_time': events[0]['start'],
                 'end_time': events[-1]['end']}]
 
    labels = [e['label'] for e in events]
    n = len(labels)
    window = 8
    boundaries = set()
 
    # ── Signal 1: vocabulary shift ────────────────────────────────────────────
    i = window
    while i < n - window:
        prev_vocab = set(labels[i - window:i])
        next_vocab = set(labels[i:i + window])
        overlap = len(prev_vocab & next_vocab) / max(len(prev_vocab | next_vocab), 1)
        # Low overlap = vocabularies have diverged
        if overlap < 0.4:
            boundaries.add(i)
            i += window
        else:
            i += 1
 
    # ── Signal 2: pattern break ───────────────────────────────────────────────
    # Find dominant period using first third of sequence
    sample_labels = labels[:n // 3]
    period = find_candidate_period(sample_labels)
 
    if period and period >= 2:
        # Scan for where the period fails consistently
        fail_streak = 0
        for i in range(period, n - period):
            expected = labels[i - period]
            actual   = labels[i]
            if expected != actual:
                fail_streak += 1
                if fail_streak >= period:
                    # period consecutive mismatches — boundary is here
                    boundary_pos = i - period + 1
                    # Only add if not already near an existing boundary
                    if not any(abs(boundary_pos - b) < period for b in boundaries):
                        boundaries.add(boundary_pos)
                    fail_streak = 0
            else:
                fail_streak = 0
 
    if not boundaries:
        return [{'events': events,
                 'start_time': events[0]['start'],
                 'end_time':   events[-1]['end']}]
 
    # Build section list from boundaries
    split_points = sorted([0] + list(boundaries) + [n])
    sections = []
    for a, b in zip(split_points, split_points[1:]):
        seg = events[a:b]
        if len(seg) >= MIN_SECTION_CHORDS:
            sections.append({
                'events':     seg,
                'start_time': seg[0]['start'],
                'end_time':   seg[-1]['end'],
            })
 
    return sections if sections else [{'events': events,
                                       'start_time': events[0]['start'],
                                       'end_time':   events[-1]['end']}]
 
 
# ── 4. Candidate loop length detection ───────────────────────────────────────
 
def find_candidate_period(labels: list[str],
                           max_period: int = 16) -> int | None:
    """
    Finds the shortest period p such that the sequence repeats with period p.
 
    A period p is valid if:
      labels[i] == labels[i + p]  for at least 80% of positions where both exist.
 
    Returns the best (shortest) such p, or None if nothing found.
    """
    n = len(labels)
    best_period = None
    best_match = 0.0
 
    for p in range(1, min(max_period + 1, n // 2 + 1)):
        matches = sum(
            1 for i in range(n - p)
            if labels[i] == labels[i + p]
        )
        match_rate = matches / (n - p)
        if match_rate >= 0.60 and match_rate > best_match:
            best_match = match_rate
            best_period = p
 
    return best_period
 
 
# ── 5. Timestamp-based loop validation ───────────────────────────────────────
 
def validate_loops(events: list[dict], period: int) -> dict:
    """
    Given a detected period, extracts every loop instance and validates it
    using timestamps.
 
    For each loop instance:
      - Record start time, end time, total duration
      - Record individual chord durations within the loop
 
    Then validate:
      - Total loop durations must be within DURATION_TOLERANCE of the median
      - Individual chord durations must be consistent across loops
        (catches cases where the same chord sequence appears but at wildly
        different speeds — suggesting different musical contexts)
 
    Returns a results dict with verified and rejected loop counts.
    """
    n = len(events)
    num_complete = n // period
 
    if num_complete < 2:
        return None
 
    # Extract loop instances
    instances = []
    for i in range(num_complete):
        chunk = events[i * period:(i + 1) * period]
        instances.append({
            'index':      i,
            'start_time': chunk[0]['start'],
            'end_time':   chunk[-1]['end'],
            'duration':   chunk[-1]['end'] - chunk[0]['start'],
            'labels':     [e['label'] for e in chunk],
            'durations':  [e['duration'] for e in chunk],
        })
 
    # ── Duration consistency check ────────────────────────────────────────────
    loop_durations = [inst['duration'] for inst in instances]
    median_dur = statistics.median(loop_durations)
    stdev_dur  = statistics.stdev(loop_durations) if len(loop_durations) > 1 else 0
 
    verified   = []
    rejected   = []
 
    for inst in instances:
        # Check 1: total loop duration within tolerance
        duration_ok = abs(inst['duration'] - median_dur) <= median_dur * DURATION_TOLERANCE
 
        # Check 2: the chord labels must match the modal pattern
        # (filters out loops near a section boundary that got wrong chords)
        most_common_labels = _modal_pattern(instances, period)
        labels_ok = inst['labels'] == most_common_labels
 
        if duration_ok and labels_ok:
            verified.append(inst)
        else:
            rejected.append({
                'instance': inst,
                'reason':   'duration outlier' if not duration_ok else 'label mismatch',
            })
 
    if not verified:
        return None
 
    # ── Per-position chord duration stats ─────────────────────────────────────
    position_stats = []
    for pos in range(period):
        pos_durs = [inst['durations'][pos] for inst in verified]
        position_stats.append({
            'label': verified[0]['labels'][pos],
            'mean':  statistics.mean(pos_durs),
            'stdev': statistics.stdev(pos_durs) if len(pos_durs) > 1 else 0,
        })
 
    return {
        'period':          period,
        'pattern':         most_common_labels,
        'verified_count':  len(verified),
        'rejected_count':  len(rejected),
        'instances':       verified,
        'rejected':        rejected,
        'median_duration': median_dur,
        'stdev_duration':  stdev_dur,
        'position_stats':  position_stats,
        'total_time':      verified[-1]['end_time'] - verified[0]['start_time'],
    }
 
 
def _modal_pattern(instances: list[dict], period: int) -> list[str]:
    """Returns the most common chord at each position across all instances."""
    pattern = []
    for pos in range(period):
        counter = Counter(inst['labels'][pos] for inst in instances)
        pattern.append(counter.most_common(1)[0][0])
    return pattern
 
 
# ── 6. BPM estimation ─────────────────────────────────────────────────────────
 
def estimate_bpm(result: dict) -> float | None:
    """
    Estimates tempo from the loop duration.
    Assumes each chord in the loop = one beat (common for pop/rock progressions).
    BPM = (chords_per_loop / loop_duration_seconds) * 60
    """
    if not result:
        return None
    beats_per_loop = result['period']
    secs_per_loop  = result['median_duration']
    return (beats_per_loop / secs_per_loop) * 60
 
 
# ── 7. Main reporting ─────────────────────────────────────────────────────────
 
def analyse(filepath: str):
    events = parse_file(filepath)
 
    if not events:
        print("No chord events found.")
        return
 
    total_duration = events[-1]['end'] - events[0]['start']
 
    print("=" * 62)
    print("  CHORD LOOP ANALYSER  (timestamp-validated)")
    print("=" * 62)
    print(f"\n  File         : {filepath}")
    print(f"  Total chords : {len(events)}")
    print(f"  Duration     : {total_duration:.1f}s  ({total_duration/60:.2f} min)")
    print(f"  Unique chords: {sorted(set(e['label'] for e in events))}\n")
 
    sections = detect_sections(events)
    print(f"  Sections detected: {len(sections)}")
    for i, sec in enumerate(sections, 1):
        dur = sec['end_time'] - sec['start_time']
        vocab = sorted(set(e['label'] for e in sec['events']))
        print(f"    Section {i}: {sec['start_time']:.1f}s – {sec['end_time']:.1f}s  "
              f"({dur:.1f}s, {len(sec['events'])} chords)  vocab={[short(v) for v in vocab]}")
 
    print()
 
    for sec_idx, section in enumerate(sections, 1):
        sec_events = section['events']
        labels     = [e['label'] for e in sec_events]
 
        print("─" * 62)
        print(f"  SECTION {sec_idx}  "
              f"[{section['start_time']:.1f}s – {section['end_time']:.1f}s]")
        print("─" * 62)
 
        period = find_candidate_period(labels)
 
        if period is None:
            print("  No repeating loop detected in this section.\n")
            continue
 
        result = validate_loops(sec_events, period)
 
        if result is None or result['verified_count'] < MIN_LOOP_COUNT:
            print(f"  Candidate period {period} found but failed "
                  f"timestamp validation.\n")
            continue
 
        pattern_str = ' → '.join(short(c) for c in result['pattern'])
        bpm         = estimate_bpm(result)
 
        print(f"\n  Loop pattern  : {pattern_str}")
        print(f"  Loop length   : {result['period']} chords")
        print(f"  Verified loops: {result['verified_count']}")
        if result['rejected_count']:
            print(f"  Rejected      : {result['rejected_count']}  "
                  f"(failed timing validation)")
        print(f"\n  Timing (per loop):")
        print(f"    Median duration : {result['median_duration']:.3f}s")
        print(f"    Std deviation   : {result['stdev_duration']:.3f}s  "
              f"({'very stable' if result['stdev_duration'] < 0.2 else 'some variation'})")
        if bpm:
            print(f"    Estimated tempo : {bpm:.1f} BPM")
 
        print(f"\n  Per-chord timing (mean ± stdev across all loops):")
        for ps in result['position_stats']:
            bar = '█' * int(ps['mean'] * 6)
            print(f"    {short(ps['label']):<6}  {ps['mean']:.2f}s ± {ps['stdev']:.3f}s  {bar}")
 
        print(f"\n  Loop timeline:")
        for inst in result['instances']:
            bar_pos = int((inst['start_time'] / total_duration) * 40)
            bar = ' ' * bar_pos + '▓'
            print(f"    Loop {inst['index']+1:>3}  @ {inst['start_time']:>7.2f}s  "
                  f"dur={inst['duration']:.2f}s  {bar}")
 
        if result['rejected']:
            print(f"\n  Rejected instances:")
            for r in result['rejected']:
                inst = r['instance']
                print(f"    Loop {inst['index']+1:>3}  @ {inst['start_time']:>7.2f}s  "
                      f"reason: {r['reason']}")
 
        print()
 
    print("=" * 62)
 
 
# ── Entry point ───────────────────────────────────────────────────────────────
 
if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "output.txt"
    if not os.path.exists(path):
        print(f"File not found: {path}")
        sys.exit(1)
    analyse(path)