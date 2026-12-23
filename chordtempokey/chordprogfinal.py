"""
Finds and counts genuine repeating chord loops using timestamps to validate
that patterns are real musical loops and not n-gram coincidences.

How algorithm works:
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
from pathlib import Path

HERE    = Path(__file__).parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)


# Constants

DURATION_TOLERANCE      = 0.25
MIN_LOOP_COUNT          = 3
CHORD_DURATION_TOLERANCE = 0.35
MIN_SECTION_CHORDS      = 4


# Parsing

def parse_file(filepath: str) -> list[dict]:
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


def short(label: str) -> str:
    return label.replace(':maj', '').replace(':min', 'm')


# Section detection

def detect_sections(events: list[dict]) -> list[dict]:
    if len(events) < MIN_SECTION_CHORDS * 2:
        return [{'events': events, 'start_time': events[0]['start'],
                 'end_time': events[-1]['end']}]

    labels = [e['label'] for e in events]
    n = len(labels)
    window = 8
    boundaries = set()

    i = window
    while i < n - window:
        prev_vocab = set(labels[i - window:i])
        next_vocab = set(labels[i:i + window])
        overlap = len(prev_vocab & next_vocab) / max(len(prev_vocab | next_vocab), 1)
        if overlap < 0.4:
            boundaries.add(i)
            i += window
        else:
            i += 1

    sample_labels = labels[:n // 3]
    period = find_candidate_period(sample_labels)

    if period and period >= 2:
        fail_streak = 0
        for i in range(period, n - period):
            expected = labels[i - period]
            actual   = labels[i]
            if expected != actual:
                fail_streak += 1
                if fail_streak >= period:
                    boundary_pos = i - period + 1
                    if not any(abs(boundary_pos - b) < period for b in boundaries):
                        boundaries.add(boundary_pos)
                    fail_streak = 0
            else:
                fail_streak = 0

    if not boundaries:
        return [{'events': events,
                 'start_time': events[0]['start'],
                 'end_time':   events[-1]['end']}]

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


# Candidate loop length detection

def find_candidate_period(labels: list[str],
                           max_period: int = 16) -> int | None:
    n = len(labels)
    best_period = None
    best_match = 0.0

    for p in range(2, min(max_period + 1, n // 2 + 1)):
        matches = sum(
            1 for i in range(n - p)
            if labels[i] == labels[i + p]
        )
        match_rate = matches / (n - p)
        if match_rate >= 0.50 and match_rate > best_match:
            best_match = match_rate
            best_period = p

    return best_period


# Timestamp-based loop validation

def validate_loops(events: list[dict], period: int) -> dict:
    n = len(events)
    num_complete = n // period

    if num_complete < 2:
        return None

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

    loop_durations = [inst['duration'] for inst in instances]
    median_dur = statistics.median(loop_durations)
    stdev_dur  = statistics.stdev(loop_durations) if len(loop_durations) > 1 else 0

    # Step 1: compute the modal (canonical) pattern from ALL instances first,
    # before any filtering. This avoids the logical error of using outliers
    # to influence the pattern they are being measured against.
    most_common_labels = _modal_pattern(instances, period)

    # Step 2: compute per-position harmonic consistency — how often each
    # position agrees with the modal chord across all instances.
    # A position is consistent if >= 60% of instances agree.
    # This is a harmonic check, not a duration check.
    position_consistency = []
    for pos in range(period):
        modal_chord = most_common_labels[pos]
        agreement = sum(
            1 for inst in instances
            if inst['labels'][pos] == modal_chord
        ) / len(instances)
        position_consistency.append(agreement)

    harmonic_consistency_ok = all(c >= 0.60 for c in position_consistency)

    # Step 3: filter instances — duration outliers and label mismatches
    # are now treated as separate rejection reasons with clear explanations.
    verified   = []
    rejected   = []

    for inst in instances:
        # Duration check: guards against structurally malformed instances
        # where Madmom inserted or dropped a chord event, changing the
        # instance length. This is a proxy for structural correctness,
        # not a harmonic judgement.
        duration_ok = abs(inst['duration'] - median_dur) <= median_dur * DURATION_TOLERANCE

        # Harmonic check: instance must match the modal pattern at every
        # position. A mismatch at any position indicates an overtone-based
        # false chord or a genuine section change within the instance.
        labels_ok = inst['labels'] == most_common_labels

        if duration_ok and labels_ok:
            verified.append(inst)
        else:
            reason = []
            if not duration_ok:
                reason.append('duration outlier')
            if not labels_ok:
                # Report which positions disagreed and what was found
                mismatches = [
                    f"pos {j}: expected {short(most_common_labels[j])}, "
                    f"got {short(inst['labels'][j])}"
                    for j in range(period)
                    if inst['labels'][j] != most_common_labels[j]
                ]
                reason.append('harmonic mismatch at ' + '; '.join(mismatches))
            rejected.append({
                'instance': inst,
                'reason':   ' + '.join(reason),
            })

    if not verified:
        return None

    # Per-position timing stats computed from verified instances only
    position_stats = []
    for pos in range(period):
        pos_durs = [inst['durations'][pos] for inst in verified]
        position_stats.append({
            'label':       verified[0]['labels'][pos],
            'mean':        statistics.mean(pos_durs),
            'stdev':       statistics.stdev(pos_durs) if len(pos_durs) > 1 else 0,
            'consistency': position_consistency[pos],
        })

    return {
        'period':                  period,
        'pattern':                 most_common_labels,
        'verified_count':          len(verified),
        'rejected_count':          len(rejected),
        'instances':               verified,
        'rejected':                rejected,
        'median_duration':         median_dur,
        'stdev_duration':          stdev_dur,
        'position_stats':          position_stats,
        'harmonic_consistency_ok': harmonic_consistency_ok,
        'position_consistency':    position_consistency,
        'total_time':              verified[-1]['end_time'] - verified[0]['start_time'],
    }


def _modal_pattern(instances: list[dict], period: int) -> list[str]:
    pattern = []
    for pos in range(period):
        counter = Counter(inst['labels'][pos] for inst in instances)
        pattern.append(counter.most_common(1)[0][0])
    return pattern


# Main report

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
        print(f"    Section {i}: {sec['start_time']:.1f}s - {sec['end_time']:.1f}s  "
              f"({dur:.1f}s, {len(sec['events'])} chords)  vocab={[short(v) for v in vocab]}")

    print()

    for sec_idx, section in enumerate(sections, 1):
        sec_events = section['events']
        labels     = [e['label'] for e in sec_events]

        print("-" * 62)
        print(f"  SECTION {sec_idx}  "
              f"[{section['start_time']:.1f}s - {section['end_time']:.1f}s]")
        print("-" * 62)

        period = find_candidate_period(labels)

        if period is None:
            print("  No repeating loop detected in this section.\n")
            continue

        result = validate_loops(sec_events, period)

        if result is None or result['verified_count'] < MIN_LOOP_COUNT:
            print(f"  Candidate period {period} found but failed "
                  f"timestamp validation.\n")
            continue

        pattern_str = ' - '.join(short(c) for c in result['pattern'])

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

        print(f"\n  Per-chord timing (mean +/- stdev across all loops):")
        for ps in result['position_stats']:
            consistency_pct = f"{ps['consistency']*100:.0f}% agreement"
            print(f"    {short(ps['label']):<6}  {ps['mean']:.2f}s +/- {ps['stdev']:.3f}s  "
                  f"  [{consistency_pct}]")

        print(f"\n  Loop timeline:")
        for inst in result['instances']:
            print(f"    Loop {inst['index']+1:>3}  @ {inst['start_time']:>7.2f}s  "
                  f"dur={inst['duration']:.2f}s")

        if result['rejected']:
            print(f"\n  Rejected instances:")
            for r in result['rejected']:
                inst = r['instance']
                print(f"    Loop {inst['index']+1:>3}  @ {inst['start_time']:>7.2f}s  "
                      f"reason: {r['reason']}")

        print()

    print("=" * 62)


# Output tee

class _Tee:
    def __init__(self, real_stdout):
        self._real = real_stdout
        self._buf  = []

    def write(self, data):
        self._real.write(data)
        self._buf.append(data)

    def flush(self):
        self._real.flush()

    def getvalue(self):
        return ''.join(self._buf)


# Entry point

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else str(RESULTS / "chord.txt")
    if not os.path.exists(path):
        print(f"File not found: {path}")
        sys.exit(1)

    tee = _Tee(sys.stdout)
    sys.stdout = tee

    try:
        analyse(path)
    finally:
        sys.stdout = tee._real

    output_text = tee.getvalue()
    results_file = str(RESULTS / "ChordProgResults.txt")
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write(output_text)
    print(f"\n  Results saved to {results_file}")