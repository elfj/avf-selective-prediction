"""
Phase 2: Beat Segmentation — Segment all SQI-passed WAV files into beats.

Reads SQI results, processes only passing files, saves beats as NPZ.
Also compares with original MATLAB singlebeat counts for validation.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import wave
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from shared.segmentation.beat_segmenter import segment_wav, BEAT_SAMPLES, SAMPLE_RATE
from shared.sqi.metrics import compute_all_metrics, sqi_pass

# ─── Config ───────────────────────────────────────────────────────────
SOUND_DIR = PROJECT_ROOT / "data" / "data" / "@sound" / "sound_file"
SQI_CSV = PROJECT_ROOT / "results" / "sqi" / "sqi_per_file.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "beats"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# SQI thresholds (slightly relaxed from Phase 1 for beat extraction)
# Phase 1 used per>=0.10, but 0.08 rescues edge-case patients
# while downstream beat segmentation naturally rejects truly bad files
SNR_MIN = 5.0
PER_MIN = 0.08
RMS_MIN = 0.001


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Load WAV file → (float64 array normalized to [-1,1], sample_rate)."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sw == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    elif sw == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported sample width: {sw}")

    if n_ch > 1:
        audio = audio[::n_ch]
    return audio, sr


def load_sqi_results() -> dict[tuple[str, str], dict]:
    """Load SQI CSV and return {(patient, filename): metrics}."""
    results = {}
    with open(SQI_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["patient"], row["filename"])
            results[key] = {
                "snr": float(row["snr"]),
                "periodicity": float(row["periodicity"]),
                "rms": float(row["rms"]),
                "condition": row["condition"],
                "location": row["location"],
            }
    return results


def passes_sqi(metrics: dict) -> bool:
    return (metrics["snr"] >= SNR_MIN
            and metrics["periodicity"] >= PER_MIN
            and metrics["rms"] >= RMS_MIN)


def main():
    print("=" * 70)
    print("  Phase 2: Beat Segmentation")
    print("=" * 70)

    # Load SQI
    sqi_data = load_sqi_results()
    patients = sorted(set(k[0] for k in sqi_data))
    print(f"Loaded SQI for {len(sqi_data)} files, {len(patients)} patients\n")

    # Track all results
    all_beat_info = []      # per-file info
    patient_totals = {}     # per-patient totals

    for pi, patient in enumerate(patients):
        patient_files = {k: v for k, v in sqi_data.items() if k[0] == patient}
        passed_files = {k: v for k, v in patient_files.items() if passes_sqi(v)}

        pre_beats_total = 0
        post_beats_total = 0
        patient_beats = {"pre": [], "post": []}

        for (pat, fname), meta in sorted(passed_files.items()):
            wav_path = SOUND_DIR / patient / fname
            if not wav_path.exists():
                continue

            audio, sr = load_wav(wav_path)

            # Run segmentation
            result = segment_wav(audio, sr)
            n_beats = result["n_beats"]
            hr = result["estimated_hr"]

            condition = meta["condition"]
            if condition == "pre":
                pre_beats_total += n_beats
            else:
                post_beats_total += n_beats

            # Collect beat signals
            for bi, beat in enumerate(result["beats"]):
                patient_beats[condition].append(beat["signal"])

            all_beat_info.append({
                "patient": patient,
                "filename": fname,
                "condition": condition,
                "location": meta["location"],
                "n_beats": n_beats,
                "estimated_hr": round(hr, 1),
                "snr": meta["snr"],
                "periodicity": meta["periodicity"],
            })

        # Save patient beats as NPZ
        if pre_beats_total > 0 or post_beats_total > 0:
            npz_path = OUTPUT_DIR / f"{patient}.npz"
            save_data = {}
            if patient_beats["pre"]:
                save_data["pre"] = np.array(patient_beats["pre"])
            if patient_beats["post"]:
                save_data["post"] = np.array(patient_beats["post"])
            save_data["sr"] = np.array(sr)
            np.savez_compressed(str(npz_path), **save_data)

        patient_totals[patient] = {
            "pre": pre_beats_total,
            "post": post_beats_total,
            "total": pre_beats_total + post_beats_total,
            "n_tracks": len(passed_files),
        }

        print(f"  [{pi+1:2d}/{len(patients)}] {patient:<30s} "
              f"pre={pre_beats_total:>3d}  post={post_beats_total:>3d}  "
              f"total={pre_beats_total + post_beats_total:>3d}  "
              f"({len(passed_files)} tracks)")

    # ─── Save beat info CSV ───────────────────────────────────────────
    csv_path = OUTPUT_DIR / "beats_per_file.csv"
    fieldnames = ["patient", "filename", "condition", "location",
                  "n_beats", "estimated_hr", "snr", "periodicity"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_beat_info)

    # ─── Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  Summary")
    print("=" * 70)

    total_pre = sum(v["pre"] for v in patient_totals.values())
    total_post = sum(v["post"] for v in patient_totals.values())
    total_all = total_pre + total_post
    usable = sum(1 for v in patient_totals.values() if v["pre"] > 0 and v["post"] > 0)
    pre_only = sum(1 for v in patient_totals.values() if v["pre"] > 0 and v["post"] == 0)
    post_only = sum(1 for v in patient_totals.values() if v["pre"] == 0 and v["post"] > 0)

    print(f"\n  Total beats: {total_all} (pre={total_pre}, post={total_post})")
    print(f"  Patients with pre+post: {usable}/40")
    print(f"  Pre-only: {pre_only}, Post-only: {post_only}")
    print(f"\n  Avg beats/patient: pre={total_pre/len(patients):.1f}, post={total_post/len(patients):.1f}")

    # ─── Beat duration verification ──────────────────────────────────
    print(f"\n  Beat format: {BEAT_SAMPLES} samples @ {SAMPLE_RATE}Hz = {BEAT_SAMPLES/SAMPLE_RATE*1000:.0f}ms")

    # ─── Compare with original MATLAB beats ──────────────────────────
    print("\n" + "=" * 70)
    print("  Comparison with Original MATLAB Singlebeats")
    print("=" * 70)

    # Load original counts from the patient_mapping
    from shared.data.patient_mapping import WHISTLE_MAPPING, DISCONTINUOUS_MAPPING, COMBINED_MAPPING

    matlab_base = PROJECT_ROOT / "data" / "data" / "singlebeat"

    print(f"\n  {'Subset':<15} {'MATLAB pre':>10} {'MATLAB post':>11} {'Python pre':>10} {'Python post':>11}")
    print("  " + "-" * 60)

    for subset_name, mapping, mat_subdir in [
        ("Whistle", WHISTLE_MAPPING, "whistle"),
        ("Discontinuous", DISCONTINUOUS_MAPPING, "discontinuous"),
    ]:
        # Count MATLAB beats
        mat_pre_dir = matlab_base / mat_subdir / "pre"
        mat_post_dir = matlab_base / mat_subdir / "post"
        mat_pre = len([f for f in os.listdir(mat_pre_dir)
                       if f.endswith(".mat")]) if mat_pre_dir.exists() else 0
        mat_post = len([f for f in os.listdir(mat_post_dir)
                        if f.endswith(".mat")]) if mat_post_dir.exists() else 0

        # Count Python beats for same patients
        py_pre = sum(patient_totals.get(name, {}).get("pre", 0)
                     for name in mapping.values())
        py_post = sum(patient_totals.get(name, {}).get("post", 0)
                      for name in mapping.values())

        print(f"  {subset_name:<15} {mat_pre:>10} {mat_post:>11} {py_pre:>10} {py_post:>11}")

    # Combined
    mat_pre_all = len([f for f in os.listdir(matlab_base / "pre") if f.endswith(".mat")])
    mat_post_all = len([f for f in os.listdir(matlab_base / "post") if f.endswith(".mat")])
    # For combined, count Python beats for combined patients only
    py_pre_c = sum(patient_totals.get(name, {}).get("pre", 0)
                   for name in COMBINED_MAPPING.values())
    py_post_c = sum(patient_totals.get(name, {}).get("post", 0)
                    for name in COMBINED_MAPPING.values())

    print(f"  {'Combined(16)':<15} {mat_pre_all:>10} {mat_post_all:>11} {py_pre_c:>10} {py_post_c:>11}")

    # All 40
    print(f"  {'All 40':<15} {'N/A':>10} {'N/A':>11} {total_pre:>10} {total_post:>11}")

    # ─── Per-patient detail for originally used patients ──────────────
    print(f"\n  Per-patient detail (original 16 combined patients):")
    print(f"  {'S#':<4} {'Patient':<28} {'MAT':>4} {'PY pre':>7} {'PY post':>8}")
    print("  " + "-" * 55)
    for s_num in sorted(COMBINED_MAPPING.keys(), key=lambda x: int(x[1:])):
        name = COMBINED_MAPPING[s_num]
        pt = patient_totals.get(name, {"pre": 0, "post": 0})
        print(f"  {s_num:<4} {name:<28} {'---':>4} {pt['pre']:>7} {pt['post']:>8}")

    # Save summary JSON
    summary = {
        "total_beats": total_all,
        "total_pre": total_pre,
        "total_post": total_post,
        "usable_patients": usable,
        "beat_samples": BEAT_SAMPLES,
        "sample_rate": SAMPLE_RATE,
        "sqi_thresholds": {"snr": SNR_MIN, "periodicity": PER_MIN, "rms": RMS_MIN},
        "patient_totals": patient_totals,
    }
    with open(OUTPUT_DIR / "segmentation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved to: {OUTPUT_DIR}")
    print("  Done!")


if __name__ == "__main__":
    main()
