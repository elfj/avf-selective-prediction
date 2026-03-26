"""
Phase 1: SQI Analysis — Analyze all 332 WAV files from 40 patients.

Outputs:
  1. Per-file SQI metrics (CSV)
  2. Per-patient summary
  3. Cross-validation with DatasetSummary human annotations
  4. Final usable patient count
"""

from __future__ import annotations

import csv
import os
import sys
import wave
from pathlib import Path

import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from shared.sqi.metrics import compute_all_metrics, sqi_pass

# ─── Config ───────────────────────────────────────────────────────────
SOUND_DIR = PROJECT_ROOT / "data" / "data" / "@sound" / "sound_file"
OUTPUT_DIR = PROJECT_ROOT / "results" / "sqi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Load a WAV file and return (audio_float64_normalized, sample_rate)."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
        audio /= 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float64)
        audio /= 2147483648.0
    elif sampwidth == 1:
        audio = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        audio = (audio - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")

    # If stereo, take first channel
    if n_channels > 1:
        audio = audio[::n_channels]

    return audio, sr


def parse_file_info(patient_dir: str, filename: str) -> dict:
    """Extract metadata from filename.

    Examples: pre_A.wav, post_Trk2.wav, pre_1st_Trk1.wav
    """
    name = filename.replace(".wav", "")
    parts = name.split("_")

    condition = "pre" if parts[0] == "pre" else "post"

    # Location: A (arterial), V (venous), Trk# (other)
    location = parts[-1] if len(parts) >= 2 else "unknown"

    return {
        "patient": patient_dir,
        "filename": filename,
        "condition": condition,
        "location": location,
    }


def main():
    print("=" * 70)
    print("  Phase 1: SQI Analysis — 40 patients × 332 WAV files")
    print("=" * 70)
    print()

    patients = sorted(os.listdir(SOUND_DIR))
    print(f"Found {len(patients)} patient directories")
    print()

    # ─── Analyze all files ────────────────────────────────────────────
    all_results = []

    for pi, patient in enumerate(patients):
        patient_dir = SOUND_DIR / patient
        wavs = sorted(f for f in os.listdir(patient_dir) if f.endswith(".wav"))

        for wav_name in wavs:
            wav_path = patient_dir / wav_name
            info = parse_file_info(patient, wav_name)

            try:
                audio, sr = load_wav(wav_path)
                metrics = compute_all_metrics(audio, sr)
                passed = sqi_pass(metrics)

                result = {
                    **info,
                    "sr": sr,
                    "duration": len(audio) / sr,
                    "snr": metrics["snr"],
                    "periodicity": metrics["periodicity"],
                    "rms": metrics["rms"],
                    "spectral_entropy": metrics["spectral_entropy"],
                    "sqi_pass": passed,
                }
            except Exception as e:
                result = {
                    **info,
                    "sr": 0,
                    "duration": 0,
                    "snr": 0,
                    "periodicity": 0,
                    "rms": 0,
                    "spectral_entropy": 1,
                    "sqi_pass": False,
                    "error": str(e),
                }

            all_results.append(result)

        # Progress
        n_pass = sum(1 for r in all_results if r.get("patient") == patient and r["sqi_pass"])
        n_total = len(wavs)
        print(f"  [{pi+1:2d}/{len(patients)}] {patient:<30s} "
              f"{n_pass}/{n_total} passed")

    # ─── Save per-file CSV ────────────────────────────────────────────
    csv_path = OUTPUT_DIR / "sqi_per_file.csv"
    fieldnames = ["patient", "filename", "condition", "location",
                  "sr", "duration", "snr", "periodicity", "rms",
                  "spectral_entropy", "sqi_pass"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nPer-file results saved: {csv_path}")

    # ─── Per-patient summary ──────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  Per-Patient Summary")
    print("=" * 70)
    print(f"\n{'Patient':<30s} {'PreOK':>5} {'PreNG':>5} {'PstOK':>5} {'PstNG':>5} "
          f"{'BestPreSNR':>10} {'BestPrePer':>10} {'Status':<12}")
    print("-" * 100)

    patient_summary = {}
    for patient in patients:
        p_results = [r for r in all_results if r["patient"] == patient]
        pre_pass = [r for r in p_results if r["condition"] == "pre" and r["sqi_pass"]]
        pre_fail = [r for r in p_results if r["condition"] == "pre" and not r["sqi_pass"]]
        post_pass = [r for r in p_results if r["condition"] == "post" and r["sqi_pass"]]
        post_fail = [r for r in p_results if r["condition"] == "post" and not r["sqi_pass"]]

        # Best pre SNR and periodicity
        pre_all = [r for r in p_results if r["condition"] == "pre"]
        post_all = [r for r in p_results if r["condition"] == "post"]
        best_pre_snr = max((r["snr"] for r in pre_all), default=0)
        best_pre_per = max((r["periodicity"] for r in pre_all), default=0)
        best_post_snr = max((r["snr"] for r in post_all), default=0)
        best_post_per = max((r["periodicity"] for r in post_all), default=0)

        # Determine usability
        has_pre = len(pre_pass) > 0
        has_post = len(post_pass) > 0

        if has_pre and has_post:
            status = "USABLE"
        elif has_post and not has_pre:
            status = "POST_ONLY"
        elif has_pre and not has_post:
            status = "PRE_ONLY"
        else:
            status = "UNUSABLE"

        patient_summary[patient] = {
            "pre_pass": len(pre_pass),
            "pre_fail": len(pre_fail),
            "post_pass": len(post_pass),
            "post_fail": len(post_fail),
            "best_pre_snr": best_pre_snr,
            "best_pre_per": best_pre_per,
            "best_post_snr": best_post_snr,
            "best_post_per": best_post_per,
            "status": status,
        }

        print(f"{patient:<30s} {len(pre_pass):>5} {len(pre_fail):>5} "
              f"{len(post_pass):>5} {len(post_fail):>5} "
              f"{best_pre_snr:>10.1f} {best_pre_per:>10.3f} {status:<12}")

    # ─── Save patient summary CSV ─────────────────────────────────────
    summary_path = OUTPUT_DIR / "sqi_per_patient.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["patient", "pre_pass", "pre_fail", "post_pass", "post_fail",
                         "best_pre_snr", "best_pre_per", "best_post_snr", "best_post_per",
                         "status"])
        for patient, s in patient_summary.items():
            writer.writerow([patient, s["pre_pass"], s["pre_fail"],
                             s["post_pass"], s["post_fail"],
                             f"{s['best_pre_snr']:.2f}", f"{s['best_pre_per']:.4f}",
                             f"{s['best_post_snr']:.2f}", f"{s['best_post_per']:.4f}",
                             s["status"]])
    print(f"\nPatient summary saved: {summary_path}")

    # ─── Final statistics ─────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  Final Statistics")
    print("=" * 70)

    total_files = len(all_results)
    total_pass = sum(1 for r in all_results if r["sqi_pass"])
    total_fail = total_files - total_pass

    usable = sum(1 for s in patient_summary.values() if s["status"] == "USABLE")
    post_only = sum(1 for s in patient_summary.values() if s["status"] == "POST_ONLY")
    pre_only = sum(1 for s in patient_summary.values() if s["status"] == "PRE_ONLY")
    unusable = sum(1 for s in patient_summary.values() if s["status"] == "UNUSABLE")

    print(f"\n  Files:    {total_pass}/{total_files} passed SQI ({total_pass/total_files*100:.1f}%)")
    print(f"  Patients: {usable} USABLE (pre+post) | {post_only} POST_ONLY | {pre_only} PRE_ONLY | {unusable} UNUSABLE")
    print(f"\n  → {usable} patients available for pre vs post classification")
    print(f"  → {usable + post_only + pre_only} patients have at least one usable condition")

    # ─── Per-condition breakdown ──────────────────────────────────────
    pre_results = [r for r in all_results if r["condition"] == "pre"]
    post_results = [r for r in all_results if r["condition"] == "post"]
    pre_pass_n = sum(1 for r in pre_results if r["sqi_pass"])
    post_pass_n = sum(1 for r in post_results if r["sqi_pass"])

    print(f"\n  Pre-PTA files:  {pre_pass_n}/{len(pre_results)} passed ({pre_pass_n/len(pre_results)*100:.1f}%)")
    print(f"  Post-PTA files: {post_pass_n}/{len(post_results)} passed ({post_pass_n/len(post_results)*100:.1f}%)")

    # ─── SQI metric distributions ────────────────────────────────────
    print("\n  SQI Metric Distributions:")
    for metric in ["snr", "periodicity", "rms", "spectral_entropy"]:
        vals = [r[metric] for r in all_results]
        print(f"    {metric:>18s}: min={min(vals):.3f}  median={np.median(vals):.3f}  "
              f"max={max(vals):.3f}  std={np.std(vals):.3f}")

    print("\n  Done!")
    return all_results, patient_summary


if __name__ == "__main__":
    main()
