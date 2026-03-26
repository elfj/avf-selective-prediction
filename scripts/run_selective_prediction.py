"""
Selective Prediction Analysis — Coverage vs Accuracy curve.

Uses LogReg probability outputs from LOO-CV to build:
1. Coverage-Accuracy curve (reject uncertain predictions)
2. Clinical three-zone decision framework
3. Per-patient reliability scores

Sends results via Telegram.
"""
from __future__ import annotations
import json, os, sys, urllib.request
from pathlib import Path

import numpy as np
from scipy import signal as sig
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BEATS_DIR = PROJECT_ROOT / "results" / "beats"
RESULTS_DIR = PROJECT_ROOT / "results" / "selective"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SR = 4000

def send_telegram(msg):
    try:
        cfg = json.load(open(PROJECT_ROOT / "telegram_config.json"))
        url = f"https://api.telegram.org/bot{cfg['bot_token']}/sendMessage"
        data = json.dumps({"chat_id": cfg["chat_id"], "text": msg}).encode()
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10)
    except Exception:
        pass

def extract_features(beat):
    freqs, psd = sig.welch(beat, fs=SR, nperseg=min(256, len(beat)))
    tp = max(np.sum(psd), 1e-20)
    bands = [(0,50),(50,100),(100,200),(200,500),(500,1000),(1000,2000)]
    bp = [np.sum(psd[(freqs>=lo)&(freqs<hi)])/tp for lo,hi in bands]
    centroid = np.sum(freqs*psd)/tp
    pn = psd/tp; pn = pn[pn>0]
    entropy = -np.sum(pn*np.log2(pn))
    rms = np.sqrt(np.mean(beat**2))
    zcr = np.sum(np.abs(np.diff(np.sign(beat))))/(2*len(beat))
    kurt = float(np.mean((beat-beat.mean())**4)/max(np.std(beat)**4, 1e-20))
    return np.array(bp + [centroid, entropy, rms, zcr, kurt])

def main():
    print("=" * 70)
    print("  Selective Prediction Analysis")
    print("=" * 70)

    # Load all beats + extract features
    all_X, all_y, all_patients = [], [], []
    for f in sorted(BEATS_DIR.glob("*.npz")):
        data = np.load(str(f))
        patient = f.stem
        if not ("pre" in data and len(data["pre"])>0 and "post" in data and len(data["post"])>0):
            continue
        for beat in data["pre"]:
            all_X.append(extract_features(beat)); all_y.append(1); all_patients.append(patient)
        for beat in data["post"]:
            all_X.append(extract_features(beat)); all_y.append(0); all_patients.append(patient)

    X = np.array(all_X); y = np.array(all_y); patients = np.array(all_patients)
    unique_patients = sorted(set(all_patients))
    print(f"Samples: {len(X)} ({sum(y==1)} pre, {sum(y==0)} post), Patients: {len(unique_patients)}")

    # ─── Full LOO with probability outputs ────────────────────────────
    all_probs = np.zeros(len(X))
    all_preds = np.zeros(len(X), dtype=int)

    patient_results = {}

    for fi, test_pat in enumerate(unique_patients):
        train_mask = patients != test_pat
        test_mask = patients == test_pat

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_mask])
        X_te = scaler.transform(X[test_mask])

        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(X_tr, y[train_mask])

        probs = clf.predict_proba(X_te)[:, 1]  # P(pre/stenosis)
        preds = clf.predict(X_te)
        y_te = y[test_mask]

        all_probs[test_mask] = probs
        all_preds[test_mask] = preds

        acc = (preds == y_te).mean()
        n_pre = (y_te==1).sum(); n_post = (y_te==0).sum()

        # Patient-level majority vote
        patient_pred = 1 if probs.mean() > 0.5 else 0
        # Confidence = distance from 0.5
        patient_confidence = abs(probs.mean() - 0.5)
        patient_true_has_stenosis = 1  # has both pre and post, but as a patient, they DO have stenosis history

        patient_results[test_pat] = {
            "beat_acc": float(acc),
            "n_pre": int(n_pre), "n_post": int(n_post),
            "mean_prob": float(probs.mean()),
            "std_prob": float(probs.std()),
            "confidence": float(patient_confidence),
            "patient_pred": int(patient_pred),
        }

        print(f"  [{fi+1:2d}/{len(unique_patients)}] {test_pat:<28s} "
              f"acc={acc*100:5.1f}% conf={patient_confidence:.3f} "
              f"mean_p={probs.mean():.3f}")

    # ─── Selective Prediction: Coverage vs Accuracy ───────────────────
    print(f"\n{'='*70}")
    print("  Coverage vs Accuracy (beat-level)")
    print("=" * 70)

    # Confidence = |P(pre) - 0.5| * 2 → [0, 1]
    confidences = np.abs(all_probs - 0.5) * 2
    correct = (all_preds == y).astype(float)

    # Sort by confidence (descending)
    order = np.argsort(-confidences)
    sorted_correct = correct[order]
    sorted_conf = confidences[order]

    # Coverage-accuracy curve
    coverage_points = []
    for coverage_pct in range(5, 101, 5):
        n_keep = int(len(X) * coverage_pct / 100)
        if n_keep == 0: continue
        acc = sorted_correct[:n_keep].mean()
        min_conf = sorted_conf[n_keep-1]
        coverage_points.append({
            "coverage": coverage_pct,
            "accuracy": float(acc * 100),
            "min_confidence": float(min_conf),
            "n_samples": n_keep,
        })
        print(f"  Coverage {coverage_pct:3d}%: acc={acc*100:5.1f}% "
              f"(n={n_keep}, min_conf={min_conf:.3f})")

    # ─── Three-Zone Clinical Framework ────────────────────────────────
    print(f"\n{'='*70}")
    print("  Three-Zone Clinical Decision Framework")
    print("=" * 70)

    # Zone A: High confidence → auto-decide (confidence > 0.6)
    # Zone B: Medium confidence → flag for review (0.3 < conf < 0.6)
    # Zone C: Low confidence → refer to specialist (conf < 0.3)

    zones = {
        "A_auto": confidences >= 0.6,
        "B_review": (confidences >= 0.3) & (confidences < 0.6),
        "C_refer": confidences < 0.3,
    }

    for zone_name, mask in zones.items():
        n = mask.sum()
        if n == 0:
            print(f"  {zone_name}: 0 beats")
            continue
        acc = correct[mask].mean()
        pct = n / len(X) * 100
        print(f"  {zone_name}: {n:4d} beats ({pct:4.1f}%), accuracy={acc*100:5.1f}%")

    # ─── Patient-level Selective Prediction ───────────────────────────
    print(f"\n{'='*70}")
    print("  Patient-level Selective Prediction")
    print("=" * 70)

    # Sort patients by confidence
    sorted_patients = sorted(patient_results.items(), key=lambda x: -x[1]["confidence"])

    print(f"\n  {'Patient':<28s} {'Acc':>6} {'Conf':>6} {'Zone':>6}")
    print("  " + "-" * 50)

    zone_a_patients = []
    zone_b_patients = []
    zone_c_patients = []

    for pat, res in sorted_patients:
        conf = res["confidence"]
        zone = "A" if conf >= 0.3 else ("B" if conf >= 0.15 else "C")
        if zone == "A": zone_a_patients.append((pat, res))
        elif zone == "B": zone_b_patients.append((pat, res))
        else: zone_c_patients.append((pat, res))
        print(f"  {pat:<28s} {res['beat_acc']*100:5.1f}% {conf:.3f} {zone:>6}")

    # Zone-level patient accuracy
    for zone_name, zone_pats in [("A (auto)", zone_a_patients),
                                  ("B (review)", zone_b_patients),
                                  ("C (refer)", zone_c_patients)]:
        if not zone_pats:
            print(f"\n  Zone {zone_name}: 0 patients")
            continue
        accs = [r["beat_acc"] for _, r in zone_pats]
        print(f"\n  Zone {zone_name}: {len(zone_pats)} patients, "
              f"mean acc={np.mean(accs)*100:.1f}%+/-{np.std(accs)*100:.1f}%")

    # ─── AUARC (Area Under Accuracy-Rejection Curve) ─────────────────
    # Higher = better selective prediction
    coverages = np.array([cp["coverage"]/100 for cp in coverage_points])
    accuracies = np.array([cp["accuracy"]/100 for cp in coverage_points])
    # np.trapz was removed in numpy 2.x, use np.trapezoid or manual
    try:
        auarc = float(np.trapezoid(accuracies, coverages))
    except AttributeError:
        auarc = float(np.trapz(accuracies, coverages))
    print(f"\n  AUARC: {auarc:.4f} (higher is better, random={0.5:.4f})")

    # ─── Save results ─────────────────────────────────────────────────
    results = {
        "overall_accuracy": float(correct.mean() * 100),
        "auarc": auarc,
        "coverage_accuracy": coverage_points,
        "three_zone_beat": {
            z: {"n": int(m.sum()), "accuracy": float(correct[m].mean()*100) if m.sum()>0 else 0}
            for z, m in zones.items()
        },
        "patient_results": patient_results,
        "patient_zones": {
            "A": [p for p, _ in zone_a_patients],
            "B": [p for p, _ in zone_b_patients],
            "C": [p for p, _ in zone_c_patients],
        },
    }

    with open(RESULTS_DIR / "selective_prediction_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # ─── Telegram summary ─────────────────────────────────────────────
    msg = (
        f"Selective Prediction Results\n"
        f"Overall: {correct.mean()*100:.1f}%\n"
        f"AUARC: {auarc:.4f}\n\n"
        f"Coverage -> Accuracy:\n"
    )
    for cp in coverage_points:
        if cp["coverage"] in [20, 40, 60, 80, 100]:
            msg += f"  {cp['coverage']}% -> {cp['accuracy']:.1f}%\n"

    msg += f"\nPatient zones:\n"
    msg += f"  A(auto): {len(zone_a_patients)} pts, "
    if zone_a_patients:
        msg += f"acc={np.mean([r['beat_acc'] for _,r in zone_a_patients])*100:.1f}%\n"
    msg += f"  B(review): {len(zone_b_patients)} pts\n"
    msg += f"  C(refer): {len(zone_c_patients)} pts"

    send_telegram(msg)
    print(f"\n  Results saved to: {RESULTS_DIR}")
    print("  Done!")


if __name__ == "__main__":
    main()
