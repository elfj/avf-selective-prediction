"""Patient-level error analysis: which patients/features cause low accuracy."""
import sys, io, json, os, csv
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
from scipy import signal as sig
from pathlib import Path

PROJECT = Path("H:/Dropbox/00-0Claude/Claude_廔管阻塞")
sys.path.insert(0, str(PROJECT))

beats_dir = PROJECT / "results" / "beats"
sqi_dir = PROJECT / "results" / "sqi"

# Load results
with open(PROJECT / "results/results_resnet18_full.json", encoding="utf-8") as f:
    resnet = json.load(f)
with open(PROJECT / "results/phase3_v2_results.json", encoding="utf-8") as f:
    v2 = json.load(f)

# Load SQI
sqi_patient = {}
with open(sqi_dir / "sqi_per_patient.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        sqi_patient[row["patient"]] = row

# Load patient groups
from shared.data.patient_mapping import COMBINED_MAPPING, WHISTLE_MAPPING, DISCONTINUOUS_MAPPING
whistle_set = set(WHISTLE_MAPPING.values())
disc_set = set(DISCONTINUOUS_MAPPING.values())
original_16 = set(COMBINED_MAPPING.values())

def extract_patient_features(patient):
    path = beats_dir / f"{patient}.npz"
    data = np.load(str(path))
    results = {}
    for cond in ["pre", "post"]:
        if cond not in data or len(data[cond]) == 0:
            continue
        beats = data[cond]
        band_powers = []
        rms_vals = []
        for beat in beats:
            freqs, psd = sig.welch(beat, fs=4000, nperseg=min(256, len(beat)))
            tp = max(np.sum(psd), 1e-20)
            bp = {}
            for name, lo, hi in [("low",0,50),("mid",50,200),("high",200,1000)]:
                bp[name] = np.sum(psd[(freqs>=lo)&(freqs<hi)]) / tp
            band_powers.append(bp)
            rms_vals.append(np.sqrt(np.mean(beat**2)))
        results[cond] = {
            "n_beats": len(beats),
            "mean_rms": float(np.mean(rms_vals)),
            "std_rms": float(np.std(rms_vals)),
            "mean_low": float(np.mean([b["low"] for b in band_powers])),
            "mean_mid": float(np.mean([b["mid"] for b in band_powers])),
            "mean_high": float(np.mean([b["high"] for b in band_powers])),
        }
    if "pre" in results and "post" in results:
        results["delta_rms"] = results["pre"]["mean_rms"] - results["post"]["mean_rms"]
        results["delta_low"] = results["pre"]["mean_low"] - results["post"]["mean_low"]
        results["delta_mid"] = results["pre"]["mean_mid"] - results["post"]["mean_mid"]
        results["delta_high"] = results["pre"]["mean_high"] - results["post"]["mean_high"]
        results["beat_ratio"] = results["pre"]["n_beats"] / max(results["post"]["n_beats"], 1)
    return results

# Build analysis table
patient_data = []
for fold in resnet["fold_results"]:
    pat = fold["test_patient"]
    acc_r = fold["beat_acc"]
    lr_fold = next((f for f in v2["logreg"]["folds"] if f["patient"] == pat), None)
    acc_l = lr_fold["acc"] if lr_fold else 0

    sqi = sqi_patient.get(pat, {})
    groups = []
    if pat in whistle_set: groups.append("W")
    if pat in disc_set: groups.append("D")
    if not groups and pat in original_16: groups.append("O16")
    group = "+".join(groups) if groups else "NEW"

    feats = extract_patient_features(pat)
    patient_data.append({
        "patient": pat, "acc_resnet": acc_r, "acc_logreg": acc_l,
        "acc_mean": (acc_r + acc_l) / 2, "group": group,
        "n_pre": feats.get("pre", {}).get("n_beats", 0),
        "n_post": feats.get("post", {}).get("n_beats", 0),
        "best_pre_snr": float(sqi.get("best_pre_snr", 0)),
        "best_pre_per": float(sqi.get("best_pre_per", 0)),
        "delta_rms": feats.get("delta_rms", 0),
        "delta_low": feats.get("delta_low", 0),
        "delta_mid": feats.get("delta_mid", 0),
        "delta_high": feats.get("delta_high", 0),
        "beat_ratio": feats.get("beat_ratio", 0),
        "pre_rms": feats.get("pre", {}).get("mean_rms", 0),
        "post_rms": feats.get("post", {}).get("mean_rms", 0),
    })

patient_data.sort(key=lambda x: x["acc_mean"])

# ─── Full table ───────────────────────────────────────────────────────
print("=" * 120)
print("  Patient-Level Error Analysis (sorted by accuracy)")
print("=" * 120)
print(f"{'Patient':<28s} {'ResNet':>7} {'LogReg':>7} {'Grp':>5} "
      f"{'Pre#':>4} {'Pst#':>4} {'SNR':>5} {'Per':>5} "
      f"{'dRMS':>7} {'dLow':>7} {'dMid':>7} {'dHigh':>7}")
print("-" * 120)

for p in patient_data:
    print(f"{p['patient']:<28s} {p['acc_resnet']*100:6.1f}% {p['acc_logreg']*100:6.1f}% "
          f"{p['group']:>5} {p['n_pre']:>4} {p['n_post']:>4} "
          f"{p['best_pre_snr']:>5.1f} {p['best_pre_per']:>5.3f} "
          f"{p['delta_rms']:>+7.3f} {p['delta_low']:>+7.3f} "
          f"{p['delta_mid']:>+7.3f} {p['delta_high']:>+7.3f}")

# ─── Low vs High comparison ──────────────────────────────────────────
print(f"\n{'='*90}")
print("  Low (<50%) vs High (>75%) Accuracy Patient Comparison")
print("=" * 90)

low = [p for p in patient_data if p["acc_mean"] < 0.50]
high = [p for p in patient_data if p["acc_mean"] > 0.75]
mid = [p for p in patient_data if 0.50 <= p["acc_mean"] <= 0.75]

features = [
    ("n_pre", "Pre beat count"),
    ("n_post", "Post beat count"),
    ("beat_ratio", "Pre/Post ratio"),
    ("best_pre_snr", "Best pre SNR"),
    ("best_pre_per", "Best pre periodicity"),
    ("delta_rms", "dRMS (pre-post)"),
    ("delta_low", "d0-50Hz (pre-post)"),
    ("delta_mid", "d50-200Hz (pre-post)"),
    ("delta_high", "d200-1000Hz (pre-post)"),
    ("pre_rms", "Pre RMS"),
    ("post_rms", "Post RMS"),
]

print(f"\n  {'Feature':<25s} {'Low(<50%,n='+str(len(low))+')':>20} "
      f"{'Mid(50-75%,n='+str(len(mid))+')':>20} {'High(>75%,n='+str(len(high))+')':>20}")
print("  " + "-" * 90)

for key, name in features:
    for grp, label in [(low,"low"),(mid,"mid"),(high,"high")]:
        vals = [p[key] for p in grp]
        if label == "low": lm, ls = np.mean(vals), np.std(vals)
        elif label == "mid": mm, ms = np.mean(vals), np.std(vals)
        else: hm, hs = np.mean(vals), np.std(vals)
    print(f"  {name:<25s} {lm:>8.3f}+/-{ls:<8.3f} {mm:>8.3f}+/-{ms:<8.3f} {hm:>8.3f}+/-{hs:<8.3f}")

# ─── Correlations ─────────────────────────────────────────────────────
print(f"\n{'='*90}")
print("  Feature-Accuracy Correlations (Pearson r)")
print("=" * 90)

accs = np.array([p["acc_mean"] for p in patient_data])
for key, name in features:
    vals = np.array([p[key] for p in patient_data])
    if np.std(vals) > 1e-10:
        corr = np.corrcoef(accs, vals)[0, 1]
        bar = "#" * int(abs(corr) * 30)
        sig_marker = " ***" if abs(corr) > 0.3 else (" **" if abs(corr) > 0.2 else "")
        print(f"  {name:<25s}  r={corr:+.3f}  {bar}{sig_marker}")

# ─── Group analysis ───────────────────────────────────────────────────
print(f"\n{'='*90}")
print("  Accuracy by Patient Group")
print("=" * 90)

groups = {}
for p in patient_data:
    g = p["group"]
    if g not in groups: groups[g] = []
    groups[g].append(p["acc_mean"])

for g in sorted(groups.keys()):
    vals = groups[g]
    print(f"  {g:<10s}: n={len(vals):2d}  acc={np.mean(vals)*100:5.1f}%+/-{np.std(vals)*100:5.1f}%  "
          f"range=[{np.min(vals)*100:.1f}%, {np.max(vals)*100:.1f}%]")

# ─── Key findings ─────────────────────────────────────────────────────
print(f"\n{'='*90}")
print("  KEY FINDINGS")
print("=" * 90)

# Find most predictive feature of accuracy
best_corr = 0; best_feat = ""
for key, name in features:
    vals = np.array([p[key] for p in patient_data])
    if np.std(vals) > 1e-10:
        corr = abs(np.corrcoef(accs, vals)[0, 1])
        if corr > best_corr:
            best_corr = corr; best_feat = name

print(f"\n  1. Most predictive feature of accuracy: {best_feat} (|r|={best_corr:.3f})")

# Low accuracy patients
print(f"\n  2. Worst 5 patients:")
for p in patient_data[:5]:
    print(f"     {p['patient']:<28s} {p['acc_mean']*100:.1f}%  "
          f"dRMS={p['delta_rms']:+.3f} dLow={p['delta_low']:+.3f} "
          f"Pre#={p['n_pre']} Post#={p['n_post']} {p['group']}")

# High accuracy patients
print(f"\n  3. Best 5 patients:")
for p in patient_data[-5:]:
    print(f"     {p['patient']:<28s} {p['acc_mean']*100:.1f}%  "
          f"dRMS={p['delta_rms']:+.3f} dLow={p['delta_low']:+.3f} "
          f"Pre#={p['n_pre']} Post#={p['n_post']} {p['group']}")

# Pre-post spectral difference as predictor
abs_delta = np.array([abs(p["delta_low"]) + abs(p["delta_mid"]) + abs(p["delta_high"]) for p in patient_data])
corr_total_delta = np.corrcoef(accs, abs_delta)[0, 1]
print(f"\n  4. Total spectral delta vs accuracy: r={corr_total_delta:+.3f}")
print(f"     => {'Large pre-post spectral difference predicts higher accuracy' if corr_total_delta > 0 else 'No clear relationship'}")

# Beat count imbalance
ratios = np.array([p["beat_ratio"] for p in patient_data])
balance = np.array([min(r, 1/max(r, 0.01)) for r in ratios])  # closer to 1 = more balanced
corr_balance = np.corrcoef(accs, balance)[0, 1]
print(f"\n  5. Pre/Post beat balance vs accuracy: r={corr_balance:+.3f}")
