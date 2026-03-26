"""
Combine ensemble predictions with spectral delta confidence.

Strategies:
1. Ensemble prob confidence only
2. Spectral delta confidence only
3. Combined: ensemble prob × spectral delta (hybrid)
4. Two-stage: spectral delta gates → ensemble decides
"""
import sys, io, json, os, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
from scipy import signal as sig
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from pathlib import Path

PROJECT = Path("H:/Dropbox/00-0Claude/Claude_廔管阻塞")
sys.path.insert(0, str(PROJECT))

BEATS_DIR = PROJECT / "results" / "beats"
SR = 4000; MIN_BEATS = 5

from shared.data.patient_mapping import DISCONTINUOUS_MAPPING
disc_set = set(DISCONTINUOUS_MAPPING.values())

# ─── Feature extraction ──────────────────────────────────────────────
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
    skew = float(np.mean((beat-beat.mean())**3)/max(np.std(beat)**3, 1e-20))
    peak_rms = float(np.max(np.abs(beat)) / max(rms, 1e-20))
    cum = np.cumsum(psd); ri = np.searchsorted(cum, 0.85*cum[-1])
    rolloff = freqs[min(ri, len(freqs)-1)]
    return np.array(bp + [centroid, entropy, rms, zcr, kurt, skew, peak_rms, rolloff])

def compute_spectral_delta(patient_path):
    data = np.load(str(patient_path))
    if "pre" not in data or "post" not in data: return 0.0
    def ms(beats):
        specs = []
        for b in beats:
            f, p = sig.welch(b, fs=SR, nperseg=min(256, len(b)))
            specs.append(p / max(np.sum(p), 1e-20))
        return np.mean(specs, axis=0)
    return float(np.sum(np.abs(ms(data["pre"]) - ms(data["post"]))))

# ─── Load data ────────────────────────────────────────────────────────
beats_all, labels_all, patients_all, feats_all = [], [], [], []
for f in sorted(BEATS_DIR.glob("*.npz")):
    data = np.load(str(f)); p = f.stem
    n_pre = len(data["pre"]) if "pre" in data else 0
    n_post = len(data["post"]) if "post" in data else 0
    if n_pre < MIN_BEATS or n_post < MIN_BEATS: continue
    for cond, lbl in [("pre",1),("post",0)]:
        if cond not in data: continue
        for b in data[cond]:
            beats_all.append(b); labels_all.append(lbl)
            patients_all.append(p); feats_all.append(extract_features(b))

X = np.array(feats_all); y = np.array(labels_all); patients = np.array(patients_all)
unique = sorted(set(patients_all))
print(f"Data: {len(X)} beats, {len(unique)} patients")

# Compute spectral deltas
spec_deltas = {p: compute_spectral_delta(BEATS_DIR / f"{p}.npz") for p in unique}
print(f"Spectral deltas: min={min(spec_deltas.values()):.3f} max={max(spec_deltas.values()):.3f}")

# ─── Run LOO with LogReg + GBM (ensemble base models available locally) ──
print("\nRunning LOO (LogReg + GBM)...")
fold_results = {}

for fi, tp in enumerate(unique):
    tr = patients != tp; te = patients == tp
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[tr]); X_te = scaler.transform(X[te])

    # LogReg
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(X_tr, y[tr])
    prob_lr = lr.predict_proba(X_te)[:, 1]

    # GBM
    gbm = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gbm.fit(X_tr, y[tr])
    prob_gbm = gbm.predict_proba(X_te)[:, 1]

    # Ensemble average (LR + GBM as proxy; GPU had CNN+ResNet too)
    prob_ens = (prob_lr + prob_gbm) / 2

    fold_results[tp] = {
        "labels": y[te],
        "prob_lr": prob_lr,
        "prob_gbm": prob_gbm,
        "prob_ens": prob_ens,
        "spec_delta": spec_deltas[tp],
    }

# ─── Build confidence metrics ─────────────────────────────────────────

# Flatten all beats
all_probs_ens = np.concatenate([f["prob_ens"] for f in fold_results.values()])
all_labels = np.concatenate([f["labels"] for f in fold_results.values()])
all_preds = (all_probs_ens >= 0.5).astype(int)
all_correct = (all_preds == all_labels).astype(float)

# Per-beat patient identity
all_patients_flat = []
for tp in unique:
    all_patients_flat.extend([tp] * len(fold_results[tp]["labels"]))
all_patients_flat = np.array(all_patients_flat)

# Confidence 1: Model probability
conf_model = np.abs(all_probs_ens - 0.5) * 2

# Confidence 2: Spectral delta (patient-level, broadcast to beats)
conf_spectral = np.array([spec_deltas[p] for p in all_patients_flat])

# Confidence 3: Hybrid = model_prob × spectral_delta (normalized)
conf_spectral_norm = (conf_spectral - conf_spectral.min()) / max(conf_spectral.max() - conf_spectral.min(), 1e-10)
conf_hybrid = conf_model * conf_spectral_norm

# Confidence 4: Weighted hybrid (more weight to spectral)
conf_weighted = 0.3 * conf_model + 0.7 * conf_spectral_norm

# Confidence 5: Spectral delta × agreement across models
# Agreement = |prob_lr - prob_gbm| inversely (small = agree)
all_prob_lr = np.concatenate([f["prob_lr"] for f in fold_results.values()])
all_prob_gbm = np.concatenate([f["prob_gbm"] for f in fold_results.values()])
model_agreement = 1.0 - np.abs(all_prob_lr - all_prob_gbm)
conf_agree_spectral = model_agreement * conf_spectral_norm

# ─── Evaluate all confidence metrics ──────────────────────────────────
print(f"\n{'='*90}")
print("  Coverage-Accuracy for Different Confidence Metrics")
print("=" * 90)

metrics = {
    "Model Prob": conf_model,
    "Spectral Delta": conf_spectral,
    "Hybrid (prob x spec)": conf_hybrid,
    "Weighted (0.3p+0.7s)": conf_weighted,
    "Agreement x Spectral": conf_agree_spectral,
}

# Header
cov_points = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
print(f"\n  {'Metric':<25s}", end="")
for c in cov_points:
    print(f" {c:>5}%", end="")
print(f" {'AUARC':>7}")
print("  " + "-" * (25 + 7 * len(cov_points) + 8))

best_auarc = 0; best_name = ""

for name, conf in metrics.items():
    order = np.argsort(-conf)
    sc = all_correct[order]

    print(f"  {name:<25s}", end="")
    auarc_covs = []; auarc_accs = []
    for c in cov_points:
        n = int(len(all_correct) * c / 100)
        acc = sc[:n].mean() * 100 if n > 0 else 0
        print(f" {acc:>5.1f}", end="")
        auarc_covs.append(c/100); auarc_accs.append(acc/100)

    try:
        auarc = float(np.trapezoid(auarc_accs, auarc_covs))
    except:
        auarc = float(np.trapz(auarc_accs, auarc_covs))
    print(f" {auarc:>7.4f}")

    if auarc > best_auarc:
        best_auarc = auarc; best_name = name

print(f"\n  Best: {best_name} (AUARC={best_auarc:.4f})")

# ─── Best metric: detailed analysis ──────────────────────────────────
best_conf = metrics[best_name]
print(f"\n{'='*90}")
print(f"  Detailed: {best_name}")
print("=" * 90)

order = np.argsort(-best_conf)
sc = all_correct[order]

print(f"\n  Coverage-Accuracy-Sensitivity-Specificity:")
print(f"  {'Cov':>5} {'Acc':>6} {'Sen':>6} {'Spe':>6} {'N':>5}")
print(f"  {'-'*30}")

for c in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
    n = int(len(all_correct) * c / 100)
    kept_idx = order[:n]
    kept_preds = all_preds[kept_idx]
    kept_labels = all_labels[kept_idx]
    acc = (kept_preds == kept_labels).mean() * 100
    n_pre = (kept_labels == 1).sum()
    n_post = (kept_labels == 0).sum()
    sen = ((kept_preds==1)&(kept_labels==1)).sum() / max(n_pre, 1) * 100
    spe = ((kept_preds==0)&(kept_labels==0)).sum() / max(n_post, 1) * 100
    print(f"  {c:>4}% {acc:>5.1f}% {sen:>5.1f}% {spe:>5.1f}% {n:>5}")

# ─── Patient-level zone analysis with best metric ─────────────────────
print(f"\n{'='*90}")
print(f"  Patient Zones ({best_name})")
print("=" * 90)

# Compute patient-level confidence (mean of beat confidences)
pat_conf = {}
pat_acc = {}
for tp in unique:
    mask = all_patients_flat == tp
    pat_conf[tp] = float(np.mean(best_conf[mask]))
    pat_acc[tp] = float(all_correct[mask].mean())

# Thirds
sorted_pats = sorted(unique, key=lambda p: -pat_conf[p])
n_third = len(sorted_pats) // 3
zone_a = sorted_pats[:n_third + (1 if len(sorted_pats) % 3 > 0 else 0)]
zone_c = sorted_pats[-(n_third + (1 if len(sorted_pats) % 3 > 1 else 0)):]
zone_b = [p for p in sorted_pats if p not in zone_a and p not in zone_c]

print(f"\n  {'Patient':<28s} {'Acc':>6} {'Conf':>7} {'SpDelta':>8} {'Zone':>5} {'Group':>6}")
print(f"  {'-'*65}")

for tp in sorted_pats:
    zone = "A" if tp in zone_a else ("B" if tp in zone_b else "C")
    group = "DISC" if tp in disc_set else "OTHER"
    print(f"  {tp:<28s} {pat_acc[tp]*100:5.1f}% {pat_conf[tp]:>6.3f} {spec_deltas[tp]:>7.4f} {zone:>5} {group:>6}")

for z_name, z_list in [("A (auto)", zone_a), ("B (review)", zone_b), ("C (refer)", zone_c)]:
    accs = [pat_acc[p] for p in z_list]
    print(f"\n  Zone {z_name}: n={len(z_list):2d}  acc={np.mean(accs)*100:5.1f}%+/-{np.std(accs)*100:5.1f}%  "
          f"range=[{np.min(accs)*100:.0f}%, {np.max(accs)*100:.0f}%]")

# ─── Discontinuous sub-group with best metric ────────────────────────
disc_in = [p for p in unique if p in disc_set]
if len(disc_in) >= 3:
    print(f"\n{'='*90}")
    print(f"  Discontinuous Sub-group ({len(disc_in)} patients)")
    print("=" * 90)

    disc_mask = np.isin(all_patients_flat, disc_in)
    disc_correct = all_correct[disc_mask]
    disc_conf = best_conf[disc_mask]
    disc_preds = all_preds[disc_mask]
    disc_labels = all_labels[disc_mask]

    overall = disc_correct.mean() * 100
    print(f"  Overall: {overall:.1f}%")

    order_d = np.argsort(-disc_conf)
    sc_d = disc_correct[order_d]
    for c in [20, 40, 60, 80, 100]:
        n = int(len(disc_correct) * c / 100)
        acc = sc_d[:n].mean() * 100 if n > 0 else 0
        print(f"  {c}% coverage -> {acc:.1f}%")

print(f"\n  Done!")
PYEOF