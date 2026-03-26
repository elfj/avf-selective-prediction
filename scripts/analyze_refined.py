"""
Refined analysis after error diagnosis:
1. Exclude patients with < 5 beats in either condition
2. Use spectral delta as confidence metric for selective prediction
3. Sub-group analysis: Discontinuous vs All
"""
import sys, io, json, os, csv
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
from scipy import signal as sig
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from pathlib import Path

PROJECT = Path("H:/Dropbox/00-0Claude/Claude_廔管阻塞")
sys.path.insert(0, str(PROJECT))

beats_dir = PROJECT / "results" / "beats"
from shared.data.patient_mapping import DISCONTINUOUS_MAPPING

SR = 4000
MIN_BEATS = 5  # minimum beats per condition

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
    cum = np.cumsum(psd)
    rolloff_idx = np.searchsorted(cum, 0.85 * cum[-1])
    rolloff = freqs[min(rolloff_idx, len(freqs)-1)]
    return np.array(bp + [centroid, entropy, rms, zcr, kurt, skew, peak_rms, rolloff])

def compute_spectral_delta(patient_path):
    """Compute mean absolute spectral difference between pre and post."""
    data = np.load(str(patient_path))
    if "pre" not in data or "post" not in data:
        return 0.0

    def mean_spectrum(beats):
        specs = []
        for beat in beats:
            freqs, psd = sig.welch(beat, fs=SR, nperseg=min(256, len(beat)))
            tp = max(np.sum(psd), 1e-20)
            specs.append(psd / tp)
        return np.mean(specs, axis=0), freqs

    pre_spec, freqs = mean_spectrum(data["pre"])
    post_spec, _ = mean_spectrum(data["post"])

    # Total absolute difference across all frequency bins
    delta = np.sum(np.abs(pre_spec - post_spec))
    return float(delta)

def run_loo(patient_list, X, y, patients):
    """Run LOO-CV with LogReg, return per-fold results with probabilities."""
    results = []
    for test_pat in patient_list:
        tr = (patients != test_pat) & np.isin(patients, patient_list)
        te = patients == test_pat
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_te = scaler.transform(X[te])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(X_tr, y[tr])
        preds = clf.predict(X_te)
        probs = clf.predict_proba(X_te)[:, 1]
        y_te = y[te]
        acc = (preds == y_te).mean()
        n_pre = (y_te==1).sum()
        n_post = (y_te==0).sum()
        results.append({
            "patient": test_pat, "acc": float(acc),
            "pre_acc": float(((preds==1)&(y_te==1)).sum()/n_pre) if n_pre>0 else 0,
            "post_acc": float(((preds==0)&(y_te==0)).sum()/n_post) if n_post>0 else 0,
            "probs": probs, "labels": y_te, "preds": preds,
        })
    return results

def selective_prediction_with_spectral_confidence(loo_results, spectral_deltas):
    """Use spectral delta as patient-level confidence instead of model probability."""

    # Collect all beats with patient-level confidence
    all_correct = []
    all_confidence = []

    for fold in loo_results:
        pat = fold["patient"]
        conf = spectral_deltas.get(pat, 0)
        correct = (fold["preds"] == fold["labels"]).astype(float)
        for c in correct:
            all_correct.append(c)
            all_confidence.append(conf)

    all_correct = np.array(all_correct)
    all_confidence = np.array(all_confidence)

    # Sort by confidence (descending)
    order = np.argsort(-all_confidence)
    sorted_correct = all_correct[order]

    results = []
    for pct in range(5, 101, 5):
        n = int(len(all_correct) * pct / 100)
        if n == 0: continue
        acc = sorted_correct[:n].mean()
        results.append({"coverage": pct, "accuracy": float(acc * 100), "n": n})

    return results

def main():
    # ─── Load all data ────────────────────────────────────────────────
    all_X, all_y, all_patients = [], [], []
    patient_beat_counts = {}

    for f in sorted(beats_dir.glob("*.npz")):
        data = np.load(str(f)); p = f.stem
        n_pre = len(data["pre"]) if "pre" in data else 0
        n_post = len(data["post"]) if "post" in data else 0
        patient_beat_counts[p] = (n_pre, n_post)

        if n_pre < MIN_BEATS or n_post < MIN_BEATS:
            continue

        for beat in data["pre"]:
            all_X.append(extract_features(beat)); all_y.append(1); all_patients.append(p)
        for beat in data["post"]:
            all_X.append(extract_features(beat)); all_y.append(0); all_patients.append(p)

    X = np.array(all_X); y = np.array(all_y); patients = np.array(all_patients)
    unique = sorted(set(all_patients))

    # Report exclusions
    excluded = [p for p, (pre, post) in patient_beat_counts.items()
                if pre < MIN_BEATS or post < MIN_BEATS]

    print("=" * 80)
    print(f"  Refined Analysis (min {MIN_BEATS} beats/condition)")
    print("=" * 80)
    print(f"\n  Excluded ({len(excluded)}):")
    for p in excluded:
        pre, post = patient_beat_counts[p]
        print(f"    {p}: pre={pre}, post={post}")
    print(f"\n  Included: {len(unique)} patients, {len(X)} beats (pre={sum(y==1)}, post={sum(y==0)})")

    # ─── Compute spectral deltas ──────────────────────────────────────
    spectral_deltas = {}
    for p in unique:
        spectral_deltas[p] = compute_spectral_delta(beats_dir / f"{p}.npz")

    # ─── Discontinuous subset ─────────────────────────────────────────
    disc_patients = [p for p in unique if p in set(DISCONTINUOUS_MAPPING.values())]

    # ─── Run LOO for each subset ──────────────────────────────────────
    subsets = {
        f"All {len(unique)}": unique,
        f"Discontinuous {len(disc_patients)}": disc_patients,
    }

    for subset_name, patient_list in subsets.items():
        print(f"\n{'='*80}")
        print(f"  Subset: {subset_name}")
        print("=" * 80)

        loo = run_loo(patient_list, X, y, patients)

        # Overall metrics
        total_correct = sum(int(f["acc"] * len(f["labels"])) for f in loo)
        total_beats = sum(len(f["labels"]) for f in loo)
        overall = total_correct / total_beats * 100
        accs = [f["acc"] for f in loo]
        sens = np.mean([f["pre_acc"] for f in loo]) * 100
        spec = np.mean([f["post_acc"] for f in loo]) * 100

        print(f"\n  Overall: {overall:.1f}%  Mean: {np.mean(accs)*100:.1f}%+/-{np.std(accs)*100:.1f}%")
        print(f"  Sensitivity: {sens:.1f}%  Specificity: {spec:.1f}%")

        # ─── Selective prediction: model prob vs spectral delta ───────
        print(f"\n  Coverage-Accuracy Comparison:")
        print(f"  {'Cov':>5} {'ModelProb':>10} {'SpectDelta':>11}")
        print(f"  {'-'*30}")

        # Model probability based
        all_probs = np.concatenate([f["probs"] for f in loo])
        all_labels = np.concatenate([f["labels"] for f in loo])
        all_preds_arr = np.concatenate([f["preds"] for f in loo])
        model_conf = np.abs(all_probs - 0.5) * 2
        model_correct = (all_preds_arr == all_labels).astype(float)

        order_m = np.argsort(-model_conf)
        sorted_m = model_correct[order_m]

        # Spectral delta based
        sp_results = selective_prediction_with_spectral_confidence(loo, spectral_deltas)

        for pct in [20, 40, 60, 80, 100]:
            n = int(len(all_probs) * pct / 100)
            acc_model = sorted_m[:n].mean() * 100 if n > 0 else 0
            sp_entry = next((s for s in sp_results if s["coverage"] == pct), None)
            acc_sp = sp_entry["accuracy"] if sp_entry else 0
            better = "<<< SPEC" if acc_sp > acc_model + 1 else ("<<< MODEL" if acc_model > acc_sp + 1 else "")
            print(f"  {pct:>4}% {acc_model:>9.1f}% {acc_sp:>10.1f}% {better}")

        # ─── AUARC ───────────────────────────────────────────────────
        coverages_m = []; accs_m = []
        coverages_s = []; accs_s = []
        for pct in range(5, 101, 5):
            n = int(len(all_probs) * pct / 100)
            if n > 0:
                coverages_m.append(pct/100)
                accs_m.append(sorted_m[:n].mean())
            sp_entry = next((s for s in sp_results if s["coverage"] == pct), None)
            if sp_entry:
                coverages_s.append(pct/100)
                accs_s.append(sp_entry["accuracy"]/100)

        try:
            auarc_model = float(np.trapezoid(accs_m, coverages_m))
            auarc_spec = float(np.trapezoid(accs_s, coverages_s))
        except:
            auarc_model = float(np.trapz(accs_m, coverages_m))
            auarc_spec = float(np.trapz(accs_s, coverages_s))

        print(f"\n  AUARC: model_prob={auarc_model:.4f}  spectral_delta={auarc_spec:.4f}")

        # ─── Per-patient detail ───────────────────────────────────────
        print(f"\n  Per-patient (sorted by spectral delta):")
        print(f"  {'Patient':<28s} {'Acc':>6} {'SpDelta':>8} {'Zone'}")
        print(f"  {'-'*55}")

        # Determine zone thresholds based on spectral delta distribution
        deltas = sorted([spectral_deltas[p] for p in patient_list], reverse=True)
        t_high = np.percentile(deltas, 66)  # top 1/3
        t_low = np.percentile(deltas, 33)   # bottom 1/3

        zone_accs = {"A": [], "B": [], "C": []}
        for fold in sorted(loo, key=lambda f: -spectral_deltas[f["patient"]]):
            pat = fold["patient"]
            sd = spectral_deltas[pat]
            zone = "A" if sd >= t_high else ("B" if sd >= t_low else "C")
            zone_accs[zone].append(fold["acc"])
            print(f"  {pat:<28s} {fold['acc']*100:5.1f}% {sd:>7.4f}  {zone}")

        print(f"\n  Spectral Delta Zones (thresholds: A>={t_high:.4f}, B>={t_low:.4f}):")
        for z in ["A", "B", "C"]:
            if zone_accs[z]:
                print(f"    Zone {z}: n={len(zone_accs[z]):2d}  acc={np.mean(zone_accs[z])*100:5.1f}%+/-{np.std(zone_accs[z])*100:5.1f}%")

    print("\n  Done!")


if __name__ == "__main__":
    main()
