"""
GPU Experiment V2 — Fixed issues from V1:
1. MLP: add StandardScaler normalization
2. CNN1D: add time-shift augmentation + wider architecture
3. LogReg: sklearn baseline for ground truth comparison

Runs all 39-fold LOO on GPU.
"""
from __future__ import annotations
import json, os, sys, time, urllib.request
from pathlib import Path

import numpy as np
from scipy import signal as sig
from scipy.ndimage import zoom
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BEATS_DIR = PROJECT_ROOT / "results" / "beats"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase3_v2"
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

# ─── Feature extraction ──────────────────────────────────────────────
def extract_features(beat, sr=SR):
    freqs, psd = sig.welch(beat, fs=sr, nperseg=min(256, len(beat)))
    tp = max(np.sum(psd), 1e-20)
    bands = [(0,50),(50,100),(100,200),(200,500),(500,1000),(1000,2000)]
    bp = [np.sum(psd[(freqs>=lo)&(freqs<hi)])/tp for lo,hi in bands]
    centroid = np.sum(freqs*psd)/tp
    pn = psd/tp; pn = pn[pn>0]
    entropy = -np.sum(pn*np.log2(pn))
    rms = np.sqrt(np.mean(beat**2))
    zcr = np.sum(np.abs(np.diff(np.sign(beat))))/(2*len(beat))
    kurt = float(np.mean((beat-beat.mean())**4)/max(np.std(beat)**4, 1e-20))
    # Additional features
    skew = float(np.mean((beat-beat.mean())**3)/max(np.std(beat)**3, 1e-20))
    peak_to_rms = float(np.max(np.abs(beat)) / max(rms, 1e-20))
    # Spectral rolloff (freq below which 85% energy)
    cum_energy = np.cumsum(psd)
    rolloff_idx = np.searchsorted(cum_energy, 0.85 * cum_energy[-1])
    rolloff = freqs[min(rolloff_idx, len(freqs)-1)]
    return np.array(bp + [centroid, entropy, rms, zcr, kurt, skew, peak_to_rms, rolloff])

# ─── Load all data once ──────────────────────────────────────────────
def load_all_data():
    all_beats, all_labels, all_patients = [], [], []
    for f in sorted(BEATS_DIR.glob("*.npz")):
        data = np.load(str(f)); p = f.stem
        if not ("pre" in data and len(data["pre"])>0 and "post" in data and len(data["post"])>0):
            continue
        for beat in data["pre"]:
            all_beats.append(beat); all_labels.append(1); all_patients.append(p)
        for beat in data["post"]:
            all_beats.append(beat); all_labels.append(0); all_patients.append(p)
    return np.array(all_beats), np.array(all_labels), np.array(all_patients)

# ─── Datasets ────────────────────────────────────────────────────────
class WaveformDataset(Dataset):
    def __init__(self, beats, labels, augment=False):
        self.beats = beats
        self.labels = labels
        self.augment = augment

    def __len__(self): return len(self.beats)

    def __getitem__(self, idx):
        beat = self.beats[idx].copy()
        if self.augment:
            # Random time shift (up to 10%)
            shift = np.random.randint(-len(beat)//10, len(beat)//10)
            beat = np.roll(beat, shift)
            # Random noise
            beat += np.random.randn(len(beat)) * 0.01
            # Random amplitude scaling
            beat *= np.random.uniform(0.8, 1.2)
        t = torch.tensor(beat, dtype=torch.float32).unsqueeze(0)
        return t, self.labels[idx]

# ─── Models ──────────────────────────────────────────────────────────
class CNN1D_v2(nn.Module):
    """Improved 1D CNN with residual connections."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 32, 63, stride=4, padding=31),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2))
        self.conv2 = nn.Sequential(
            nn.Conv1d(32, 64, 31, stride=2, padding=15),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2))
        self.conv3 = nn.Sequential(
            nn.Conv1d(64, 128, 15, stride=1, padding=7),
            nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2))
        self.conv4 = nn.Sequential(
            nn.Conv1d(128, 256, 7, stride=1, padding=3),
            nn.BatchNorm1d(256), nn.ReLU(), nn.AdaptiveAvgPool1d(4))
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256*4, 128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2))

    def forward(self, x):
        x = self.conv1(x); x = self.conv2(x)
        x = self.conv3(x); x = self.conv4(x)
        return self.classifier(x.view(x.size(0), -1))

# ─── Training ────────────────────────────────────────────────────────
def train_and_eval(model, train_loader, test_beats, test_labels, device,
                   n_train, epochs=50, lr=1e-3, class_weight=None):
    if class_weight is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weight.to(device))
    else:
        criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_loss = float("inf"); best_state = None; no_improve = 0
    for ep in range(epochs):
        model.train(); total_loss = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), torch.as_tensor(by, dtype=torch.long).to(device)
            opt.zero_grad(); loss = criterion(model(bx), by)
            loss.backward(); opt.step()
            total_loss += loss.item() * len(by)
        avg = total_loss / n_train; sched.step()
        if avg < best_loss - 1e-4:
            best_loss = avg
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 15: break

    if best_state:
        model.load_state_dict(best_state); model.to(device)

    # Evaluate
    model.eval()
    test_ds = WaveformDataset(test_beats, test_labels, augment=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    all_preds, all_probs = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            out = model(bx.to(device))
            all_preds.extend(torch.argmax(out, 1).cpu().numpy())
            all_probs.extend(torch.softmax(out, 1)[:, 1].cpu().numpy())

    preds = np.array(all_preds); probs = np.array(all_probs)
    correct = (preds == test_labels).sum()
    n_pre = (test_labels==1).sum(); n_post = (test_labels==0).sum()
    return {
        "acc": float(correct/len(test_labels)),
        "pre_acc": float(((preds==1)&(test_labels==1)).sum()/n_pre) if n_pre>0 else 0,
        "post_acc": float(((preds==0)&(test_labels==0)).sum()/n_post) if n_post>0 else 0,
        "probs": probs.tolist(), "preds": preds.tolist(),
        "n_beats": int(len(test_labels)), "epochs": ep+1,
    }


def main():
    torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    beats, labels, patients = load_all_data()
    unique = sorted(set(patients))
    n_folds = len(unique)
    print(f"Data: {len(beats)} beats, {n_folds} patients")

    # Also extract features for LogReg
    print("Extracting hand-crafted features...")
    features = np.array([extract_features(b) for b in beats])
    print(f"Features: {features.shape}")

    send_telegram(f"GPU V2 started: {n_folds}-fold LOO\nModels: logreg, cnn1d_v2\nDevice: {device}")

    all_results = {}

    # ─── 1. LogReg baseline ──────────────────────────────────────────
    print(f"\n{'='*70}\n  Model: LogReg (sklearn)\n{'='*70}")
    lr_folds = []; lr_correct = 0; lr_total = 0; lr_all_probs = np.zeros(len(beats))
    t0 = time.time()

    for fi, tp in enumerate(unique):
        tr = patients != tp; te = patients == tp
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(features[tr])
        X_te = scaler.transform(features[te])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(X_tr, labels[tr])
        preds = clf.predict(X_te); probs = clf.predict_proba(X_te)[:, 1]
        lr_all_probs[te] = probs
        acc = (preds == labels[te]).mean()
        n_pre = (labels[te]==1).sum(); n_post = (labels[te]==0).sum()
        pre_ok = ((preds==1)&(labels[te]==1)).sum()
        post_ok = ((preds==0)&(labels[te]==0)).sum()
        lr_folds.append({"patient": tp, "acc": float(acc),
                         "pre_acc": float(pre_ok/n_pre) if n_pre>0 else 0,
                         "post_acc": float(post_ok/n_post) if n_post>0 else 0,
                         "probs": probs.tolist()})
        lr_correct += (preds==labels[te]).sum(); lr_total += len(labels[te])
        if (fi+1) % 10 == 0:
            print(f"  [{fi+1}/{n_folds}] running={lr_correct/lr_total*100:.1f}%")

    lr_overall = lr_correct/lr_total*100
    lr_mean = np.mean([f["acc"] for f in lr_folds])*100
    lr_std = np.std([f["acc"] for f in lr_folds])*100
    lr_sens = np.mean([f["pre_acc"] for f in lr_folds])*100
    lr_spec = np.mean([f["post_acc"] for f in lr_folds])*100
    print(f"\n  LogReg: {lr_overall:.1f}% (mean={lr_mean:.1f}+/-{lr_std:.1f}) "
          f"Sen={lr_sens:.1f}% Spe={lr_spec:.1f}% [{time.time()-t0:.0f}s]")

    all_results["logreg"] = {
        "overall": lr_overall, "mean": lr_mean, "std": lr_std,
        "sensitivity": lr_sens, "specificity": lr_spec,
        "folds": lr_folds, "all_probs": lr_all_probs.tolist(),
    }

    send_telegram(f"LogReg done: {lr_overall:.1f}% (Sen={lr_sens:.1f}% Spe={lr_spec:.1f}%)")

    # ─── 2. CNN1D v2 with augmentation ───────────────────────────────
    print(f"\n{'='*70}\n  Model: CNN1D_v2 (augmented)\n{'='*70}")
    cnn_folds = []; cnn_correct = 0; cnn_total = 0; cnn_all_probs = np.zeros(len(beats))
    t0 = time.time()

    for fi, tp in enumerate(unique):
        tr = patients != tp; te = patients == tp
        tr_beats, tr_labels = beats[tr], labels[tr]
        te_beats, te_labels = beats[te], labels[te]

        # Balanced sampling
        cc = [int((tr_labels==0).sum()), int((tr_labels==1).sum())]
        weights = [1.0/cc[l] for l in tr_labels]
        sampler = torch.utils.data.WeightedRandomSampler(weights, len(tr_labels), True)
        cw = torch.tensor([len(tr_labels)/(2*cc[0]), len(tr_labels)/(2*cc[1])], dtype=torch.float32)

        train_ds = WaveformDataset(tr_beats, tr_labels, augment=True)
        train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=0)

        model = CNN1D_v2().to(device)
        result = train_and_eval(model, train_loader, te_beats, te_labels, device,
                                len(train_ds), epochs=60, lr=5e-4, class_weight=cw)

        cnn_all_probs[te] = np.array(result["probs"])
        cnn_folds.append({"patient": tp, **result})
        cnn_correct += int(result["acc"]*result["n_beats"])
        cnn_total += result["n_beats"]
        run = cnn_correct/cnn_total*100

        print(f"  [{fi+1:2d}/{n_folds}] {tp:<28s} "
              f"acc={result['acc']*100:5.1f}% (pre={result['pre_acc']*100:.0f}% "
              f"post={result['post_acc']*100:.0f}%) run={run:5.1f}%")

        if (fi+1) % 10 == 0:
            eta = (time.time()-t0)/(fi+1)*(n_folds-fi-1)/60
            send_telegram(f"[CNN1D_v2] {fi+1}/{n_folds} folds\nRunning: {run:.1f}%\nETA: {eta:.0f}min")

    cnn_overall = cnn_correct/cnn_total*100
    cnn_mean = np.mean([f["acc"] for f in cnn_folds])*100
    cnn_std = np.std([f["acc"] for f in cnn_folds])*100
    cnn_sens = np.mean([f["pre_acc"] for f in cnn_folds])*100
    cnn_spec = np.mean([f["post_acc"] for f in cnn_folds])*100
    print(f"\n  CNN1D_v2: {cnn_overall:.1f}% (mean={cnn_mean:.1f}+/-{cnn_std:.1f}) "
          f"Sen={cnn_sens:.1f}% Spe={cnn_spec:.1f}% [{(time.time()-t0)/60:.1f}min]")

    all_results["cnn1d_v2"] = {
        "overall": cnn_overall, "mean": cnn_mean, "std": cnn_std,
        "sensitivity": cnn_sens, "specificity": cnn_spec,
        "folds": cnn_folds, "all_probs": cnn_all_probs.tolist(),
    }

    send_telegram(
        f"CNN1D_v2 done: {cnn_overall:.1f}%\n"
        f"Sen={cnn_sens:.1f}% Spe={cnn_spec:.1f}%\n"
        f"Time: {(time.time()-t0)/60:.1f}min")

    # ─── Save ─────────────────────────────────────────────────────────
    # Save results (without huge prob arrays for readability)
    summary = {}
    for name, res in all_results.items():
        summary[name] = {k: v for k, v in res.items() if k != "all_probs" and k != "folds"}
    summary_str = json.dumps(summary, indent=2)
    print(f"\n{'='*70}\n  Summary\n{'='*70}\n{summary_str}")

    with open(RESULTS_DIR / "all_results_v2.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # ─── Selective prediction for best model ──────────────────────────
    best_name = max(all_results, key=lambda k: all_results[k]["overall"])
    best_probs = np.array(all_results[best_name]["all_probs"])
    confidences = np.abs(best_probs - 0.5) * 2
    preds = (best_probs >= 0.5).astype(int)
    correct = (preds == labels).astype(float)

    order = np.argsort(-confidences)
    sorted_correct = correct[order]

    sp_msg = f"\nSelective Prediction ({best_name}):\n"
    for pct in [20, 40, 60, 80, 100]:
        n = int(len(beats) * pct / 100)
        acc = sorted_correct[:n].mean() * 100
        sp_msg += f"  {pct}% coverage -> {acc:.1f}%\n"

    print(sp_msg)
    send_telegram(f"V2 Complete!\n\n{summary_str}\n{sp_msg}")

    print("Done!")


if __name__ == "__main__":
    main()
