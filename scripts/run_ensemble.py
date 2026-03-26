"""
Ensemble Learning for AVF stenosis classification.

Strategies:
1. Late Fusion — average/vote across LogReg + CNN1D + ResNet18
2. Stacking — meta-learner on model outputs
3. Multi-view Deep Ensemble — train N models with different seeds, average
4. Feature-level Fusion — concat hand-crafted + learned features

All with 37-patient LOO (min 5 beats/condition).
Sends Telegram notifications.
"""
import sys, io, json, os, time, urllib.request
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from pathlib import Path
import numpy as np
from scipy import signal as sig
from scipy.ndimage import zoom
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

BEATS_DIR = PROJECT / "results" / "beats"
RESULTS_DIR = PROJECT / "results" / "ensemble"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SR = 4000; MIN_BEATS = 5

def send_telegram(msg):
    try:
        cfg = json.load(open(PROJECT / "telegram_config.json"))
        url = f"https://api.telegram.org/bot{cfg['bot_token']}/sendMessage"
        data = json.dumps({"chat_id": cfg["chat_id"], "text": msg}).encode()
        urllib.request.urlopen(urllib.request.Request(url, data=data,
            headers={"Content-Type": "application/json"}), timeout=10)
    except: pass

# ─── Features ─────────────────────────────────────────────────────────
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

_FB = {}
def mel_filterbank(sr, n_fft, n_mels):
    key = (sr, n_fft, n_mels)
    if key in _FB: return _FB[key]
    h2m = lambda h: 2595*np.log10(1+h/700)
    m2h = lambda m: 700*(10**(m/2595)-1)
    pts = np.linspace(h2m(0), h2m(sr/2), n_mels+2)
    hz = m2h(pts); bins = np.floor((n_fft+1)*hz/sr).astype(int)
    nf = n_fft//2+1; fb = np.zeros((n_mels, nf))
    for m in range(n_mels):
        l,c,r = bins[m],bins[m+1],bins[m+2]
        for k in range(l,c):
            if c>l: fb[m,k]=(k-l)/(c-l)
        for k in range(c,r):
            if r>c: fb[m,k]=(r-k)/(r-c)
    _FB[key] = fb; return fb

def compute_mel(signal, sr=SR, n_fft=256, hop=32, n_mels=128):
    fb = mel_filterbank(sr, n_fft, n_mels)
    w = np.hanning(n_fft); nf = 1+(len(signal)-n_fft)//hop
    stft = np.zeros((n_fft//2+1, nf))
    for i in range(nf):
        s = i*hop; stft[:,i] = np.abs(np.fft.rfft(signal[s:s+n_fft]*w))**2
    return np.log(fb @ stft + 1e-9)

# ─── Load data ────────────────────────────────────────────────────────
def load_all():
    beats_l, labels_l, patients_l, feats_l = [], [], [], []
    for f in sorted(BEATS_DIR.glob("*.npz")):
        data = np.load(str(f)); p = f.stem
        n_pre = len(data["pre"]) if "pre" in data else 0
        n_post = len(data["post"]) if "post" in data else 0
        if n_pre < MIN_BEATS or n_post < MIN_BEATS: continue
        for cond, lbl in [("pre",1),("post",0)]:
            if cond not in data: continue
            for b in data[cond]:
                beats_l.append(b); labels_l.append(lbl)
                patients_l.append(p); feats_l.append(extract_features(b))
    return (np.array(beats_l), np.array(labels_l),
            np.array(patients_l), np.array(feats_l))

# ─── Models ───────────────────────────────────────────────────────────
class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, 63, stride=4, padding=31), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 31, stride=2, padding=15), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 15, stride=1, padding=7), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, 7, stride=1, padding=3), nn.BatchNorm1d(256), nn.ReLU(), nn.AdaptiveAvgPool1d(4))
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(256*4, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 2))
    def forward(self, x):
        return self.classifier(self.features(x).view(x.size(0),-1))

def create_resnet18():
    from torchvision import models
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m

# ─── Training helper ─────────────────────────────────────────────────
def train_model(model, train_x, train_y, device, epochs=50, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    cc = [int((train_y==0).sum()), int((train_y==1).sum())]
    weights = torch.tensor([1.0/cc[l] for l in train_y])
    sampler = torch.utils.data.WeightedRandomSampler(weights, len(train_y), True)
    cw = torch.tensor([len(train_y)/(2*cc[0]), len(train_y)/(2*cc[1])], dtype=torch.float32).to(device)

    loader = DataLoader(list(zip(train_x, train_y)), batch_size=32, sampler=sampler)
    criterion = nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_loss = float("inf"); best_state = None; no_improve = 0
    for ep in range(epochs):
        model.train(); total = 0
        for bx, by in loader:
            if isinstance(bx, (list, tuple)):
                bx = torch.stack(bx)
            bx = bx.to(device)
            by = torch.as_tensor(by, dtype=torch.long).to(device)
            opt.zero_grad(); loss = criterion(model(bx), by)
            loss.backward(); opt.step(); total += loss.item()*len(by)
        avg = total/len(train_y); sched.step()
        if avg < best_loss - 1e-4:
            best_loss = avg; best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 12: break
    if best_state: model.load_state_dict(best_state); model.to(device)
    return model

def predict_model(model, test_x, device):
    model.eval()
    loader = DataLoader(list(test_x), batch_size=64, shuffle=False)
    all_probs = []
    with torch.no_grad():
        for bx in loader:
            if isinstance(bx, (list, tuple)):
                bx = torch.stack(bx)
            bx = bx.to(device)
            probs = torch.softmax(model(bx), dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
    return np.array(all_probs)

# ─── Main ─────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    beats, labels, patients, features = load_all()
    unique = sorted(set(patients))
    N = len(unique)
    print(f"Data: {len(beats)} beats, {N} patients")

    # Precompute mel spectrograms and waveform tensors
    print("Precomputing mel spectrograms...")
    mel_tensors = []
    wav_tensors = []
    for b in beats:
        # Waveform
        wav_tensors.append(torch.tensor(b, dtype=torch.float32).unsqueeze(0))
        # Mel
        mel = compute_mel(b)
        mel_r = zoom(mel, (224/mel.shape[0], 224/mel.shape[1]), order=1)
        mu, sd = mel_r.mean(), mel_r.std()
        if sd > 1e-6: mel_r = (mel_r - mu) / sd
        t = torch.tensor(mel_r, dtype=torch.float32).unsqueeze(0).expand(3,-1,-1).clone()
        mel_tensors.append(t)
    print("Done precomputing.")

    send_telegram(f"Ensemble experiment started: {N}-patient LOO\nDevice: {device}")
    t0 = time.time()

    # ─── Per-fold: get predictions from all base models ───────────────
    fold_data = []

    for fi, test_pat in enumerate(unique):
        tr = patients != test_pat; te = patients == test_pat
        tr_idx = np.where(tr)[0]; te_idx = np.where(te)[0]

        # 1. LogReg
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(features[tr])
        X_te = scaler.transform(features[te])
        lr = LogisticRegression(max_iter=1000, class_weight="balanced")
        lr.fit(X_tr, labels[tr])
        prob_lr = lr.predict_proba(X_te)[:, 1]

        # 2. GBM
        gbm = GradientBoostingClassifier(n_estimators=100, random_state=42)
        gbm.fit(X_tr, labels[tr])
        prob_gbm = gbm.predict_proba(X_te)[:, 1]

        # 3. CNN1D (multiple seeds for deep ensemble)
        cnn_probs = []
        for seed in [42, 123, 456]:
            model = CNN1D().to(device)
            tr_wav = [wav_tensors[i] for i in tr_idx]
            model = train_model(model, tr_wav, labels[tr], device, epochs=50, lr=5e-4, seed=seed)
            te_wav = [wav_tensors[i] for i in te_idx]
            prob = predict_model(model, te_wav, device)
            cnn_probs.append(prob)
        prob_cnn_mean = np.mean(cnn_probs, axis=0)

        # 4. ResNet18 (freeze+unfreeze)
        resnet = create_resnet18().to(device)
        # Freeze backbone first
        for name, param in resnet.named_parameters():
            if "fc" not in name: param.requires_grad = False
        tr_mel = [mel_tensors[i] for i in tr_idx]
        resnet = train_model(resnet, tr_mel, labels[tr], device, epochs=10, lr=1e-4, seed=42)
        # Unfreeze
        for param in resnet.parameters(): param.requires_grad = True
        resnet = train_model(resnet, tr_mel, labels[tr], device, epochs=40, lr=1e-5, seed=42)
        te_mel = [mel_tensors[i] for i in te_idx]
        prob_resnet = predict_model(resnet, te_mel, device)

        y_te = labels[te]
        fold_data.append({
            "patient": test_pat, "labels": y_te,
            "prob_lr": prob_lr, "prob_gbm": prob_gbm,
            "prob_cnn": prob_cnn_mean, "prob_resnet": prob_resnet,
            "cnn_individual": cnn_probs,
        })

        # Quick ensemble preview
        prob_ens = (prob_lr + prob_gbm + prob_cnn_mean + prob_resnet) / 4
        preds_ens = (prob_ens >= 0.5).astype(int)
        acc_ens = (preds_ens == y_te).mean()

        acc_lr = ((prob_lr >= 0.5).astype(int) == y_te).mean()
        acc_cnn = ((prob_cnn_mean >= 0.5).astype(int) == y_te).mean()
        acc_res = ((prob_resnet >= 0.5).astype(int) == y_te).mean()

        print(f"  [{fi+1:2d}/{N}] {test_pat:<28s} "
              f"LR={acc_lr*100:.0f}% CNN={acc_cnn*100:.0f}% Res={acc_res*100:.0f}% "
              f"ENS={acc_ens*100:.0f}%")

        if (fi+1) % 10 == 0:
            elapsed = time.time() - t0
            eta = elapsed/(fi+1)*(N-fi-1)/60
            send_telegram(f"Ensemble [{fi+1}/{N}] ETA:{eta:.0f}min")

    # ─── Ensemble strategies ──────────────────────────────────────────
    print(f"\n{'='*80}")
    print("  Ensemble Results")
    print("=" * 80)

    strategies = {}

    # Individual models
    for name, prob_key in [("LogReg","prob_lr"),("GBM","prob_gbm"),
                           ("CNN1D_ens","prob_cnn"),("ResNet18","prob_resnet")]:
        correct = 0; total = 0; accs = []
        for fd in fold_data:
            p = (fd[prob_key] >= 0.5).astype(int)
            c = (p == fd["labels"]).sum()
            correct += c; total += len(fd["labels"])
            accs.append(c/len(fd["labels"]))
        strategies[name] = {"overall": correct/total*100, "mean": np.mean(accs)*100,
                            "std": np.std(accs)*100}

    # Late fusion: average probabilities
    for combo_name, keys in [
        ("LR+CNN+Res (avg)", ["prob_lr","prob_cnn","prob_resnet"]),
        ("LR+GBM+CNN+Res (avg)", ["prob_lr","prob_gbm","prob_cnn","prob_resnet"]),
        ("LR+GBM (avg)", ["prob_lr","prob_gbm"]),
        ("CNN+Res (avg)", ["prob_cnn","prob_resnet"]),
    ]:
        correct = 0; total = 0; accs = []; all_probs = []; all_labels = []
        for fd in fold_data:
            avg = np.mean([fd[k] for k in keys], axis=0)
            p = (avg >= 0.5).astype(int)
            c = (p == fd["labels"]).sum()
            correct += c; total += len(fd["labels"])
            accs.append(c/len(fd["labels"]))
            all_probs.extend(avg); all_labels.extend(fd["labels"])
        strategies[combo_name] = {"overall": correct/total*100, "mean": np.mean(accs)*100,
                                   "std": np.std(accs)*100}

    # Majority voting
    for combo_name, keys in [
        ("LR+CNN+Res (vote)", ["prob_lr","prob_cnn","prob_resnet"]),
        ("LR+GBM+CNN+Res (vote)", ["prob_lr","prob_gbm","prob_cnn","prob_resnet"]),
    ]:
        correct = 0; total = 0; accs = []
        for fd in fold_data:
            votes = np.array([(fd[k] >= 0.5).astype(int) for k in keys])
            p = (votes.mean(axis=0) >= 0.5).astype(int)
            c = (p == fd["labels"]).sum()
            correct += c; total += len(fd["labels"])
            accs.append(c/len(fd["labels"]))
        strategies[combo_name] = {"overall": correct/total*100, "mean": np.mean(accs)*100,
                                   "std": np.std(accs)*100}

    # Print results sorted by overall accuracy
    print(f"\n  {'Strategy':<30s} {'Overall':>8} {'Mean+/-Std':>15}")
    print("  " + "-" * 55)
    for name, res in sorted(strategies.items(), key=lambda x: -x[1]["overall"]):
        print(f"  {name:<30s} {res['overall']:>7.1f}% {res['mean']:>6.1f}+/-{res['std']:.1f}%")

    # ─── Best ensemble selective prediction ───────────────────────────
    best_name = max(strategies, key=lambda k: strategies[k]["overall"])
    print(f"\n  Best: {best_name} ({strategies[best_name]['overall']:.1f}%)")

    # Get probabilities for best ensemble
    if "avg" in best_name:
        keys = []
        if "LR" in best_name: keys.append("prob_lr")
        if "GBM" in best_name: keys.append("prob_gbm")
        if "CNN" in best_name: keys.append("prob_cnn")
        if "Res" in best_name: keys.append("prob_resnet")
        all_probs = []; all_labels = []
        for fd in fold_data:
            avg = np.mean([fd[k] for k in keys], axis=0)
            all_probs.extend(avg); all_labels.extend(fd["labels"])
        all_probs = np.array(all_probs); all_labels = np.array(all_labels)
        all_preds = (all_probs >= 0.5).astype(int)
    else:
        # Use 4-model average as default
        all_probs = []; all_labels = []
        for fd in fold_data:
            avg = (fd["prob_lr"]+fd["prob_gbm"]+fd["prob_cnn"]+fd["prob_resnet"])/4
            all_probs.extend(avg); all_labels.extend(fd["labels"])
        all_probs = np.array(all_probs); all_labels = np.array(all_labels)
        all_preds = (all_probs >= 0.5).astype(int)

    confidence = np.abs(all_probs - 0.5) * 2
    correct = (all_preds == all_labels).astype(float)
    order = np.argsort(-confidence)
    sorted_correct = correct[order]

    print(f"\n  Selective Prediction ({best_name}):")
    for pct in [20, 40, 60, 80, 100]:
        n = int(len(all_probs) * pct / 100)
        acc = sorted_correct[:n].mean() * 100
        print(f"    {pct}% coverage -> {acc:.1f}%")

    # Sensitivity / Specificity for best
    sens_list = []; spec_list = []
    for fd in fold_data:
        if "avg" in best_name:
            avg = np.mean([fd[k] for k in keys], axis=0)
        else:
            avg = (fd["prob_lr"]+fd["prob_gbm"]+fd["prob_cnn"]+fd["prob_resnet"])/4
        p = (avg >= 0.5).astype(int)
        y = fd["labels"]
        n_pre = (y==1).sum(); n_post = (y==0).sum()
        if n_pre > 0: sens_list.append(((p==1)&(y==1)).sum()/n_pre)
        if n_post > 0: spec_list.append(((p==0)&(y==0)).sum()/n_post)

    print(f"\n  Sensitivity: {np.mean(sens_list)*100:.1f}%  Specificity: {np.mean(spec_list)*100:.1f}%")

    # ─── Save ─────────────────────────────────────────────────────────
    save_data = {"strategies": strategies, "best": best_name}
    with open(RESULTS_DIR / "ensemble_results.json", "w") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t0
    msg = (f"Ensemble DONE ({elapsed/60:.0f}min)\n\n"
           f"Best: {best_name}\n"
           f"Overall: {strategies[best_name]['overall']:.1f}%\n\n")
    for name, res in sorted(strategies.items(), key=lambda x: -x[1]["overall"]):
        msg += f"{name}: {res['overall']:.1f}%\n"
    send_telegram(msg)

    print(f"\n  Total time: {elapsed/60:.1f} min")
    print("  Done!")


if __name__ == "__main__":
    main()
