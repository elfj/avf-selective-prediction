"""
Final Statistical Analysis for Paper A.

1. Bootstrap 95% CI for all metrics
2. McNemar's test (ensemble vs each single model)
3. DeLong test (AUARC hybrid vs model-only)
4. Patient-level majority vote
5. Calibration (ECE, Brier, reliability diagram data)
6. Ablation study (drop each model/confidence component)
7. Save all results + figure data as JSON

Runs the full 4-model ensemble LOO to get per-beat predictions,
then computes everything.
"""
import sys, io, json, os, time, urllib.request
try: sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
except: pass
from pathlib import Path
import numpy as np
from scipy import signal as sig
from scipy.ndimage import zoom
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
BEATS_DIR = PROJECT / "results" / "beats"
RESULTS_DIR = PROJECT / "results" / "final_stats"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SR = 4000; MIN_BEATS = 5

from shared.data.patient_mapping import DISCONTINUOUS_MAPPING, WHISTLE_MAPPING
disc_set = set(DISCONTINUOUS_MAPPING.values())
whistle_set = set(WHISTLE_MAPPING.values())

def send_telegram(msg):
    try:
        cfg = json.load(open(PROJECT / "telegram_config.json"))
        url = f"https://api.telegram.org/bot{cfg['bot_token']}/sendMessage"
        data = json.dumps({"chat_id": cfg["chat_id"], "text": msg}).encode()
        urllib.request.urlopen(urllib.request.Request(url, data=data,
            headers={"Content-Type": "application/json"}), timeout=10)
    except: pass

# ═══ Feature / Model code (same as ensemble_hybrid) ══════════════════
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
    pr = float(np.max(np.abs(beat))/max(rms,1e-20))
    cum = np.cumsum(psd); ri = np.searchsorted(cum, 0.85*cum[-1])
    rolloff = freqs[min(ri, len(freqs)-1)]
    return np.array(bp+[centroid,entropy,rms,zcr,kurt,skew,pr,rolloff])

def compute_spectral_delta(path):
    data = np.load(str(path))
    if "pre" not in data or "post" not in data: return 0.0
    def ms(beats):
        sp = []
        for b in beats:
            f,p = sig.welch(b, fs=SR, nperseg=min(256,len(b)))
            sp.append(p/max(np.sum(p),1e-20))
        return np.mean(sp, axis=0)
    return float(np.sum(np.abs(ms(data["pre"])-ms(data["post"]))))

_FB = {}
def mel_fb(sr, nfft, nmels):
    key=(sr,nfft,nmels)
    if key in _FB: return _FB[key]
    h2m=lambda h:2595*np.log10(1+h/700); m2h=lambda m:700*(10**(m/2595)-1)
    pts=np.linspace(h2m(0),h2m(sr/2),nmels+2); hz=m2h(pts)
    bins=np.floor((nfft+1)*hz/sr).astype(int); nf=nfft//2+1
    fb=np.zeros((nmels,nf))
    for m in range(nmels):
        l,c,r=bins[m],bins[m+1],bins[m+2]
        for k in range(l,c):
            if c>l: fb[m,k]=(k-l)/(c-l)
        for k in range(c,r):
            if r>c: fb[m,k]=(r-k)/(r-c)
    _FB[key]=fb; return fb

def compute_mel(signal):
    fb=mel_fb(SR,256,128); w=np.hanning(256); nf=1+(len(signal)-256)//32
    stft=np.zeros((129,nf))
    for i in range(nf):
        s=i*32; stft[:,i]=np.abs(np.fft.rfft(signal[s:s+256]*w))**2
    return np.log(fb@stft+1e-9)

class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1,32,63,stride=4,padding=31),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(2),
            nn.Conv1d(32,64,31,stride=2,padding=15),nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(2),
            nn.Conv1d(64,128,15,stride=1,padding=7),nn.BatchNorm1d(128),nn.ReLU(),nn.MaxPool1d(2),
            nn.Conv1d(128,256,7,stride=1,padding=3),nn.BatchNorm1d(256),nn.ReLU(),nn.AdaptiveAvgPool1d(4))
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),nn.Linear(256*4,128),nn.ReLU(),nn.Dropout(0.3),nn.Linear(128,2))
    def forward(self,x): return self.classifier(self.features(x).view(x.size(0),-1))

def create_resnet18():
    from torchvision import models
    m=models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc=nn.Linear(m.fc.in_features,2); return m

def train_nn(model, train_x, train_y, device, epochs=50, lr=1e-3, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    cc=[int((train_y==0).sum()),int((train_y==1).sum())]
    wts=torch.tensor([1.0/cc[l] for l in train_y])
    sampler=torch.utils.data.WeightedRandomSampler(wts,len(train_y),True)
    cw=torch.tensor([len(train_y)/(2*cc[0]),len(train_y)/(2*cc[1])],dtype=torch.float32).to(device)
    loader=DataLoader(list(zip(train_x,train_y)),batch_size=32,sampler=sampler)
    criterion=nn.CrossEntropyLoss(weight=cw)
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    best_loss=float("inf"); best_state=None; no_imp=0
    for ep in range(epochs):
        model.train(); tot=0
        for bx,by in loader:
            if isinstance(bx,(list,tuple)): bx=torch.stack(bx)
            bx=bx.to(device); by=torch.as_tensor(by,dtype=torch.long).to(device)
            opt.zero_grad(); loss=criterion(model(bx),by); loss.backward(); opt.step()
            tot+=loss.item()*len(by)
        avg=tot/len(train_y); sched.step()
        if avg<best_loss-1e-4:
            best_loss=avg; best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}; no_imp=0
        else:
            no_imp+=1
            if no_imp>=12: break
    if best_state: model.load_state_dict(best_state); model.to(device)
    return model

def predict_nn(model, test_x, device):
    model.eval(); loader=DataLoader(list(test_x),batch_size=64,shuffle=False)
    probs=[]
    with torch.no_grad():
        for bx in loader:
            if isinstance(bx,(list,tuple)): bx=torch.stack(bx)
            probs.extend(torch.softmax(model(bx.to(device)),1)[:,1].cpu().numpy())
    return np.array(probs)

# ═══ Statistical test functions ═══════════════════════════════════════

def bootstrap_ci(values, n_boot=2000, ci=0.95, seed=42):
    """Bootstrap confidence interval for mean."""
    rng = np.random.RandomState(seed)
    means = [np.mean(rng.choice(values, size=len(values), replace=True)) for _ in range(n_boot)]
    lo = np.percentile(means, (1-ci)/2*100)
    hi = np.percentile(means, (1+ci)/2*100)
    return float(np.mean(values)), float(lo), float(hi)

def bootstrap_metric_ci(correct_arr, n_boot=2000, ci=0.95, seed=42):
    """Bootstrap CI for accuracy given binary correct/incorrect array."""
    return bootstrap_ci(correct_arr, n_boot, ci, seed)

def mcnemar_test(preds_a, preds_b, labels):
    """McNemar's test: are two classifiers significantly different?"""
    correct_a = (preds_a == labels)
    correct_b = (preds_b == labels)
    # b correct & a wrong
    b01 = int(((~correct_a) & correct_b).sum())
    # a correct & b wrong
    b10 = int((correct_a & (~correct_b)).sum())
    n = b01 + b10
    if n == 0:
        return {"chi2": 0, "p_value": 1.0, "b01": b01, "b10": b10}
    # McNemar with continuity correction
    chi2 = (abs(b01 - b10) - 1)**2 / n
    from scipy.stats import chi2 as chi2_dist
    p = 1 - chi2_dist.cdf(chi2, df=1)
    return {"chi2": float(chi2), "p_value": float(p), "b01": b01, "b10": b10}

def bootstrap_auarc_diff(correct, conf_a, conf_b, n_boot=2000, seed=42):
    """Bootstrap test for AUARC difference between two confidence metrics."""
    rng = np.random.RandomState(seed)
    n = len(correct)

    def compute_auarc(cor, conf):
        order = np.argsort(-conf)
        sc = cor[order]
        covs = []; accs = []
        for pct in range(5, 101, 5):
            k = int(n * pct / 100)
            if k > 0:
                covs.append(pct/100); accs.append(sc[:k].mean())
        try: return float(np.trapezoid(accs, covs))
        except: return float(np.trapz(accs, covs))

    observed_diff = compute_auarc(correct, conf_a) - compute_auarc(correct, conf_b)
    diffs = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        d = compute_auarc(correct[idx], conf_a[idx]) - compute_auarc(correct[idx], conf_b[idx])
        diffs.append(d)
    diffs = np.array(diffs)
    p_value = float(np.mean(diffs <= 0))  # one-sided: is A better than B?
    ci_lo = float(np.percentile(diffs, 2.5))
    ci_hi = float(np.percentile(diffs, 97.5))
    return {"observed_diff": float(observed_diff), "p_value": p_value,
            "ci_95": [ci_lo, ci_hi], "n_boot": n_boot}

def compute_ece(probs, labels, n_bins=10):
    """Expected Calibration Error."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0; bin_data = []
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i+1])
        if mask.sum() == 0:
            bin_data.append({"bin": i, "count": 0, "avg_conf": 0, "avg_acc": 0})
            continue
        avg_conf = probs[mask].mean()
        avg_acc = labels[mask].mean()
        weight = mask.sum() / len(probs)
        ece += weight * abs(avg_acc - avg_conf)
        bin_data.append({"bin": i, "count": int(mask.sum()),
                         "avg_conf": float(avg_conf), "avg_acc": float(avg_acc),
                         "lo": float(bins[i]), "hi": float(bins[i+1])})
    return float(ece), bin_data

def compute_brier(probs, labels):
    return float(np.mean((probs - labels)**2))

# ═══ Main ═════════════════════════════════════════════════════════════

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # Load data
    beats, labels, patients, feats = [], [], [], []
    for f in sorted(BEATS_DIR.glob("*.npz")):
        data=np.load(str(f)); p=f.stem
        npre=len(data["pre"]) if "pre" in data else 0
        npost=len(data["post"]) if "post" in data else 0
        if npre<MIN_BEATS or npost<MIN_BEATS: continue
        for cond,lbl in [("pre",1),("post",0)]:
            if cond not in data: continue
            for b in data[cond]:
                beats.append(b); labels.append(lbl); patients.append(p)
                feats.append(extract_features(b))
    beats=np.array(beats); labels=np.array(labels); patients=np.array(patients); feats=np.array(feats)
    unique=sorted(set(patients)); N=len(unique)
    spec_deltas={p: compute_spectral_delta(BEATS_DIR/f"{p}.npz") for p in unique}

    print(f"Data: {len(beats)} beats, {N} patients", flush=True)

    # Precompute tensors
    print("Precomputing tensors...", flush=True)
    wav_t=[torch.tensor(b,dtype=torch.float32).unsqueeze(0) for b in beats]
    mel_t=[]
    for b in beats:
        mel=compute_mel(b); mr=zoom(mel,(224/mel.shape[0],224/mel.shape[1]),order=1)
        mu,sd=mr.mean(),mr.std()
        if sd>1e-6: mr=(mr-mu)/sd
        mel_t.append(torch.tensor(mr,dtype=torch.float32).unsqueeze(0).expand(3,-1,-1).clone())
    print("Done.", flush=True)

    send_telegram("Final Stats started: ensemble LOO + all statistical tests")
    t0=time.time()

    # ─── Run full LOO ─────────────────────────────────────────────────
    prob_lr=np.zeros(len(beats)); prob_gbm=np.zeros(len(beats))
    prob_cnn=np.zeros(len(beats)); prob_res=np.zeros(len(beats))

    for fi, tp in enumerate(unique):
        tr=patients!=tp; te=patients==tp
        tr_idx=np.where(tr)[0]; te_idx=np.where(te)[0]

        # LogReg
        sc=StandardScaler(); Xtr=sc.fit_transform(feats[tr]); Xte=sc.transform(feats[te])
        lr=LogisticRegression(max_iter=1000,class_weight="balanced"); lr.fit(Xtr,labels[tr])
        prob_lr[te_idx]=lr.predict_proba(Xte)[:,1]

        # GBM
        gbm=GradientBoostingClassifier(n_estimators=100,random_state=42); gbm.fit(Xtr,labels[tr])
        prob_gbm[te_idx]=gbm.predict_proba(Xte)[:,1]

        # CNN1D x3 seeds
        cp=[]
        for seed in [42,123,456]:
            m=CNN1D().to(device)
            m=train_nn(m,[wav_t[i] for i in tr_idx],labels[tr],device,epochs=50,lr=5e-4,seed=seed)
            cp.append(predict_nn(m,[wav_t[i] for i in te_idx],device))
        prob_cnn[te_idx]=np.mean(cp,axis=0)

        # ResNet18
        res=create_resnet18().to(device)
        for name,param in res.named_parameters():
            if "fc" not in name: param.requires_grad=False
        res=train_nn(res,[mel_t[i] for i in tr_idx],labels[tr],device,epochs=10,lr=1e-4,seed=42)
        for param in res.parameters(): param.requires_grad=True
        res=train_nn(res,[mel_t[i] for i in tr_idx],labels[tr],device,epochs=40,lr=1e-5,seed=42)
        prob_res[te_idx]=predict_nn(res,[mel_t[i] for i in te_idx],device)

        print(f"  [{fi+1:2d}/{N}] {tp:<28s}", flush=True)
        if (fi+1)%10==0:
            el=time.time()-t0; eta=el/(fi+1)*(N-fi-1)/60
            send_telegram(f"[FinalStats] {fi+1}/{N} folds, ETA:{eta:.0f}min")

    el_loo=time.time()-t0
    print(f"\nLOO done in {el_loo/60:.1f} min. Computing statistics...", flush=True)
    send_telegram(f"LOO done ({el_loo/60:.0f}min). Computing statistics...")

    # ─── Derived quantities ───────────────────────────────────────────
    ens4 = (prob_lr + prob_gbm + prob_cnn + prob_res) / 4
    models = {"LogReg": prob_lr, "GBM": prob_gbm, "CNN1D": prob_cnn,
              "ResNet18": prob_res, "Ensemble4": ens4}

    # Confidence metrics
    conf_model = np.abs(ens4 - 0.5) * 2
    conf_spectral = np.array([spec_deltas[p] for p in patients])
    conf_spec_norm = (conf_spectral - conf_spectral.min()) / max(conf_spectral.max() - conf_spectral.min(), 1e-10)
    conf_hybrid = conf_model * conf_spec_norm
    probs_stack = np.array([prob_lr, prob_gbm, prob_cnn, prob_res])
    votes = (probs_stack >= 0.5).astype(int)
    agreement = np.abs(votes.mean(axis=0) - 0.5) * 2
    conf_agree = agreement * conf_spec_norm

    confidence_metrics = {"Model_Prob": conf_model, "Spectral_Delta": conf_spectral,
                          "Hybrid": conf_hybrid, "Agreement_x_Spectral": conf_agree}

    results = {}

    # ═══ 1. Per-model accuracy + Bootstrap CI ═════════════════════════
    print("\n=== 1. Model Accuracy + Bootstrap CI ===", flush=True)
    results["model_accuracy"] = {}
    for name, probs in models.items():
        preds = (probs >= 0.5).astype(int)
        correct = (preds == labels).astype(float)
        mean, ci_lo, ci_hi = bootstrap_metric_ci(correct)
        n_pre=(labels==1).sum(); n_post=(labels==0).sum()
        sen = ((preds==1)&(labels==1)).sum()/n_pre
        spe = ((preds==0)&(labels==0)).sum()/n_post
        # Per-fold accuracy
        fold_accs = []
        for p in unique:
            m=patients==p
            fold_accs.append(float((preds[m]==labels[m]).mean()))
        mean_fold = np.mean(fold_accs); std_fold = np.std(fold_accs)

        results["model_accuracy"][name] = {
            "overall": float(mean*100), "ci_95": [float(ci_lo*100), float(ci_hi*100)],
            "sensitivity": float(sen*100), "specificity": float(spe*100),
            "mean_fold": float(mean_fold*100), "std_fold": float(std_fold*100),
        }
        print(f"  {name:<15s}: {mean*100:.1f}% [{ci_lo*100:.1f}, {ci_hi*100:.1f}] "
              f"Sen={sen*100:.1f}% Spe={spe*100:.1f}%", flush=True)

    # ═══ 2. McNemar tests (ensemble vs each single) ═══════════════════
    print("\n=== 2. McNemar's Tests ===", flush=True)
    results["mcnemar"] = {}
    ens_preds = (ens4 >= 0.5).astype(int)
    for name in ["LogReg", "GBM", "CNN1D", "ResNet18"]:
        single_preds = (models[name] >= 0.5).astype(int)
        mc = mcnemar_test(ens_preds, single_preds, labels)
        results["mcnemar"][f"Ensemble_vs_{name}"] = mc
        sig = "***" if mc["p_value"]<0.001 else ("**" if mc["p_value"]<0.01 else ("*" if mc["p_value"]<0.05 else "ns"))
        print(f"  Ensemble vs {name:<10s}: chi2={mc['chi2']:.2f} p={mc['p_value']:.4f} {sig}", flush=True)

    # ═══ 3. AUARC + Bootstrap DeLong-like test ════════════════════════
    print("\n=== 3. AUARC + Bootstrap Difference Tests ===", flush=True)
    correct_ens = (ens_preds == labels).astype(float)
    results["auarc"] = {}

    def compute_auarc(cor, conf):
        order=np.argsort(-conf); sc=cor[order]
        covs=[]; accs=[]
        for pct in range(5,101,5):
            k=int(len(cor)*pct/100)
            if k>0: covs.append(pct/100); accs.append(sc[:k].mean())
        try: return float(np.trapezoid(accs,covs))
        except: return float(np.trapz(accs,covs))

    for name, conf in confidence_metrics.items():
        auarc = compute_auarc(correct_ens, conf)
        # Bootstrap CI for AUARC
        rng=np.random.RandomState(42); n=len(correct_ens)
        boot_auarcs=[]
        for _ in range(2000):
            idx=rng.choice(n,size=n,replace=True)
            boot_auarcs.append(compute_auarc(correct_ens[idx],conf[idx]))
        ci_lo=np.percentile(boot_auarcs,2.5); ci_hi=np.percentile(boot_auarcs,97.5)
        results["auarc"][name] = {"auarc": auarc, "ci_95": [float(ci_lo),float(ci_hi)]}
        print(f"  {name:<25s}: AUARC={auarc:.4f} [{ci_lo:.4f}, {ci_hi:.4f}]", flush=True)

    # Pairwise: Hybrid vs Model_Prob
    diff_test = bootstrap_auarc_diff(correct_ens, conf_hybrid, conf_model, n_boot=2000)
    results["auarc_diff_hybrid_vs_model"] = diff_test
    print(f"\n  Hybrid vs Model_Prob: diff={diff_test['observed_diff']:.4f} "
          f"p={diff_test['p_value']:.4f} CI={diff_test['ci_95']}", flush=True)

    # ═══ 4. Patient-level majority vote ═══════════════════════════════
    print("\n=== 4. Patient-Level Majority Vote ===", flush=True)
    results["patient_level"] = {}

    for name, probs in models.items():
        pat_correct = 0; pat_total = 0; pat_details = []
        for p in unique:
            m = patients == p
            p_probs = probs[m]; p_labels = labels[m]
            # For each patient: they have BOTH pre and post beats
            # Majority vote on all beats → check if majority = pre or post
            # But actually each beat has its own label. We check per-beat accuracy.
            # Patient-level: what fraction correctly classified?
            preds_p = (p_probs >= 0.5).astype(int)
            acc_p = (preds_p == p_labels).mean()
            # Sensitivity for this patient's pre beats
            pre_mask = p_labels == 1
            post_mask = p_labels == 0
            sen_p = (preds_p[pre_mask] == 1).mean() if pre_mask.sum() > 0 else 0
            spe_p = (preds_p[post_mask] == 0).mean() if post_mask.sum() > 0 else 0
            pat_details.append({"patient": p, "acc": float(acc_p),
                                "sen": float(sen_p), "spe": float(spe_p),
                                "n_pre": int(pre_mask.sum()), "n_post": int(post_mask.sum()),
                                "group": "DISC" if p in disc_set else ("WHIST" if p in whistle_set else "OTHER")})
            pat_correct += int(acc_p >= 0.5)  # patient "correct" if >50% beats correct
            pat_total += 1

        patient_acc = pat_correct / pat_total * 100
        beat_accs = [d["acc"] for d in pat_details]
        results["patient_level"][name] = {
            "patient_accuracy": float(patient_acc),
            "mean_beat_acc": float(np.mean(beat_accs)*100),
            "std_beat_acc": float(np.std(beat_accs)*100),
            "details": pat_details,
        }
        print(f"  {name:<15s}: patient-level={patient_acc:.1f}% "
              f"mean_beat={np.mean(beat_accs)*100:.1f}%+/-{np.std(beat_accs)*100:.1f}%", flush=True)

    # ═══ 5. Calibration (ECE, Brier) ═════════════════════════════════
    print("\n=== 5. Calibration ===", flush=True)
    results["calibration"] = {}
    for name, probs in models.items():
        # For binary: P(pre) = probs, label = 1 for pre
        ece, bin_data = compute_ece(probs, labels, n_bins=10)
        brier = compute_brier(probs, labels)
        results["calibration"][name] = {"ece": ece, "brier": brier, "bins": bin_data}
        print(f"  {name:<15s}: ECE={ece:.4f} Brier={brier:.4f}", flush=True)

    # ═══ 6. Ablation study ════════════════════════════════════════════
    print("\n=== 6. Ablation Study ===", flush=True)
    results["ablation"] = {}

    # 6a. Model ablation: drop one model at a time
    model_keys = ["LogReg", "GBM", "CNN1D", "ResNet18"]
    full_acc = results["model_accuracy"]["Ensemble4"]["overall"]

    for drop in model_keys:
        remaining = [k for k in model_keys if k != drop]
        avg = np.mean([models[k] for k in remaining], axis=0)
        preds = (avg >= 0.5).astype(int)
        acc = (preds == labels).mean() * 100
        results["ablation"][f"drop_{drop}"] = {"accuracy": acc, "delta": acc - full_acc}
        print(f"  Drop {drop:<10s}: {acc:.1f}% (delta={acc-full_acc:+.1f}%)", flush=True)

    # 6b. Confidence ablation
    for drop_conf in ["model_prob", "spectral_delta"]:
        if drop_conf == "model_prob":
            conf_abl = conf_spec_norm  # spectral only
        else:
            conf_abl = conf_model  # model only
        auarc_abl = compute_auarc(correct_ens, conf_abl)
        auarc_full = results["auarc"]["Hybrid"]["auarc"]
        results["ablation"][f"conf_drop_{drop_conf}"] = {
            "auarc": auarc_abl, "delta": auarc_abl - auarc_full}
        print(f"  Conf drop {drop_conf:<15s}: AUARC={auarc_abl:.4f} (delta={auarc_abl-auarc_full:+.4f})", flush=True)

    # ═══ 7. Coverage-Accuracy curve data (for figures) ════════════════
    print("\n=== 7. Coverage-Accuracy Data ===", flush=True)
    results["coverage_accuracy"] = {}

    for conf_name, conf in confidence_metrics.items():
        order = np.argsort(-conf)
        sc = correct_ens[order]
        sl = labels[order]
        sp = ens_preds[order]
        curve = []
        for pct in range(5, 101, 5):
            k = int(len(correct_ens) * pct / 100)
            ka = sc[:k]; kl = sl[:k]; kp = sp[:k]
            npre = (kl==1).sum(); npost = (kl==0).sum()
            curve.append({
                "coverage": pct,
                "accuracy": float(ka.mean()*100),
                "sensitivity": float(((kp==1)&(kl==1)).sum()/max(npre,1)*100),
                "specificity": float(((kp==0)&(kl==0)).sum()/max(npost,1)*100),
                "n": int(k),
            })
        results["coverage_accuracy"][conf_name] = curve

    # Discontinuous subgroup
    disc_mask = np.isin(patients, list(disc_set))
    disc_correct = correct_ens[disc_mask]
    disc_conf = conf_hybrid[disc_mask]
    disc_labels = labels[disc_mask]
    disc_preds = ens_preds[disc_mask]
    disc_curve = []
    order_d = np.argsort(-disc_conf)
    for pct in range(5, 101, 5):
        k = int(len(disc_correct) * pct / 100)
        if k == 0: continue
        ka = disc_correct[order_d[:k]]
        disc_curve.append({"coverage": pct, "accuracy": float(ka.mean()*100), "n": k})
    results["coverage_accuracy"]["Disc_Hybrid"] = disc_curve
    print(f"  Disc overall: {disc_correct.mean()*100:.1f}%", flush=True)
    print(f"  Disc top 20%: {disc_correct[order_d[:int(len(disc_correct)*0.2)]].mean()*100:.1f}%", flush=True)

    # ═══ 8. Confusion matrices ════════════════════════════════════════
    print("\n=== 8. Confusion Matrices ===", flush=True)
    results["confusion"] = {}
    for name, probs in models.items():
        preds = (probs >= 0.5).astype(int)
        tp = int(((preds==1)&(labels==1)).sum())
        fp = int(((preds==1)&(labels==0)).sum())
        fn = int(((preds==0)&(labels==1)).sum())
        tn = int(((preds==0)&(labels==0)).sum())
        results["confusion"][name] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
        print(f"  {name:<15s}: TP={tp} FP={fp} FN={fn} TN={tn}", flush=True)

    # ═══ Save ═════════════════════════════════════════════════════════
    with open(RESULTS_DIR / "final_stats.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    el_total = time.time() - t0
    print(f"\nTotal time: {el_total/60:.1f} min", flush=True)
    print("Saved to:", RESULTS_DIR / "final_stats.json", flush=True)

    # Summary telegram
    ens_res = results["model_accuracy"]["Ensemble4"]
    hybrid_auarc = results["auarc"]["Hybrid"]
    diff = results["auarc_diff_hybrid_vs_model"]
    msg = (
        f"FINAL STATS DONE ({el_total/60:.0f}min)\n\n"
        f"Ensemble4: {ens_res['overall']:.1f}% [{ens_res['ci_95'][0]:.1f},{ens_res['ci_95'][1]:.1f}]\n"
        f"Sen={ens_res['sensitivity']:.1f}% Spe={ens_res['specificity']:.1f}%\n\n"
        f"Hybrid AUARC: {hybrid_auarc['auarc']:.4f} [{hybrid_auarc['ci_95'][0]:.4f},{hybrid_auarc['ci_95'][1]:.4f}]\n"
        f"vs Model-only: diff={diff['observed_diff']:.4f} p={diff['p_value']:.4f}\n\n"
        f"McNemar:\n"
    )
    for k, v in results["mcnemar"].items():
        sig = "***" if v["p_value"]<0.001 else ("**" if v["p_value"]<0.01 else ("*" if v["p_value"]<0.05 else "ns"))
        msg += f"  {k}: p={v['p_value']:.3f} {sig}\n"

    msg += f"\nCalibration (Ensemble4): ECE={results['calibration']['Ensemble4']['ece']:.4f}\n"
    msg += f"Disc top20%: {results['coverage_accuracy']['Disc_Hybrid'][3]['accuracy']:.1f}%"
    send_telegram(msg)

    print("\nDone!", flush=True)

if __name__ == "__main__":
    main()
