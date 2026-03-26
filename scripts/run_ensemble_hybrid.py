"""
Full Ensemble + Hybrid Confidence — 37-fold LOO on GPU.

4 base models: LogReg, GBM, CNN1D(×3 seeds), ResNet18
Confidence: model prob × spectral delta
Saves per-beat probabilities for all analysis.
"""
import sys, io, json, os, time, urllib.request
if not hasattr(sys.stdout, 'encoding') or sys.stdout.encoding != 'utf-8':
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
RESULTS_DIR = PROJECT / "results" / "ensemble_hybrid"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SR = 4000; MIN_BEATS = 5

from shared.data.patient_mapping import DISCONTINUOUS_MAPPING
disc_set = set(DISCONTINUOUS_MAPPING.values())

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
    pr = float(np.max(np.abs(beat))/max(rms,1e-20))
    cum = np.cumsum(psd); ri = np.searchsorted(cum, 0.85*cum[-1])
    rolloff = freqs[min(ri, len(freqs)-1)]
    return np.array(bp+[centroid,entropy,rms,zcr,kurt,skew,pr,rolloff])

def compute_spectral_delta(path):
    data = np.load(str(path))
    if "pre" not in data or "post" not in data: return 0.0
    def ms(beats):
        sp = [];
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

# ─── Models ───────────────────────────────────────────────────────────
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
            opt.zero_grad(); loss=criterion(model(bx),by)
            loss.backward(); opt.step(); tot+=loss.item()*len(by)
        avg=tot/len(train_y); sched.step()
        if avg<best_loss-1e-4: best_loss=avg; best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}; no_imp=0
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

# ─── Main ─────────────────────────────────────────────────────────────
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
    print(f"Data: {len(beats)} beats, {N} patients", flush=True)

    # Spectral deltas
    spec_deltas={p: compute_spectral_delta(BEATS_DIR/f"{p}.npz") for p in unique}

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

    send_telegram(f"Ensemble+Hybrid started: {N} patients\nDevice: {device}")
    t0=time.time()

    # Per-beat storage
    all_prob_lr = np.zeros(len(beats))
    all_prob_gbm = np.zeros(len(beats))
    all_prob_cnn = np.zeros(len(beats))
    all_prob_res = np.zeros(len(beats))

    for fi, tp in enumerate(unique):
        tr=patients!=tp; te=patients==tp
        tr_idx=np.where(tr)[0]; te_idx=np.where(te)[0]

        # LogReg
        scaler=StandardScaler()
        Xtr=scaler.fit_transform(feats[tr]); Xte=scaler.transform(feats[te])
        lr=LogisticRegression(max_iter=1000,class_weight="balanced")
        lr.fit(Xtr,labels[tr])
        all_prob_lr[te_idx]=lr.predict_proba(Xte)[:,1]

        # GBM
        gbm=GradientBoostingClassifier(n_estimators=100,random_state=42)
        gbm.fit(Xtr,labels[tr])
        all_prob_gbm[te_idx]=gbm.predict_proba(Xte)[:,1]

        # CNN1D × 3 seeds
        cnn_probs=[]
        for seed in [42,123,456]:
            model=CNN1D().to(device)
            model=train_nn(model,[wav_t[i] for i in tr_idx],labels[tr],device,epochs=50,lr=5e-4,seed=seed)
            cnn_probs.append(predict_nn(model,[wav_t[i] for i in te_idx],device))
        all_prob_cnn[te_idx]=np.mean(cnn_probs,axis=0)

        # ResNet18 (freeze 10 + unfreeze 40)
        resnet=create_resnet18().to(device)
        for name,param in resnet.named_parameters():
            if "fc" not in name: param.requires_grad=False
        resnet=train_nn(resnet,[mel_t[i] for i in tr_idx],labels[tr],device,epochs=10,lr=1e-4,seed=42)
        for param in resnet.parameters(): param.requires_grad=True
        resnet=train_nn(resnet,[mel_t[i] for i in tr_idx],labels[tr],device,epochs=40,lr=1e-5,seed=42)
        all_prob_res[te_idx]=predict_nn(resnet,[mel_t[i] for i in te_idx],device)

        # Quick print
        ens=(all_prob_lr[te_idx]+all_prob_gbm[te_idx]+all_prob_cnn[te_idx]+all_prob_res[te_idx])/4
        preds=(ens>=0.5).astype(int)
        acc=(preds==labels[te]).mean()*100
        print(f"  [{fi+1:2d}/{N}] {tp:<28s} acc={acc:.0f}%", flush=True)

        if (fi+1)%10==0:
            el=time.time()-t0; eta=el/(fi+1)*(N-fi-1)/60
            send_telegram(f"[Ens+Hybrid] {fi+1}/{N} folds, ETA:{eta:.0f}min")

    # ─── Analysis ─────────────────────────────────────────────────────
    print(f"\n{'='*80}\n  FULL ANALYSIS\n{'='*80}", flush=True)

    # Ensemble average (4 models)
    ens4 = (all_prob_lr + all_prob_gbm + all_prob_cnn + all_prob_res) / 4
    preds4 = (ens4 >= 0.5).astype(int)
    correct = (preds4 == labels).astype(float)
    overall = correct.mean()*100

    # Per-patient accuracy
    pat_acc = {}
    for p in unique:
        m = patients==p
        pat_acc[p] = float(correct[m].mean())

    # Sensitivity/Specificity
    n_pre=(labels==1).sum(); n_post=(labels==0).sum()
    sens=((preds4==1)&(labels==1)).sum()/n_pre*100
    spec=((preds4==0)&(labels==0)).sum()/n_post*100
    print(f"  4-model ensemble: {overall:.1f}% (Sen={sens:.1f}% Spe={spec:.1f}%)", flush=True)

    # Also individual models
    for name,probs in [("LogReg",all_prob_lr),("GBM",all_prob_gbm),
                       ("CNN1D_ens",all_prob_cnn),("ResNet18",all_prob_res),("Ensemble4",ens4)]:
        p=(probs>=0.5).astype(int)
        a=(p==labels).mean()*100
        print(f"  {name:<15s}: {a:.1f}%", flush=True)

    # ─── Confidence metrics ───────────────────────────────────────────
    conf_model = np.abs(ens4 - 0.5) * 2
    conf_spectral = np.array([spec_deltas[p] for p in patients])
    conf_spec_norm = (conf_spectral-conf_spectral.min())/max(conf_spectral.max()-conf_spectral.min(),1e-10)
    conf_hybrid = conf_model * conf_spec_norm

    # Model agreement
    probs_stack = np.array([all_prob_lr, all_prob_gbm, all_prob_cnn, all_prob_res])
    votes = (probs_stack >= 0.5).astype(int)
    agreement = np.abs(votes.mean(axis=0) - 0.5) * 2  # 1=unanimous, 0=split
    conf_agree_hybrid = agreement * conf_spec_norm

    metrics = {
        "Model Prob": conf_model,
        "Spectral Delta": conf_spectral,
        "Hybrid (prob x spec)": conf_hybrid,
        "Agreement x Spectral": conf_agree_hybrid,
    }

    print(f"\n  Coverage-Accuracy:", flush=True)
    covs=[10,20,30,40,50,60,70,80,90,100]
    print(f"  {'Metric':<25s}"+"".join(f" {c:>5}%" for c in covs)+f" {'AUARC':>7}", flush=True)
    print("  "+"-"*100, flush=True)

    best_auarc=0; best_mname=""
    for mname, conf in metrics.items():
        order=np.argsort(-conf); sc=correct[order]
        row=f"  {mname:<25s}"
        auc_c=[]; auc_a=[]
        for c in covs:
            n=int(len(correct)*c/100)
            a=sc[:n].mean()*100
            row+=f" {a:>5.1f}"
            auc_c.append(c/100); auc_a.append(a/100)
        try: auarc=float(np.trapezoid(auc_a,auc_c))
        except: auarc=float(np.trapz(auc_a,auc_c))
        row+=f" {auarc:>7.4f}"
        print(row, flush=True)
        if auarc>best_auarc: best_auarc=auarc; best_mname=mname

    print(f"\n  Best: {best_mname} (AUARC={best_auarc:.4f})", flush=True)

    # ─── Detailed best metric ─────────────────────────────────────────
    best_conf = metrics[best_mname]
    order=np.argsort(-best_conf); sc=correct[order]
    sl=labels[order]; sp=preds4[order]

    print(f"\n  Coverage breakdown ({best_mname}):", flush=True)
    print(f"  {'Cov':>5} {'Acc':>6} {'Sen':>6} {'Spe':>6} {'N':>5}", flush=True)
    for c in covs:
        n=int(len(correct)*c/100)
        ka=sc[:n]; kl=sl[:n]; kp=sp[:n]
        npre=(kl==1).sum(); npost=(kl==0).sum()
        print(f"  {c:>4}% {ka.mean()*100:>5.1f}% "
              f"{((kp==1)&(kl==1)).sum()/max(npre,1)*100:>5.1f}% "
              f"{((kp==0)&(kl==0)).sum()/max(npost,1)*100:>5.1f}% {n:>5}", flush=True)

    # ─── Patient zones ────────────────────────────────────────────────
    pat_conf={p: float(np.mean(best_conf[patients==p])) for p in unique}
    sp_list=sorted(unique, key=lambda p:-pat_conf[p])
    nt=len(sp_list)//3
    zA=sp_list[:nt+(1 if nt*3<len(sp_list) else 0)]
    zC=sp_list[-(nt+(1 if nt*3+1<len(sp_list) else 0)):]
    zB=[p for p in sp_list if p not in zA and p not in zC]

    print(f"\n  Patient Zones:", flush=True)
    print(f"  {'Patient':<28s} {'Acc':>6} {'Conf':>6} {'Zone':>5} {'Grp':>5}", flush=True)
    for p in sp_list:
        z="A" if p in zA else ("B" if p in zB else "C")
        g="DISC" if p in disc_set else "NEW"
        print(f"  {p:<28s} {pat_acc[p]*100:5.1f}% {pat_conf[p]:5.3f}   {z}   {g}", flush=True)

    for zn,zl in [("A(auto)",zA),("B(review)",zB),("C(refer)",zC)]:
        aa=[pat_acc[p] for p in zl]
        print(f"\n  Zone {zn}: n={len(zl)}  acc={np.mean(aa)*100:.1f}%+/-{np.std(aa)*100:.1f}%", flush=True)

    # ─── Discontinuous subgroup ───────────────────────────────────────
    di=[p for p in unique if p in disc_set]
    if di:
        dm=np.isin(patients,di)
        dc=correct[dm]; dconf=best_conf[dm]; dl=labels[dm]; dp=preds4[dm]
        print(f"\n  Discontinuous ({len(di)}p): overall={dc.mean()*100:.1f}%", flush=True)
        od=np.argsort(-dconf); scd=dc[od]
        for c in [20,40,60,80,100]:
            n=int(len(dc)*c/100)
            print(f"    {c}% -> {scd[:n].mean()*100:.1f}%", flush=True)

    # ─── Save ─────────────────────────────────────────────────────────
    save = {
        "overall": overall, "sensitivity": sens, "specificity": spec,
        "best_confidence": best_mname, "best_auarc": best_auarc,
        "individual": {
            "LogReg": float((all_prob_lr>=0.5).astype(int)==labels).mean()*100 if False else 0,
        },
        "patient_acc": {p: pat_acc[p]*100 for p in unique},
        "patient_conf": {p: pat_conf[p] for p in unique},
        "spec_deltas": spec_deltas,
        "zones": {"A": zA, "B": zB, "C": zC},
    }
    # Compute individual model accuracies properly
    for nm,pr in [("LogReg",all_prob_lr),("GBM",all_prob_gbm),
                  ("CNN1D",all_prob_cnn),("ResNet18",all_prob_res),("Ensemble4",ens4)]:
        save["individual_"+nm] = float(((pr>=0.5).astype(int)==labels).mean()*100)

    with open(RESULTS_DIR/"results.json","w") as f:
        json.dump(save,f,indent=2,ensure_ascii=False)

    el=time.time()-t0
    msg=(f"Ensemble+Hybrid DONE ({el/60:.0f}min)\n"
         f"Ensemble4: {overall:.1f}%\n"
         f"Best conf: {best_mname}\nAUARC: {best_auarc:.4f}\n"
         f"Zone A: {np.mean([pat_acc[p] for p in zA])*100:.1f}%\n"
         f"Top 20%: {sc[:int(len(sc)*0.2)].mean()*100:.1f}%")
    send_telegram(msg)
    print(f"\n  Time: {el/60:.1f} min\n  Done!", flush=True)

if __name__=="__main__":
    main()
