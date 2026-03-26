"""
Phase 3: Pre vs Post PTA Classification — Patient-level LOO CV.

Pipeline: NPZ beats → mel spectrogram → ResNet-18 → LOO CV
Supports: --n_folds N for quick testing (default: all folds)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ─── Config ───────────────────────────────────────────────────────────
BEATS_DIR = PROJECT_ROOT / "results" / "beats"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase3"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 4000
N_FFT = 256
HOP_LENGTH = 32          # finer time resolution → more frames
N_MELS = 128             # more mel bins
BEAT_SAMPLES = 2001
IMG_SIZE = (224, 224)     # match ResNet pretrained input

# Training
EPOCHS = 50
BATCH_SIZE = 32
LR = 1e-5                # lower LR for pretrained fine-tuning
WEIGHT_DECAY = 1e-4
PATIENCE = 12             # more patience


# ─── Mel Spectrogram (pure numpy/torch, no torchaudio) ───────────────

def mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    """Create mel filterbank matrix."""
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    low_mel = hz_to_mel(0)
    high_mel = hz_to_mel(sr / 2)
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    n_freq = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freq))

    for m in range(n_mels):
        left = bin_points[m]
        center = bin_points[m + 1]
        right = bin_points[m + 2]
        for k in range(left, center):
            if center > left:
                fb[m, k] = (k - left) / (center - left)
        for k in range(center, right):
            if right > center:
                fb[m, k] = (right - k) / (right - center)

    return fb


def compute_mel_spectrogram(signal: np.ndarray, sr: int = SAMPLE_RATE,
                            n_fft: int = N_FFT, hop: int = HOP_LENGTH,
                            n_mels: int = N_MELS) -> np.ndarray:
    """Compute log-mel spectrogram from 1D signal → (n_mels, time_frames)."""
    # STFT
    window = np.hanning(n_fft)
    n_frames = 1 + (len(signal) - n_fft) // hop
    stft = np.zeros((n_fft // 2 + 1, n_frames))

    for i in range(n_frames):
        start = i * hop
        frame = signal[start:start + n_fft] * window
        spectrum = np.fft.rfft(frame)
        stft[:, i] = np.abs(spectrum) ** 2  # power spectrum

    # Apply mel filterbank
    fb = mel_filterbank(sr, n_fft, n_mels)
    mel_spec = fb @ stft

    # Log scale
    mel_spec = np.log(mel_spec + 1e-9)

    return mel_spec


# ─── Dataset ─────────────────────────────────────────────────────────

class BeatDataset(Dataset):
    """Dataset of mel spectrograms from beat NPZ files.

    Precomputes all mel spectrograms on init for speed.
    """

    def __init__(self, patients: list[str], beats_dir: Path,
                 img_size: tuple[int, int] = IMG_SIZE):
        self.samples = []  # (tensor, label, patient)
        self.img_size = img_size

        for patient in patients:
            npz_path = beats_dir / f"{patient}.npz"
            if not npz_path.exists():
                continue

            data = np.load(str(npz_path))

            for condition, label in [("pre", 1), ("post", 0)]:
                if condition not in data:
                    continue
                beats = data[condition]  # (n_beats, 2001)
                for i in range(len(beats)):
                    # Precompute mel spectrogram
                    mel = compute_mel_spectrogram(beats[i])
                    mel_resized = self._resize(mel, img_size)

                    # Normalize
                    mean = mel_resized.mean()
                    std = mel_resized.std()
                    if std > 1e-6:
                        mel_resized = (mel_resized - mean) / std

                    # To tensor, 3 channels
                    tensor = torch.tensor(mel_resized, dtype=torch.float32)
                    tensor = tensor.unsqueeze(0).expand(3, -1, -1).clone()

                    self.samples.append((tensor, label, patient))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    @staticmethod
    def _resize(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """Resize 2D array using bilinear interpolation via scipy."""
        from scipy.ndimage import zoom
        h_out, w_out = size
        h_in, w_in = arr.shape
        return zoom(arr, (h_out / h_in, w_out / w_in), order=1)


# ─── Model ───────────────────────────────────────────────────────────

def create_model(model_name: str = "resnet18", pretrained: bool = True) -> nn.Module:
    """Create classification model (binary: pre vs post)."""
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif model_name == "alexnet":
        weights = models.AlexNet_Weights.DEFAULT if pretrained else None
        model = models.alexnet(weights=weights)
        model.classifier[-1] = nn.Linear(4096, 2)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model


# ─── Training ────────────────────────────────────────────────────────

def train_one_fold(train_patients: list[str], test_patients: list[str],
                   beats_dir: Path, device: torch.device,
                   model_name: str = "resnet18",
                   epochs: int = EPOCHS) -> dict:
    """Train and evaluate one LOO fold."""

    train_ds = BeatDataset(train_patients, beats_dir)
    test_ds = BeatDataset(test_patients, beats_dir)

    if len(train_ds) == 0 or len(test_ds) == 0:
        return {"error": "empty dataset"}

    # Balanced sampling: oversample minority class
    labels = [s[1] for s in train_ds.samples]
    class_counts = [labels.count(0), labels.count(1)]
    weights = [1.0 / class_counts[l] for l in labels]
    sampler = torch.utils.data.WeightedRandomSampler(
        weights, num_samples=len(labels), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=0, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0)

    # Class-weighted loss
    class_weight = torch.tensor(
        [len(labels) / (2 * class_counts[0]),
         len(labels) / (2 * class_counts[1])],
        dtype=torch.float32).to(device)

    model = create_model(model_name, pretrained=True).to(device)

    # Freeze backbone for first 5 epochs, then unfreeze
    # This prevents destroying pretrained features early on
    for name, param in model.named_parameters():
        if "fc" not in name and "classifier" not in name:
            param.requires_grad = False

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR * 10, weight_decay=WEIGHT_DECAY)  # higher LR for head
    criterion = nn.CrossEntropyLoss(weight=class_weight)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3)
    unfreeze_epoch = 5

    best_loss = float("inf")
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        # Unfreeze backbone after warmup
        if epoch == unfreeze_epoch:
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.Adam(
                model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=3)

        # Train
        model.train()
        train_loss = 0.0
        for batch_x, batch_y, _ in train_loader:
            batch_x = batch_x.to(device)
            batch_y = torch.as_tensor(batch_y, dtype=torch.long).to(device)

            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch_y)

        train_loss /= len(train_ds)
        scheduler.step(train_loss)

        # Early stopping
        if train_loss < best_loss - 1e-4:
            best_loss = train_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Evaluate
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch_x, batch_y, _ in test_loader:
            batch_x = batch_x.to(device)
            out = model(batch_x)
            probs = torch.softmax(out, dim=1)
            preds = torch.argmax(out, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y)
            all_probs.extend(probs[:, 1].cpu().numpy())  # P(pre)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Beat-level metrics
    correct = (all_preds == all_labels).sum()
    total = len(all_labels)
    beat_acc = correct / total if total > 0 else 0.0

    # Patient-level prediction (majority vote)
    pre_beats = (all_preds == 1).sum()
    total_beats = len(all_preds)
    patient_pred = 1 if pre_beats > total_beats / 2 else 0
    patient_true = 1 if sum(all_labels) > len(all_labels) / 2 else 0
    # In test, patient has both pre and post beats → check which class dominates

    # Actually for LOO with 1 patient: the patient has BOTH pre and post beats
    # So we evaluate beat-level accuracy for this patient
    n_pre_correct = ((all_preds == 1) & (all_labels == 1)).sum()
    n_post_correct = ((all_preds == 0) & (all_labels == 0)).sum()
    n_pre_total = (all_labels == 1).sum()
    n_post_total = (all_labels == 0).sum()

    return {
        "beat_acc": float(beat_acc),
        "n_beats": int(total),
        "n_correct": int(correct),
        "n_pre": int(n_pre_total),
        "n_post": int(n_post_total),
        "pre_acc": float(n_pre_correct / n_pre_total) if n_pre_total > 0 else 0.0,
        "post_acc": float(n_post_correct / n_post_total) if n_post_total > 0 else 0.0,
        "epochs_trained": epoch + 1,
    }


# ─── Main ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_folds", type=int, default=0,
                        help="Number of folds to run (0=all)")
    parser.add_argument("--model", type=str, default="resnet18",
                        choices=["resnet18", "alexnet"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load patient list from NPZ files
    npz_files = sorted(BEATS_DIR.glob("*.npz"))
    all_patients = []
    for npz_path in npz_files:
        data = np.load(str(npz_path))
        has_pre = "pre" in data and len(data["pre"]) > 0
        has_post = "post" in data and len(data["post"]) > 0
        if has_pre and has_post:
            all_patients.append(npz_path.stem)

    print(f"Patients with pre+post: {len(all_patients)}")

    n_folds = args.n_folds if args.n_folds > 0 else len(all_patients)
    n_folds = min(n_folds, len(all_patients))

    print(f"Running {n_folds}/{len(all_patients)} LOO folds")
    print(f"Model: {args.model}, Epochs: {args.epochs}")
    print("=" * 70)

    fold_results = []
    total_correct = 0
    total_beats = 0

    for fold_idx in range(n_folds):
        test_patient = all_patients[fold_idx]
        train_patients = [p for p in all_patients if p != test_patient]

        t0 = time.time()
        result = train_one_fold(
            train_patients, [test_patient],
            BEATS_DIR, device, args.model, args.epochs
        )
        elapsed = time.time() - t0

        result["fold"] = fold_idx
        result["test_patient"] = test_patient
        result["time_s"] = round(elapsed, 1)
        fold_results.append(result)

        total_correct += result.get("n_correct", 0)
        total_beats += result.get("n_beats", 0)

        running_acc = total_correct / total_beats * 100 if total_beats > 0 else 0

        print(f"  Fold {fold_idx+1:2d}/{n_folds} | {test_patient:<30s} | "
              f"beats={result.get('n_beats',0):3d} "
              f"acc={result.get('beat_acc',0)*100:5.1f}% "
              f"(pre={result.get('pre_acc',0)*100:.0f}% post={result.get('post_acc',0)*100:.0f}%) | "
              f"running={running_acc:5.1f}% | {elapsed:.0f}s")

    # ─── Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  Results Summary")
    print("=" * 70)

    accs = [r["beat_acc"] for r in fold_results if "beat_acc" in r]
    pre_accs = [r["pre_acc"] for r in fold_results if "pre_acc" in r]
    post_accs = [r["post_acc"] for r in fold_results if "post_acc" in r]

    overall_acc = total_correct / total_beats * 100 if total_beats > 0 else 0

    print(f"\n  Overall beat accuracy: {overall_acc:.1f}% ({total_correct}/{total_beats})")
    print(f"  Mean fold accuracy:   {np.mean(accs)*100:.1f}% +/- {np.std(accs)*100:.1f}%")
    print(f"  Mean pre (sensitivity):  {np.mean(pre_accs)*100:.1f}%")
    print(f"  Mean post (specificity): {np.mean(post_accs)*100:.1f}%")
    print(f"  Folds completed: {len(fold_results)}/{n_folds}")

    # ─── Save results ─────────────────────────────────────────────────
    tag = f"{args.model}_folds{n_folds}"
    results_path = RESULTS_DIR / f"results_{tag}.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "model": args.model,
                "n_folds": n_folds,
                "total_patients": len(all_patients),
                "epochs": args.epochs,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "device": str(device),
            },
            "overall_accuracy": overall_acc,
            "mean_fold_accuracy": float(np.mean(accs) * 100),
            "std_fold_accuracy": float(np.std(accs) * 100),
            "sensitivity": float(np.mean(pre_accs) * 100),
            "specificity": float(np.mean(post_accs) * 100),
            "fold_results": fold_results,
        }, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved: {results_path}")
    print("  Done!")


if __name__ == "__main__":
    main()
