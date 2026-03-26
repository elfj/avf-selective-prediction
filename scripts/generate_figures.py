"""
Generate publication-quality figures for Paper A.

Reads final_stats.json and produces:
1. Coverage-Accuracy curve (multiple confidence metrics)
2. Confusion matrix heatmap (ensemble)
3. Calibration reliability diagram
4. Ablation bar chart
5. Patient zone scatter plot
6. Discontinuous subgroup coverage curve

Requires: matplotlib (install if needed)
"""
import sys, io, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
from pathlib import Path

PROJECT = Path("H:/Dropbox/00-0Claude/Claude_廔管阻塞")
STATS_FILE = PROJECT / "results" / "final_stats" / "final_stats.json"
FIG_DIR = PROJECT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 13, 'axes.labelsize': 12,
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'sans-serif',
})

def main():
    with open(STATS_FILE, encoding='utf-8') as f:
        data = json.load(f)

    # ═══ Fig 1: Coverage-Accuracy Curves ══════════════════════════════
    fig, ax = plt.subplots(figsize=(8, 5.5))

    colors = {'Hybrid': '#d62728', 'Model_Prob': '#1f77b4',
              'Spectral_Delta': '#2ca02c', 'Agreement_x_Spectral': '#ff7f0e'}
    labels_map = {'Hybrid': 'Hybrid (prob × spectral Δ)',
                  'Model_Prob': 'Model probability only',
                  'Spectral_Delta': 'Spectral Δ only',
                  'Agreement_x_Spectral': 'Agreement × spectral Δ'}

    for name in ['Hybrid', 'Model_Prob', 'Spectral_Delta', 'Agreement_x_Spectral']:
        curve = data['coverage_accuracy'].get(name, [])
        if not curve: continue
        covs = [c['coverage'] for c in curve]
        accs = [c['accuracy'] for c in curve]
        auarc = data['auarc'].get(name, {}).get('auarc', 0)
        lw = 2.5 if name == 'Hybrid' else 1.5
        ls = '-' if name == 'Hybrid' else '--'
        ax.plot(covs, accs, color=colors[name], linewidth=lw, linestyle=ls,
                label=f"{labels_map[name]} (AUARC={auarc:.3f})")

    # Discontinuous
    disc = data['coverage_accuracy'].get('Disc_Hybrid', [])
    if disc:
        ax.plot([c['coverage'] for c in disc], [c['accuracy'] for c in disc],
                color='#9467bd', linewidth=2, linestyle=':',
                label='Discontinuous (hybrid)', marker='o', markersize=3)

    ax.axhline(y=50, color='gray', linestyle=':', alpha=0.5, label='Random (50%)')
    ax.set_xlabel('Coverage (%)')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Selective Prediction: Coverage vs Accuracy')
    ax.legend(loc='lower left', fontsize=9)
    ax.set_xlim(5, 100); ax.set_ylim(45, 100)
    ax.grid(True, alpha=0.3)
    fig.savefig(FIG_DIR / 'fig1_coverage_accuracy.png')
    fig.savefig(FIG_DIR / 'fig1_coverage_accuracy.pdf')
    plt.close()
    print("Fig 1: Coverage-Accuracy curve saved")

    # ═══ Fig 2: Confusion Matrix ══════════════════════════════════════
    cm = data['confusion'].get('Ensemble4', {})
    if cm:
        fig, ax = plt.subplots(figsize=(5, 4))
        matrix = np.array([[cm['tn'], cm['fp']], [cm['fn'], cm['tp']]])
        im = ax.imshow(matrix, cmap='Blues', aspect='auto')

        for i in range(2):
            for j in range(2):
                val = matrix[i, j]
                total_row = matrix[i].sum()
                pct = val / total_row * 100
                ax.text(j, i, f"{val}\n({pct:.1f}%)", ha='center', va='center',
                        fontsize=14, color='white' if val > matrix.max()*0.5 else 'black')

        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(['Pred: Post\n(No stenosis)', 'Pred: Pre\n(Stenosis)'])
        ax.set_yticklabels(['True: Post\n(No stenosis)', 'True: Pre\n(Stenosis)'])
        ax.set_title(f"Confusion Matrix — 4-Model Ensemble\n"
                     f"(Acc={data['model_accuracy']['Ensemble4']['overall']:.1f}%)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.savefig(FIG_DIR / 'fig2_confusion_matrix.png')
        fig.savefig(FIG_DIR / 'fig2_confusion_matrix.pdf')
        plt.close()
        print("Fig 2: Confusion matrix saved")

    # ═══ Fig 3: Calibration Reliability Diagram ═══════════════════════
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, name in enumerate(['Ensemble4', 'LogReg']):
        ax = axes[idx]
        cal = data['calibration'].get(name, {})
        bins = cal.get('bins', [])
        if not bins: continue

        confs = [b['avg_conf'] for b in bins if b['count'] > 0]
        accs = [b['avg_acc'] for b in bins if b['count'] > 0]
        counts = [b['count'] for b in bins if b['count'] > 0]

        ax.bar(confs, accs, width=0.08, alpha=0.6, color='#1f77b4', label='Observed')
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Perfect calibration')
        ax.set_xlabel('Mean predicted probability')
        ax.set_ylabel('Fraction of positives')
        ax.set_title(f"{name}\nECE={cal['ece']:.4f}, Brier={cal['brier']:.4f}")
        ax.legend(fontsize=9)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Calibration Reliability Diagrams', fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig3_calibration.png')
    fig.savefig(FIG_DIR / 'fig3_calibration.pdf')
    plt.close()
    print("Fig 3: Calibration diagram saved")

    # ═══ Fig 4: Ablation Bar Chart ════════════════════════════════════
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 4a: Model ablation
    abl = data.get('ablation', {})
    full_acc = data['model_accuracy']['Ensemble4']['overall']
    model_names = ['drop_LogReg', 'drop_GBM', 'drop_CNN1D', 'drop_ResNet18']
    display_names = ['- LogReg', '- GBM', '- CNN1D', '- ResNet18']
    accs = [abl.get(n, {}).get('accuracy', 0) for n in model_names]
    deltas = [abl.get(n, {}).get('delta', 0) for n in model_names]

    bars = ax1.barh(display_names, accs, color=['#ff9999' if d < 0 else '#99ccff' for d in deltas])
    ax1.axvline(x=full_acc, color='red', linestyle='--', linewidth=1.5, label=f'Full ensemble ({full_acc:.1f}%)')
    ax1.set_xlabel('Accuracy (%)')
    ax1.set_title('Model Ablation')
    ax1.legend(fontsize=9)
    for i, (a, d) in enumerate(zip(accs, deltas)):
        ax1.text(a + 0.3, i, f"{d:+.1f}%", va='center', fontsize=10)

    # 4b: Confidence ablation
    hybrid_auarc = data['auarc']['Hybrid']['auarc']
    conf_names = ['conf_drop_model_prob', 'conf_drop_spectral_delta']
    display_conf = ['- Model prob\n(spec only)', '- Spectral Δ\n(model only)']
    auarcs = [abl.get(n, {}).get('auarc', 0) for n in conf_names]
    deltas_c = [abl.get(n, {}).get('delta', 0) for n in conf_names]

    bars2 = ax2.barh(display_conf, auarcs, color=['#ff9999' if d < 0 else '#99ccff' for d in deltas_c])
    ax2.axvline(x=hybrid_auarc, color='red', linestyle='--', linewidth=1.5,
                label=f'Hybrid ({hybrid_auarc:.4f})')
    ax2.set_xlabel('AUARC')
    ax2.set_title('Confidence Metric Ablation')
    ax2.legend(fontsize=9)
    for i, (a, d) in enumerate(zip(auarcs, deltas_c)):
        ax2.text(a + 0.002, i, f"{d:+.4f}", va='center', fontsize=10)

    fig.suptitle('Ablation Study', fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig4_ablation.png')
    fig.savefig(FIG_DIR / 'fig4_ablation.pdf')
    plt.close()
    print("Fig 4: Ablation chart saved")

    # ═══ Fig 5: Patient-level accuracy by zone ════════════════════════
    fig, ax = plt.subplots(figsize=(10, 6))

    pat_data = data['patient_level'].get('Ensemble4', {}).get('details', [])
    if pat_data:
        # Sort by accuracy
        pat_data_sorted = sorted(pat_data, key=lambda x: x['acc'])
        names = [d['patient'][-6:] for d in pat_data_sorted]  # short names
        accs_p = [d['acc'] * 100 for d in pat_data_sorted]
        colors_p = []
        for d in pat_data_sorted:
            if d['group'] == 'DISC':
                colors_p.append('#d62728')
            elif d['group'] == 'WHIST':
                colors_p.append('#ff7f0e')
            else:
                colors_p.append('#1f77b4')

        ax.barh(range(len(names)), accs_p, color=colors_p, alpha=0.8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.axvline(x=50, color='gray', linestyle=':', alpha=0.5)
        ax.axvline(x=68.7, color='red', linestyle='--', alpha=0.5, label='Overall mean')
        ax.set_xlabel('Beat-level Accuracy (%)')
        ax.set_title('Per-Patient Accuracy (4-Model Ensemble)')

        # Legend
        patches = [mpatches.Patch(color='#d62728', label='Discontinuous'),
                   mpatches.Patch(color='#ff7f0e', label='Whistle'),
                   mpatches.Patch(color='#1f77b4', label='Other')]
        ax.legend(handles=patches, loc='lower right', fontsize=9)

    fig.savefig(FIG_DIR / 'fig5_patient_accuracy.png')
    fig.savefig(FIG_DIR / 'fig5_patient_accuracy.pdf')
    plt.close()
    print("Fig 5: Patient accuracy chart saved")

    # ═══ Fig 6: Model comparison bar chart ════════════════════════════
    fig, ax = plt.subplots(figsize=(8, 5))

    model_order = ['LogReg', 'GBM', 'CNN1D', 'ResNet18', 'Ensemble4']
    display_order = ['LogReg\n(features)', 'GBM\n(features)', 'CNN1D\n(waveform)',
                     'ResNet18\n(mel spec)', 'Ensemble\n(4-model)']
    accs_bar = []
    ci_lo_bar = []
    ci_hi_bar = []
    for m in model_order:
        r = data['model_accuracy'].get(m, {})
        accs_bar.append(r.get('overall', 0))
        ci = r.get('ci_95', [0, 0])
        ci_lo_bar.append(r.get('overall', 0) - ci[0])
        ci_hi_bar.append(ci[1] - r.get('overall', 0))

    colors_bar = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#d62728']
    bars = ax.bar(display_order, accs_bar, color=colors_bar, alpha=0.8,
                  yerr=[ci_lo_bar, ci_hi_bar], capsize=5, ecolor='black')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Model Comparison (37-Patient LOO-CV)')
    ax.set_ylim(50, 80)
    ax.grid(True, axis='y', alpha=0.3)

    for bar, acc in zip(bars, accs_bar):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)

    fig.savefig(FIG_DIR / 'fig6_model_comparison.png')
    fig.savefig(FIG_DIR / 'fig6_model_comparison.pdf')
    plt.close()
    print("Fig 6: Model comparison saved")

    print(f"\nAll figures saved to: {FIG_DIR}")
    print("Done!")


if __name__ == "__main__":
    main()
