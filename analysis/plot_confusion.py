"""Confusion matrices of the six SSL configurations (20% labels), pooled over the three test splits.

    python analysis/plot_confusion.py <results_dir> <out_stem>

Reads <results_dir>/*_ssl_r20_s*_test_preds.csv (written by bf.final_eval) and writes <out_stem>.pdf/.png:
a 2 x 3 grid (rows: backbone, columns: framework); each cell shows the image count and the row percentage
(share of that true class), and is shaded by the row percentage on one sequential blue ramp.
"""
import glob
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

RAMP = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']  # steps 100..700
CMAP = LinearSegmentedColormap.from_list('seq_blue', RAMP)
INK, INK_ON_DARK, MUTED = '#0b0b0b', '#ffffff', '#52514e'
FRAMEWORKS = [('fixmatch', 'FixMatch'), ('flexmatch', 'FlexMatch'), ('meanteacher', 'Mean Teacher')]
BACKBONES = [('vit_b16', 'ViT-Base/16'), ('effnetv2_s', 'EfficientNetV2-S')]
CLASSES = ['Comm.', 'Simple']


def pooled_cm(results_dir, method, backbone):
    cm, n_files = np.zeros((2, 2), int), 0
    for f in glob.glob(os.path.join(results_dir, f'{method}_{backbone}_ssl_r20_s*_test_preds.csv')):
        if re.search(r'_s\d+_test_preds\.csv$', f) is None:  # skip ablation variants such as _f0
            continue
        p = pd.read_csv(f)
        for t in (0, 1):
            for q in (0, 1):
                cm[t, q] += int(((p.y_true == t) & (p.y_pred == q)).sum())
        n_files += 1
    return cm, n_files


def main(results_dir, out_stem):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})
    fig, axes = plt.subplots(2, 3, figsize=(3.5, 2.5))
    for r, (bb, bb_name) in enumerate(BACKBONES):
        for c, (m, m_name) in enumerate(FRAMEWORKS):
            ax = axes[r, c]
            cm, n = pooled_cm(results_dir, m, bb)
            assert n == 3, (m, bb, n)
            share = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(share, cmap=CMAP, vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    dark = share[i, j] > 0.5
                    ax.text(j, i, f'{cm[i, j]}\n{share[i, j]:.0%}', ha='center', va='center', fontsize=6.5,
                            color=INK_ON_DARK if dark else INK, linespacing=1.1)
            ax.set_xticks([0, 1], CLASSES, fontsize=6.5)
            ax.set_yticks([0, 1], CLASSES if c == 0 else ['', ''], fontsize=6.5)
            ax.tick_params(length=0, pad=2)
            for k in (0.5,):  # 2 px surface gap between cells
                ax.axhline(k, color='white', lw=1.5)
                ax.axvline(k, color='white', lw=1.5)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(m_name, fontsize=7.5, pad=3)
            if r == 1:
                ax.set_xlabel('Predicted', fontsize=6.5, color=MUTED, labelpad=1)
            if c == 0:
                ax.set_ylabel(f'{bb_name}\nTrue', fontsize=6.5, color=MUTED, labelpad=1)
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.3)
    fig.savefig(out_stem + '.pdf')
    fig.savefig(out_stem + '.png', dpi=300)
    print('wrote', out_stem + '.pdf/.png')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
