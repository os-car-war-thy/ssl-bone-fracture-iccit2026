"""Aggregate rerun results: mean ± std over seeds, paired significance tests.

    python analysis/aggregate_results.py <results_dir> [--boot 10000]

<results_dir> holds the `results/` folders downloaded from the Kaggle runs
(any nesting): *_metrics.json and *_test_preds.csv written by bf.final_eval.

Outputs (in <results_dir>):
  summary.csv / summary.md   mean ± std per configuration (test set)
  comparisons.csv / .md      paired comparisons:
      * delta accuracy / macro-F1 averaged over seeds, with a 95 % paired
        cluster bootstrap CI: duplicate GROUPS (one source radiograph and its
        copies, from splits.csv) are resampled within each seed and both models
        are scored on the same resample. Copies of one radiograph are not
        independent, so resampling single images would understate uncertainty.
      * bootstrap two-sided p, Holm-adjusted across all comparisons,
      * exact sign test per seed over test groups (is A right more often than
        B on more groups?), the clustered counterpart of McNemar's test.
  *_strict.md, summary_strict.md   the same after dropping test (C17) images
      with a weak geometric match (>= STRICT inliers, below the grouping rule)
      to a training image (to any original); see src/near_copy_audit.py.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

KEY = ['method', 'backbone', 'mode', 'label_ratio', 'freeze']
METRICS = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'recall_comminuted', 'recall_simple', 'auc']
EXT = [f'ext_{m}' for m in METRICS]  # external dataset (model unchanged)


def C(method, backbone, mode='ssl', ratio=0.2, freeze=5):
    return (method, backbone, mode, ratio, freeze)


FV, FE = C('flexmatch', 'vit_b16'), C('flexmatch', 'effnetv2_s')
# (A, B): is A better than B?  Comparisons whose runs are missing are skipped.
COMPARISONS = [
    *[(C(m, 'vit_b16'), C(m, 'effnetv2_s')) for m in ('fixmatch', 'flexmatch', 'meanteacher')],  # RQ2: ViT vs CNN
    (FV, C('flexmatch', 'vit_b16', 'sup_only')),             # value of the unlabeled data
    (FV, C('flexmatch', 'vit_b16', 'sup_strong')),           # pseudo-labels beyond strong augmentation
    (C('flexmatch', 'vit_b16', 'sup_strong'), C('flexmatch', 'vit_b16', 'sup_only')),  # strong augmentation alone
    (FV, C('flexmatch', 'vit_b16', freeze=0)),               # backbone freeze schedule
    (FV, C('fixmatch', 'vit_b16')),                          # dynamic vs fixed threshold
    (FV, C('meanteacher', 'vit_b16')),                       # RQ3: best framework
    (FV, C('flexmatch', 'vit_b16', 'sup_only', 1.0)),        # SSL@20 % vs supervised@100 %
    (FE, C('flexmatch', 'effnetv2_s', 'sup_only')),          # value of unlabeled data, CNN
]
# the same models on the external dataset
EXT_COMPARISONS = COMPARISONS[:3] + [(FV, C('flexmatch', 'vit_b16', 'sup_only'))]


def macro_f1(y, p, w=1.0):
    """Macro-F1; w: per-image weights of shape (..., n), e.g. bootstrap multiplicities."""
    f = []
    for c in (0, 1):
        tp = np.sum(w * ((p == c) & (y == c)), axis=-1)
        fp = np.sum(w * ((p == c) & (y != c)), axis=-1)
        fn = np.sum(w * ((p != c) & (y == c)), axis=-1)
        f.append(np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0))
    return (f[0] + f[1]) / 2


def load(results_dir):
    recs = []
    for f in glob.glob(os.path.join(results_dir, '**', '*_metrics.json'), recursive=True):
        r = json.load(open(f, encoding='utf-8'))
        r.setdefault('freeze', 5)
        row = {k: r[k] for k in KEY + ['seed', 'run_name']}
        row.update({m: r['test'].get(m, np.nan) for m in METRICS})
        row.update({f'ext_{m}': r.get('external', {}).get(m, np.nan) for m in METRICS})
        row['minutes'] = r.get('minutes', np.nan)
        row['preds'] = f.replace('_metrics.json', '_test_preds.csv')
        row['preds_external'] = f.replace('_metrics.json', '_external_preds.csv')
        row['history'] = f.replace('_metrics.json', '_history.json')
        recs.append(row)
    if not recs:
        raise SystemExit(f'no *_metrics.json under {results_dir}')
    df = pd.DataFrame(recs)
    df['label_ratio'] = df['label_ratio'].astype(float).round(3)
    dup = df.duplicated(KEY + ['seed'], keep=False)
    if dup.any():
        raise SystemExit('duplicate runs for the same config+seed:\n' + df[dup].run_name.to_string())
    return df


def summarize(df):
    g = df.groupby(KEY)
    out = g[METRICS + EXT].agg(['mean', 'std']).round(4)
    out.columns = [f'{m}_{s}' for m, s in out.columns]
    out.insert(0, 'n_seeds', g.size())
    out.insert(1, 'seeds', g['seed'].apply(lambda s: ','.join(map(str, sorted(s)))))
    return out.reset_index()


def to_md(t):
    try:
        return t.to_markdown(index=False)
    except ImportError:  # tabulate not installed
        return t.to_string(index=False)


def fmt(m, s):
    return f'{m:.3f} ± {s:.3f}' if pd.notna(s) else f'{m:.3f}'


def find_file(name, results_dir):
    for d in (results_dir, os.path.dirname(os.path.abspath(results_dir)), '.'):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    return None


def load_context(results_dir, strict=None):
    """Duplicate groups of the test images (per seed) and of the C17 images, and the strict exclusion lists."""
    ctx = dict(groups={}, ext_groups={}, test_excl={}, ext_excl=None, strict=None, test_sizes={})
    sp = find_file('splits.csv', results_dir)
    if sp:
        s = pd.read_csv(sp)
        for seed, t in s[s.split == 'test'].groupby('seed'):
            ctx['groups'][int(seed)] = dict(zip(t.rel_path, t.group))
            ctx['test_sizes'][int(seed)] = (len(t), t.group.nunique())
    ex = find_file('external.csv', results_dir)
    if ex:
        e = pd.read_csv(ex)
        ctx['ext_groups'] = dict(zip(e.rel_path, e.group))
    na = find_file('near_copy_audit.json', results_dir)
    if strict is None and na:
        strict = json.load(open(na))['strict']
    if strict is None:
        return ctx
    ctx['strict'] = strict
    npri = find_file('near_copies_primary.csv', results_dir)
    if npri and sp:
        n = pd.read_csv(npri)
        n = n[n.inliers >= strict]
        for seed, t in s.groupby('seed'):
            part = dict(zip(t.rel_path, t.split))
            ctx['test_excl'][int(seed)] = (
                {a for a, b in zip(n.a, n.b) if part.get(a) == 'test' and part.get(b) == 'train'}
                | {b for a, b in zip(n.a, n.b) if part.get(b) == 'test' and part.get(a) == 'train'})
    nex = find_file('external_near.csv', results_dir)
    if nex:
        x = pd.read_csv(nex)
        ctx['ext_excl'] = set(x.rel_path[x.max_inliers >= strict])
    return ctx


def compare(df, a, b, n_boot, rng, split='test', ctx=None, strict=False):
    A = df[(df[KEY].apply(tuple, axis=1)) == a].set_index('seed')
    B = df[(df[KEY].apply(tuple, axis=1)) == b].set_index('seed')
    col = 'preds' if split == 'test' else 'preds_external'
    seeds = sorted(s for s in set(A.index) & set(B.index)
                   if os.path.exists(A.loc[s, col]) and os.path.exists(B.loc[s, col]))
    if not seeds:
        return None
    ctx = ctx or {}
    per_seed, boots_acc, boots_f1 = [], [], []
    for s in seeds:
        pa = pd.read_csv(A.loc[s, col])
        pb = pd.read_csv(B.loc[s, col])
        m = pa.merge(pb, on='rel_path', suffixes=('_a', '_b'))
        assert len(m) == len(pa) == len(pb), f'seed {s}: test sets differ between {a} and {b}'
        if split == 'test':
            gmap, excl = ctx.get('groups', {}).get(int(s), {}), ctx.get('test_excl', {}).get(int(s))
        else:
            gmap, excl = ctx.get('ext_groups', {}), ctx.get('ext_excl')
        if strict:
            if excl is None:
                return None
            m = m[~m.rel_path.isin(excl)]
        # one cluster per duplicate group (an image without a known group is its own cluster)
        gid = pd.factorize(m.rel_path.map(lambda r: f'g{gmap[r]}' if r in gmap else f'i{r}'))[0]
        G = int(gid.max()) + 1
        y, ya, yb = m.y_true_a.to_numpy(), m.y_pred_a.to_numpy(), m.y_pred_b.to_numpy()
        ca, cb = (ya == y).astype(float), (yb == y).astype(float)
        size = np.bincount(gid)
        ga, gb = np.bincount(gid, ca) / size, np.bincount(gid, cb) / size
        better, worse = int(np.sum(ga > gb)), int(np.sum(ga < gb))
        p_sign = binomtest(min(better, worse), better + worse, 0.5).pvalue if better + worse else 1.0
        per_seed.append(dict(seed=s, d_acc=ca.mean() - cb.mean(), d_f1=macro_f1(y, ya) - macro_f1(y, yb),
                             a_better=better, b_better=worse, p_sign=p_sign, n=len(y), groups=G))
        W = rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot).astype(np.float32)[:, gid]  # (n_boot, images)
        boots_acc.append((W * ca).sum(1) / W.sum(1) - (W * cb).sum(1) / W.sum(1))
        boots_f1.append(macro_f1(y, ya, W) - macro_f1(y, yb, W))
    ba, bf_ = np.mean(boots_acc, axis=0), np.mean(boots_f1, axis=0)
    ps = pd.DataFrame(per_seed)
    p_boot = min(1.0, 2 * min(np.mean(bf_ <= 0), np.mean(bf_ >= 0)))
    return dict(A=' / '.join(map(str, a)), B=' / '.join(map(str, b)), seeds=','.join(map(str, seeds)),
                n_images_groups=';'.join(f'{n}/{g}' for n, g in zip(ps.n, ps.groups)),
                d_acc=ps.d_acc.mean(), d_acc_lo=np.percentile(ba, 2.5), d_acc_hi=np.percentile(ba, 97.5),
                d_f1=ps.d_f1.mean(), d_f1_lo=np.percentile(bf_, 2.5), d_f1_hi=np.percentile(bf_, 97.5),
                p_boot_f1=p_boot, p_sign_per_seed=';'.join(f'{p:.3g}' for p in ps.p_sign),
                groups_a_b_better=';'.join(f'{x}/{y}' for x, y in zip(ps.a_better, ps.b_better)))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def plot_curves(df, out_dir):
    """One panel per framework: validation accuracy (mean ± std over seeds) for both backbones.
    Replaces the eight per-run training-curve figures (Figs. 5-12) with a single figure."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    main = df[(df['mode'] == 'ssl') & (df['label_ratio'] == 0.2) & (df['freeze'] == 5)]
    methods = [m for m in ('fixmatch', 'flexmatch', 'meanteacher') if m in set(main.method)]
    if not methods:
        return
    names = {'fixmatch': 'FixMatch', 'flexmatch': 'FlexMatch', 'meanteacher': 'Mean Teacher',
             'vit_b16': 'ViT-B/16', 'effnetv2_s': 'EfficientNetV2-S'}
    fig, axes = plt.subplots(1, len(methods), figsize=(3.4 * len(methods), 2.6), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], methods):
        for bb, color in (('vit_b16', '#2b6cb0'), ('effnetv2_s', '#c05621')):
            runs = main[(main.method == m) & (main.backbone == bb)]
            curves = [[h['val_acc'] for h in json.load(open(p))] for p in runs.history if os.path.exists(p)]
            if not curves:
                continue
            L = min(map(len, curves))
            a = np.array([c[:L] for c in curves])
            x = np.arange(1, L + 1)
            ax.plot(x, a.mean(0), color=color, lw=1.4, label=f'{names[bb]} (n={len(a)})')
            if len(a) > 1:
                ax.fill_between(x, a.mean(0) - a.std(0), a.mean(0) + a.std(0), color=color, alpha=0.2, lw=0)
        ax.axvline(5.5, color='grey', ls=':', lw=0.8)
        ax.set_title(names[m], fontsize=9); ax.set_xlabel('epoch', fontsize=8); ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('validation accuracy', fontsize=8)
    handles = {}
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab.split(' (n=')[0], h)
    if not handles:  # no history files (e.g. results copied without *_history.json)
        plt.close(fig)
        return
    fig.legend(handles.values(), handles.keys(), loc='upper center', ncol=len(handles), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(out_dir, 'val_curves.png'), dpi=300)
    fig.savefig(os.path.join(out_dir, 'val_curves.pdf'))
    print('wrote', os.path.join(out_dir, 'val_curves.png'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results_dir')
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--strict', type=int, default=None,
                    help='inlier cut for the strict re-scoring (default: the value in near_copy_audit.json)')
    args = ap.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    rng = np.random.default_rng(0)

    df = load(args.results_dir)
    summ = summarize(df)
    summ.to_csv(os.path.join(args.results_dir, 'summary.csv'), index=False)
    table = summ[KEY + ['n_seeds']].copy()
    for m in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'auc']:
        table[m] = [fmt(a, b) for a, b in zip(summ[f'{m}_mean'], summ[f'{m}_std'])]
    if summ['ext_accuracy_mean'].notna().any():  # external columns (Table III)
        for m, name in [('ext_accuracy', 'EXT acc'), ('ext_f1_macro', 'EXT F1'),
                        ('ext_recall_comminuted', 'EXT rec comm'), ('ext_recall_simple', 'EXT rec simple')]:
            table[name] = [fmt(a, b) if pd.notna(a) else '' for a, b in zip(summ[f'{m}_mean'], summ[f'{m}_std'])]
    ctx = load_context(args.results_dir, args.strict)
    md = to_md(table)
    if ctx['test_sizes']:
        md += '\n\nTest sets (images / duplicate groups): ' + ', '.join(
            f'seed {k}: {n}/{g}' for k, (n, g) in sorted(ctx['test_sizes'].items()))
    open(os.path.join(args.results_dir, 'summary.md'), 'w', encoding='utf-8').write(md + '\n')
    print('TEST SET, mean ± std over seeds\n' + md)

    for split, comps, suffix, strict in (('test', COMPARISONS, '', False),
                                         ('external', EXT_COMPARISONS, '_external', False),
                                         ('test', COMPARISONS, '_strict', True),
                                         ('external', EXT_COMPARISONS, '_external_strict', True)):
        if not strict or ctx['strict'] is not None:
            report_comparisons(df, split, comps, suffix, args, rng, ctx, strict)
    if ctx['strict'] is not None:
        strict_summary(df, summ, ctx, args.results_dir)

    mins = df.groupby(['method', 'backbone'])['minutes'].mean().round(0)
    print('\nMean minutes per run:\n' + mins.to_string())
    plot_curves(df, args.results_dir)


def strict_summary(df, summ, ctx, out_dir):
    """Accuracy / macro-F1 with and without the images that have a weak match (>= strict inliers)."""
    rows = []
    for _, r in df.iterrows():
        rec = {k: r[k] for k in KEY + ['seed']}
        for name, col, excl in (('test', 'preds', ctx['test_excl'].get(int(r.seed))),
                                ('ext', 'preds_external', ctx['ext_excl'])):
            if excl is None or not os.path.exists(r[col]):
                continue
            p = pd.read_csv(r[col])
            p = p[~p.rel_path.isin(excl)]
            y, yp = p.y_true.to_numpy(), p.y_pred.to_numpy()
            rec.update({f'{name}_acc': np.mean(y == yp), f'{name}_f1': macro_f1(y, yp)})
        rows.append(rec)
    st = pd.DataFrame(rows)
    pairs = [(c, base) for c, base in (('test_acc', 'accuracy'), ('test_f1', 'f1_macro'),
                                       ('ext_acc', 'ext_accuracy'), ('ext_f1', 'ext_f1_macro')) if c in st]
    if not pairs:
        return
    g = st.groupby(KEY)[[c for c, _ in pairs]].agg(['mean', 'std'])
    t = summ[KEY + ['n_seeds']].copy()
    keys = list(t[KEY].itertuples(index=False, name=None))
    for c, base in pairs:
        t[base] = [fmt(a, b) if pd.notna(a) else '' for a, b in zip(summ[f'{base}_mean'], summ[f'{base}_std'])]
        t[c.replace('_', ' ') + ' strict'] = [fmt(g.loc[k, (c, 'mean')], g.loc[k, (c, 'std')])
                                              if k in g.index and pd.notna(g.loc[k, (c, 'mean')]) else '' for k in keys]
    md = to_md(t)
    kept = [f"seed {k}: {ctx['test_sizes'][k][0]} -> {ctx['test_sizes'][k][0] - len(v)}"
            for k, v in sorted(ctx['test_excl'].items()) if k in ctx['test_sizes']]
    md += (f"\n\nStrict = without images that have a weak match (>= {ctx['strict']} inliers) to a training image "
           f"(test) or to any original (C17). Test images kept: {', '.join(kept) or 'n/a'}."
           + (f" C17 images dropped: {len(ctx['ext_excl'])}." if ctx['ext_excl'] is not None else ''))
    open(os.path.join(out_dir, 'summary_strict.md'), 'w', encoding='utf-8').write(md + '\n')
    print('\nSTRICT RE-SCORING\n' + md)


def report_comparisons(df, split, comps, suffix, args, rng, ctx=None, strict=False):
    rows = [r for a, b in comps if (r := compare(df, a, b, args.boot, rng, split, ctx, strict))]
    if rows:
        comp = pd.DataFrame(rows)
        comp['p_holm'] = holm(comp.p_boot_f1)
        comp.to_csv(os.path.join(args.results_dir, f'comparisons{suffix}.csv'), index=False)
        show = pd.DataFrame({
            'A vs B': comp.A + '  vs  ' + comp.B,
            'seeds': comp.seeds,
            'n img/groups per seed': comp.n_images_groups,
            'Δacc [95% CI]': [f'{d:+.3f} [{l:+.3f}, {h:+.3f}]' for d, l, h in zip(comp.d_acc, comp.d_acc_lo, comp.d_acc_hi)],
            'ΔF1 [95% CI]': [f'{d:+.3f} [{l:+.3f}, {h:+.3f}]' for d, l, h in zip(comp.d_f1, comp.d_f1_lo, comp.d_f1_hi)],
            'p (Holm)': [f'<{1 / args.boot:.0e}' if p == 0 else f'{p:.3g}' for p in comp.p_holm],
            'sign test p per seed (groups A/B better)': [f'{p} ({g})' for p, g in
                                                         zip(comp.p_sign_per_seed, comp.groups_a_b_better)],
        })
        md = to_md(show)
        open(os.path.join(args.results_dir, f'comparisons{suffix}.md'), 'w', encoding='utf-8').write(md + '\n')
        print(f'\nPAIRED COMPARISONS, {split.upper()} SET{" (STRICT)" if strict else ""} (A − B)\n' + md)
    else:
        print(f'\nno {split}{" strict" if strict else ""} comparison has both sides available yet')


if __name__ == '__main__':
    main()
