"""Shared helpers for the ICCIT 2026 revision reruns.

Every v2 notebook writes this file into its working directory (a %%writefile cell)
and imports it, so all runs use the same split, the same evaluation and the same
output format. Only `splits.csv` (made by 00_MAKE_SPLITS.ipynb) has to be attached
to the Kaggle notebook as an input dataset.
"""
import glob
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Same index order the original notebooks used (sorted folder names).
CLASSES = ['Comminuted Bone Fracture', 'Simple Bone Fracture']


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_split_csv(explicit=None):
    if explicit and os.path.exists(explicit):
        return explicit
    hits = glob.glob('/kaggle/input/**/splits.csv', recursive=True) + glob.glob('splits.csv')
    if not hits:
        raise FileNotFoundError('splits.csv not found. Attach the dataset made by 00_MAKE_SPLITS.')
    return hits[0]


def find_data_root(preferred=None):
    """The original notebooks mounted the dataset under different Kaggle slugs;
    fall back to whichever `Orginal` folder (sic, as shipped) is attached."""
    if preferred and os.path.isdir(preferred):
        return preferred
    hits = sorted(glob.glob('/kaggle/input/**/Orginal', recursive=True))
    if not hits:
        raise FileNotFoundError('No "Orginal" folder under /kaggle/input. Attach the X-ray Bone Fracture dataset.')
    return hits[0]


def rel_key(path, root):
    return os.path.relpath(path, root).replace('\\', '/')


def load_split(split_csv, data_root, seed, label_ratio):
    """Return dict of DataFrames: labeled / unlabeled / val / test.

    Columns: image_path, rel_path, label, label_idx, group.
    Labeled subsets are nested: the 10% set is inside the 20% set, which is inside 50%.
    """
    s = pd.read_csv(split_csv)
    s = s[s['seed'] == seed].copy()
    if s.empty:
        raise ValueError(f'seed {seed} not in {split_csv}; available: {sorted(pd.read_csv(split_csv).seed.unique())}')
    s['image_path'] = [os.path.join(data_root, r) for r in s['rel_path']]
    missing = [p for p in s['image_path'] if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f'{len(missing)} split images not under {data_root}, e.g. {missing[0]}')

    train = s[s['split'] == 'train']
    eps = 1e-9
    parts = {
        'labeled': train[train['label_frac'] <= label_ratio + eps],
        'unlabeled': train[train['label_frac'] > label_ratio + eps],
        'val': s[s['split'] == 'val'],
        'test': s[s['split'] == 'test'],
    }
    cols = ['image_path', 'rel_path', 'label', 'label_idx', 'group']
    parts = {k: v[cols].reset_index(drop=True) for k, v in parts.items()}
    check_no_group_overlap(parts)

    n = len(s)
    print(f'Split seed={seed}, label_ratio={label_ratio}:')
    for k, v in parts.items():
        dist = v['label_idx'].value_counts().sort_index().to_dict()
        print(f'  {k:<10} {len(v):5d} ({len(v) / n * 100:4.1f}% of originals)  class counts {dist}')
    print('  group overlap check: passed (no near-duplicate group crosses train/val/test)')
    return parts


def check_no_group_overlap(parts):
    train_g = set(parts['labeled']['group']) | set(parts['unlabeled']['group'])
    val_g, test_g = set(parts['val']['group']), set(parts['test']['group'])
    bad = {'train-val': train_g & val_g, 'train-test': train_g & test_g, 'val-test': val_g & test_g}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        raise RuntimeError(f'Group leakage across partitions: { {k: len(v) for k, v in bad.items()} }')


def indices_for(all_paths, data_root, part_df):
    """Map a split partition onto positions in a notebook's own path list
    (ImageFolder.samples, BoneFractureDataset.images, ...)."""
    pos = {rel_key(p, data_root): i for i, p in enumerate(all_paths)}
    missing = [r for r in part_df['rel_path'] if r not in pos]
    if missing:
        raise KeyError(f'{len(missing)} split paths not in this notebook\'s file list, e.g. {missing[0]}')
    return [pos[r] for r in part_df['rel_path']]


@torch.no_grad()
def ema_update(teacher, student, decay):
    """Mean Teacher EMA. Parameters are averaged; buffers (BatchNorm running
    mean/var) are copied from the student. Without the buffer copy a CNN teacher
    keeps ImageNet BN statistics and collapses to chance accuracy."""
    for t, s in zip(teacher.parameters(), student.parameters()):
        t.mul_(decay).add_(s.detach(), alpha=1 - decay)
    for t, s in zip(teacher.buffers(), student.buffers()):
        t.copy_(s)


class FlexMatchThreshold:
    """Curriculum pseudo-labelling from FlexMatch (Zhang et al., NeurIPS 2021).

    Per-class learning effect sigma_c = number of unlabeled samples whose most
    recent confident (> tau) prediction is class c. Normalised beta_c (with
    threshold warm-up) is mapped by M(x) = x / (2 - x), giving a per-class
    threshold tau * M(beta_c). Matches the official TorchSSL/USB implementation.
    """

    def __init__(self, n_unlabeled, num_classes, tau=0.95, warmup=True, device='cpu'):
        self.tau = tau
        self.warmup = warmup
        self.num_classes = num_classes
        self.selected = torch.full((n_unlabeled,), -1, dtype=torch.long, device=device)
        self.classwise_acc = torch.zeros(num_classes, device=device)

    @torch.no_grad()
    def _update_classwise_acc(self):
        used = self.selected[self.selected >= 0]
        counts = torch.bincount(used, minlength=self.num_classes).float()
        n_unused = (self.selected < 0).sum().float()
        if max(counts.max(), n_unused) < len(self.selected):
            denom = torch.maximum(counts.max(), n_unused) if self.warmup else counts.max()
            if denom > 0:
                self.classwise_acc = counts / denom

    @torch.no_grad()
    def mask(self, probs, idx):
        """probs: softmax of weak-view logits (B, C); idx: unlabeled-set positions (B,)."""
        self._update_classwise_acc()
        max_probs, pseudo = probs.max(dim=1)
        beta = self.classwise_acc[pseudo]
        mask = max_probs >= self.tau * (beta / (2.0 - beta))
        over = max_probs >= self.tau
        if over.any():
            self.selected[idx.to(self.selected.device)[over]] = pseudo[over]
        return mask.float(), pseudo

    def thresholds(self):
        b = self.classwise_acc
        return (self.tau * b / (2.0 - b)).tolist()


# ---------------------------------------------------------------- augmentation guard
_RANDOM_HINTS = ('Random', 'Jitter', 'Augment', 'AugMix', 'Noise', 'Blur', 'Erasing',
                 'Elastic', 'Perspective', 'MixUp', 'CutMix', 'Cutout')


def _op_names(t):
    if t is None:
        return []
    inner = getattr(t, 'transforms', None)
    if inner is None:
        return [type(t).__name__]
    return [name for x in inner for name in _op_names(x)]


def _random_ops(t):
    return [o for o in _op_names(t) if any(h in o for h in _RANDOM_HINTS)]


def audit_transforms(train, eval):
    """Protocol: split first, then augment the training partitions only.
    Prints the random ops per training transform and raises if any val/test
    transform contains a random op."""
    print('Augmentation audit (augmentation on training partitions only):')
    for name, t in train.items():
        print(f'  train  {name:<17} random ops: {", ".join(_random_ops(t)) or "none"}')
    for name, t in eval.items():
        bad = _random_ops(t)
        print(f'  eval   {name:<17} ops: {", ".join(_op_names(t))}')
        if bad:
            raise RuntimeError(f'{name} transform contains random augmentation: {bad}')
    print('  passed: val/test transforms are deterministic')


# ---------------------------------------------------------------- evaluation
def default_eval_transform(size=224):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class _EvalDataset(torch.utils.data.Dataset):
    def __init__(self, df, transform):
        self.paths, self.labels, self.t = list(df['image_path']), list(df['label_idx']), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        return self.t(Image.open(self.paths[i]).convert('RGB')), self.labels[i]


@torch.no_grad()
def predict(model, df, device, transform=None, batch_size=32, num_workers=2):
    transform = transform or default_eval_transform()
    if _random_ops(transform):
        raise RuntimeError(f'evaluation transform has random ops: {_random_ops(transform)}')
    loader = torch.utils.data.DataLoader(_EvalDataset(df, transform), batch_size=batch_size,
                                         shuffle=False, num_workers=num_workers)
    was_training = model.training if isinstance(model, nn.Module) else False
    if isinstance(model, nn.Module):
        model.eval()
    probs = []
    for x, _ in loader:
        out = model(x.to(device))
        out = out.logits if hasattr(out, 'logits') else out
        probs.append(torch.softmax(out.float(), dim=1).cpu())
    if was_training:
        model.train()
    return torch.cat(probs).numpy()


def compute_metrics(y, pred, prob_simple=None):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
    p, r, f, _ = precision_recall_fscore_support(y, pred, average='macro', zero_division=0)
    _, rc, _, _ = precision_recall_fscore_support(y, pred, average=None, labels=[0, 1], zero_division=0)
    m = {'accuracy': accuracy_score(y, pred), 'precision_macro': p, 'recall_macro': r, 'f1_macro': f,
         'recall_comminuted': rc[0], 'recall_simple': rc[1]}
    if prob_simple is not None and len(set(y)) == 2:
        m['auc'] = roc_auc_score(y, prob_simple)
    return {k: float(v) for k, v in m.items()}


def final_eval(model, parts, device, run_name, meta, out_dir='results', transform=None, num_workers=2):
    """Evaluate on val and test with one shared protocol; save per-image
    predictions (needed for McNemar / paired bootstrap) and a metrics JSON.
    Download the `results/` folder from the Kaggle output after each run."""
    os.makedirs(out_dir, exist_ok=True)
    record = dict(meta, run_name=run_name)
    # 'external' (optional): a second dataset, evaluated with the same model, unchanged
    for split in [s for s in ('val', 'test', 'external') if s in parts and len(parts[s])]:
        df = parts[split]
        prob = predict(model, df, device, transform, num_workers=num_workers)
        pred = prob.argmax(1)
        y = df['label_idx'].to_numpy()
        record[split] = compute_metrics(y, pred, prob[:, 1])
        pd.DataFrame({'rel_path': df['rel_path'], 'y_true': y, 'y_pred': pred,
                      'p_comminuted': prob[:, 0], 'p_simple': prob[:, 1]}
                     ).to_csv(os.path.join(out_dir, f'{run_name}_{split}_preds.csv'), index=False)
    with open(os.path.join(out_dir, f'{run_name}_metrics.json'), 'w') as fh:
        json.dump(record, fh, indent=2)
    t = record['test']
    print(f"[{run_name}] TEST  acc={t['accuracy']:.4f}  P={t['precision_macro']:.4f}  "
          f"R={t['recall_macro']:.4f}  F1={t['f1_macro']:.4f}  AUC={t.get('auc', float('nan')):.4f}")
    print(f"[{run_name}] VAL   acc={record['val']['accuracy']:.4f}  F1={record['val']['f1_macro']:.4f}")
    if 'external' in record:
        e = record['external']
        print(f"[{run_name}] EXTERNAL acc={e['accuracy']:.4f}  F1={e['f1_macro']:.4f}  recall comminuted/simple="
              f"{e['recall_comminuted']:.3f}/{e['recall_simple']:.3f}  (n={len(parts['external'])})")
    print(f'Saved to {out_dir}/{run_name}_*')
    return record
