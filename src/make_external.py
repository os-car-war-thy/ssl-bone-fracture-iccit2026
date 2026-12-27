"""Step 2: external test set (Human Bone Fracture C17 or any folder-per-class dataset).

The trained models are evaluated on it unchanged (no training, no tuning).

* Class mapping by folder name (case-insensitive substring), default:
    comminuted -> 0 (Comminuted)
    transverse / oblique / spiral -> 1 (Simple = single fracture line)
  Everything else is excluded, including C17's "closed (simple)" class: "closed" refers to
  intact skin, not to a single fracture line.
* Images that are copies of ANY of the 2,384 originals are removed, with the same rule as step 1
  (identical file, pHash under flips/rotations, or DINOv2 shortlist + ORB/RANSAC verification, which
  catches crops, padding, text overlays and small rotations). The primary dataset's comminuted class
  was partly collected from the web, and C17 is web-sourced, so overlap is likely.
* Duplicates within the external set are reduced to one image; groups with conflicting
  labels are dropped.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

from make_splits import (IMG_EXT, INLIER_BANDS, band_gallery, candidates, cosine_sim, cross_distance, embed_images,
                         file_md5, hash_images, load_small, orb_features, union_find_groups, verify_pairs)

DEFAULT_MAP = [('comminut', 0), ('transverse', 1), ('oblique', 1), ('spiral', 1)]
CLASSES = ['Comminuted Bone Fracture', 'Simple Bone Fracture']


def find_external_root(exclude=None, search='/kaggle/input'):
    """A directory that has (somewhere below it) a 'comminut*' folder AND a 'transverse*' folder,
    and is not the primary dataset."""
    hits = []
    excl = os.path.normpath(exclude) if exclude else None
    for d in glob.glob(os.path.join(search, '**', ''), recursive=True):
        d = os.path.normpath(d)
        if excl and (d.startswith(excl) or excl.startswith(d)):  # the primary dataset and its ancestors
            continue
        try:
            names = [n.lower() for n in os.listdir(d) if os.path.isdir(os.path.join(d, n))]
        except OSError:
            continue
        if any('comminut' in n for n in names) and any('transverse' in n for n in names):
            hits.append(d)
    if not hits:
        raise FileNotFoundError('No external dataset with "comminuted" and "transverse" folders found. '
                                'Attach the C17 dataset or set EXTERNAL_ROOT.')
    return min(hits, key=len)


def collect(root, mapping):
    rows, skipped = [], {}
    for dirpath, _, files in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        parts = [] if rel_dir == '.' else rel_dir.replace('\\', '/').split('/')
        label = None
        for folder in reversed(parts):  # nearest folder that matches decides
            for pat, lab in mapping:
                if pat in folder.lower():
                    label = lab
                    break
            if label is not None:
                break
        for f in files:
            if not f.lower().endswith(IMG_EXT):
                continue
            if label is None:
                key = parts[-1] if parts else '.'
                skipped[key] = skipped.get(key, 0) + 1
                continue
            rows.append({'image_path': os.path.join(dirpath, f), 'rel_path': f'{rel_dir}/{f}'.replace('\\', '/'),
                         'label_idx': label, 'label': CLASSES[label], 'source_folder': parts[-1]})
    return pd.DataFrame(rows), skipped


def main(ext_root, orig_hash_npz, orig_root, out_dir, hamming_t=6, mapping=DEFAULT_MAP, min_per_class=50,
         min_inliers=20, topk=10):
    os.makedirs(out_dir, exist_ok=True)
    df, skipped = collect(ext_root, mapping)
    if df.empty:
        raise RuntimeError(f'no images matched {mapping} under {ext_root}')
    print('external root:', ext_root)
    print('matched folders:', df.groupby(['source_folder', 'label']).size().to_dict())
    print('excluded folders:', skipped)

    readable = []
    for p in df.image_path:
        try:
            Image.open(p).verify()
            readable.append(True)
        except Exception:
            readable.append(False)
    n_bad = int(len(df) - sum(readable))
    df = df[readable].reset_index(drop=True)

    imgs = load_small(df.image_path.tolist(), what='loading external images')
    He = hash_images(imgs)
    df['md5'] = file_md5(df.image_path.tolist())
    z = np.load(orig_hash_npz, allow_pickle=True)
    Ho, md5o, rel_o = z['H'].astype(np.float32), set(z['md5']), list(z['rel_path'])
    Eo, embed_model = z['E'].astype(np.float32), str(z['embed_model'])
    print(f'embedding {len(df)} external images with {embed_model} ...')
    Ee, Eef = embed_images(imgs, embed_model)

    ext_paths = df.image_path.tolist()
    orig_paths = [os.path.join(orig_root, r) for r in rel_o]

    # 1) overlap with the primary dataset (any of the 2,384 originals): same file, pHash, or verified copy
    D = cross_distance(He, Ho)
    S = cosine_sim(Ee, Eef, Eo)
    cand = [(i, j) for i, j in candidates(S, D, topk, same_set=False) if D[i, j] > hamming_t]
    need = sorted({j for _, j in cand})
    print(f'verifying {len(cand)} external-original candidate pairs with ORB + RANSAC ...')
    fe = orb_features(imgs)
    fo = dict(zip(need, orb_features(load_small([orig_paths[j] for j in need], what='loading shortlisted originals'))))
    inl = verify_pairs(cand, fe, fo, 'verifying external-original pairs')
    by_hash = D.min(axis=1) <= hamming_t
    by_ver = np.zeros(len(df), bool)
    for (i, j), v in inl.items():
        if v >= min_inliers:
            by_ver[i] = True
    overlap = by_hash | by_ver | df.md5.isin(md5o).values
    band_gallery(ext_paths, orig_paths, [(i, j, v, f'inliers={v} cos={S[i, j]:.2f} d={int(D[i, j])}')
                                         for (i, j), v in inl.items()], INLIER_BANDS,
                 os.path.join(out_dir, 'external_overlap_gallery.png'),
                 f'C17 (left) vs candidate original (right); removed if inliers >= {min_inliers} or d <= {hamming_t}')

    # 2) duplicates inside the external set (same rule)
    De = cross_distance(He, He)
    np.fill_diagonal(De, 99)
    Se = cosine_sim(Ee, Eef, Ee)
    Se = np.maximum(Se, Se.T)
    np.fill_diagonal(Se, -1)
    cand_e = [(i, j) for i, j in candidates(Se, De, topk, same_set=True) if De[i, j] > hamming_t]
    dup = [(i, j) for i, j in zip(*np.where(np.triu(De <= hamming_t, 1)))]
    dup += [p for p, v in verify_pairs(cand_e, fe, fe, 'verifying external-external pairs').items() if v >= min_inliers]
    for _, idx in df.groupby('md5').indices.items():
        dup += [(idx[0], j) for j in idx[1:]]
    df['group'] = union_find_groups(len(df), dup)
    conflicting = df.groupby('group').label_idx.transform('nunique') > 1

    keep = ~overlap & ~conflicting.values
    kept = df[keep].drop_duplicates('group', keep='first').reset_index(drop=True)
    kept[['image_path', 'rel_path', 'label_idx', 'label', 'source_folder', 'group']].to_csv(
        os.path.join(out_dir, 'external.csv'), index=False)

    counts = kept.label.value_counts().to_dict()
    audit = dict(external_root=ext_root, mapping=mapping, matched=int(len(df) + n_bad), unreadable=n_bad,
                 hamming_threshold=hamming_t, min_inliers=min_inliers, topk=topk,
                 overlap_with_primary_removed=int(overlap.sum()),
                 overlap_found_by_phash=int(by_hash.sum()), overlap_found_by_verification_only=int((by_ver & ~by_hash).sum()),
                 conflicting_label_groups_removed=int(df[conflicting].group.nunique()),
                 within_external_duplicates_removed=int((keep.sum()) - len(kept)),
                 final=int(len(kept)), final_per_class=counts,
                 final_per_folder=kept.source_folder.value_counts().to_dict(), excluded_folders=skipped)
    json.dump(audit, open(os.path.join(out_dir, 'external_audit.json'), 'w'), indent=2, default=str)
    print('EXTERNAL AUDIT:', json.dumps(audit, indent=2, default=str))
    small = [c for c in CLASSES if counts.get(c, 0) < min_per_class]
    if small:
        print(f'WARNING: fewer than {min_per_class} external images for {small}; '
              'the external confidence intervals will be wide.')
    return audit
