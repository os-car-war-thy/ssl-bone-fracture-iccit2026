"""Sensitivity audit for copies weaker than the grouping rule (MIN_INLIERS).

Step 1 groups two originals when ORB+RANSAC finds >= MIN_INLIERS (20) matching keypoints, and step 2 drops a C17
image on the same rule. Some true copies match with fewer inliers (heavy crops, watermarks, text overlays).
This scan records every weaker match (>= LOW inliers) that the rule left in place:

  near_copies_primary.csv   pairs of originals in DIFFERENT groups with >= LOW inliers
  external_near.csv         each C17 image in external.csv: best inlier count against any original
  near_copy_audit.json      per seed: test/val images with a weak match to a train image (>= STRICT inliers);
                            C17 images with a weak match to any original
  near_copies_primary.png / external_near.png / mixed_label_links.png   galleries by inlier band

Nothing is retrained: aggregate_results.py re-scores the saved predictions without the flagged test/C17 images
("strict" columns), which shows whether these weak matches change any result.
"""
import json
import os

import numpy as np
import pandas as pd

from make_splits import (band_gallery, candidates, cosine_sim, cross_distance, embed_images, hash_images, load_small,
                         orb_features, verify_pairs)

LOW = 8       # recorded and shown in the galleries
STRICT = 10   # excluded in the strict re-scoring
BANDS = [(15, 20), (12, 15), (10, 12), (8, 10)]


def main(splits_csv, hashes_npz, data_root, out_dir='.', external_csv=None, min_inliers=20, topk=20,
         strict=STRICT, low=LOW):
    z = np.load(hashes_npz, allow_pickle=True)
    rel = list(z['rel_path'])
    H, E, Ef = z['H'].astype(np.float32), z['E'].astype(np.float32), z['Ef'].astype(np.float32)
    sp = pd.read_csv(splits_csv)
    info = sp.drop_duplicates('rel_path').set_index('rel_path')
    g = info.group.loc[rel].to_numpy()
    lab = info.label.loc[rel].to_numpy()
    paths = [os.path.join(data_root, r) for r in rel]
    imgs = load_small(paths, what='loading originals')
    feats = orb_features(imgs)
    audit = dict(low=low, strict=strict, min_inliers=min_inliers, topk=topk)

    # ---- 1) originals in different groups (the split keeps groups apart, so these are the only possible leaks)
    D = cross_distance(H, H)
    np.fill_diagonal(D, 99)
    S = cosine_sim(E, Ef, E)
    S = np.maximum(S, S.T)
    np.fill_diagonal(S, -1)
    cand = [(i, j) for i, j in candidates(S, D, topk, same_set=True) if g[i] != g[j]]
    print(f'verifying {len(cand)} candidate pairs across groups ...')
    inl = verify_pairs(cand, feats, feats, 'verifying cross-group pairs')
    near = [(i, j, v) for (i, j), v in inl.items() if v >= low]
    pd.DataFrame([(rel[i], rel[j], v, int(D[i, j]), round(float(S[i, j]), 3)) for i, j, v in near],
                 columns=['a', 'b', 'inliers', 'hamming', 'cosine']).to_csv(
        os.path.join(out_dir, 'near_copies_primary.csv'), index=False)
    band_gallery(paths, paths, [(i, j, v, f'inliers={v} cos={S[i, j]:.2f} d={int(D[i, j])}') for i, j, v in near],
                 BANDS, os.path.join(out_dir, 'near_copies_primary.png'),
                 f'Originals in different groups with {low}-{min_inliers - 1} inliers (strict re-scoring drops >= {strict})')
    audit['cross_group_candidates'] = len(cand)
    audit['cross_group_pairs_by_band'] = {f'{lo}-{hi - 1}': sum(lo <= v < hi for _, _, v in near) for lo, hi in BANDS}
    audit['cross_group_pairs_at_or_above_min_inliers'] = sum(v >= min_inliers for _, _, v in near)
    strong = [(rel[i], rel[j]) for i, j, v in near if v >= strict]
    per_seed = {}
    for seed, s in sp.groupby('seed'):
        part = dict(zip(s.rel_path, s.split))
        rec = {}
        for split in ('test', 'val'):
            hit = {a for a, b in strong if part[a] == split and part[b] == 'train'} | \
                  {b for a, b in strong if part[b] == split and part[a] == 'train'}
            rec[f'{split}_with_weak_match_in_train'] = f'{len(hit)}/{int((s.split == split).sum())}'
        rec['test_groups'] = int(s[s.split == 'test'].group.nunique())
        per_seed[str(seed)] = rec
    audit['per_seed'] = per_seed

    # ---- 2) the links that put both labels into one group (labelling error or false match?)
    dp_path = os.path.join(os.path.dirname(os.path.abspath(splits_csv)), 'dup_pairs.csv')
    if os.path.exists(dp_path):
        dp = pd.read_csv(dp_path)
        dp = dp[dp.a.map(info.label) != dp.b.map(info.label)]
        pos = {r: k for k, r in enumerate(rel)}
        rows = [(pos[a], pos[b], float(v) if v != '' and pd.notna(v) else 999.0, f'{fb} inliers={v} d={h}')
                for a, b, v, h, fb in zip(dp.a, dp.b, dp.inliers, dp.hamming, dp.found_by)]
        rows = sorted(rows, key=lambda r: r[2])[:12]  # weakest cross-label links first
        band_gallery(paths, paths, rows, [(0, 10 ** 6)], os.path.join(out_dir, 'mixed_label_links.png'),
                     'Weakest links joining a Comminuted (left) and a Simple (right) image into one group', per_band=6)
        audit['cross_label_links'] = int(len(dp))

    # ---- 3) C17 images vs every original
    if external_csv and os.path.exists(external_csv):
        ext = pd.read_csv(external_csv)
        eimgs = load_small(ext.image_path.tolist(), what='loading external images')
        He = hash_images(eimgs)
        Ee, Eef = embed_images(eimgs, str(z['embed_model']), what='embedding external')
        De = cross_distance(He, H)
        Se = cosine_sim(Ee, Eef, E)
        cand = candidates(Se, De, topk, same_set=False)
        inl = verify_pairs(cand, orb_features(eimgs), feats, 'verifying external-original pairs')
        best = np.zeros(len(ext), int)
        arg = De.argmin(axis=1)
        for (i, j), v in inl.items():
            if v > best[i]:
                best[i], arg[i] = v, j
        ext_near = pd.DataFrame({'rel_path': ext.rel_path, 'max_inliers': best,
                                 'best_original': [rel[j] for j in arg],
                                 'min_hamming': De.min(axis=1).astype(int), 'max_cosine': Se.max(axis=1).round(3)})
        ext_near.to_csv(os.path.join(out_dir, 'external_near.csv'), index=False)
        band_gallery(ext.image_path.tolist(), paths,
                     [(i, int(arg[i]), int(best[i]), f'inliers={best[i]} cos={Se[i, arg[i]]:.2f}')
                      for i in range(len(ext)) if best[i] >= low], BANDS,
                     os.path.join(out_dir, 'external_near.png'),
                     f'C17 (left) vs best original (right), {low}-{min_inliers - 1} inliers '
                     f'(strict re-scoring drops >= {strict})')
        flagged = ext_near.max_inliers >= strict
        audit['external'] = dict(n=int(len(ext)), weak_match_ge_strict=int(flagged.sum()),
                                 by_band={f'{lo}-{hi - 1}': int(((best >= lo) & (best < hi)).sum()) for lo, hi in BANDS},
                                 at_or_above_min_inliers=int((best >= min_inliers).sum()),
                                 strict_per_class=ext[~flagged.values].label.value_counts().to_dict())
    json.dump(audit, open(os.path.join(out_dir, 'near_copy_audit.json'), 'w'), indent=2)
    print('NEAR-COPY AUDIT:', json.dumps(audit, indent=2))
    return audit
