"""Step 1: near-duplicate audit of the 2,384 originals and leakage-safe splits.

Two images are treated as the same radiograph (same group, never split across partitions) if
  (a) their files are identical (MD5), or
  (b) their 64-bit DCT perceptual hashes are within HAMMING_T bits under some flip/90-degree rotation
      (exact copies, mirrors, re-encodes), or
  (c) they are geometrically verified copies: DINOv2 embeddings shortlist each image's TOPK most
      similar images (plus its 5 nearest by pHash and any pair within pHash 12), and a candidate pair is confirmed if ORB keypoints match under one similarity
      transform (RANSAC) with >= MIN_INLIERS inliers. This catches crops, padding, text overlays and
      small rotations, which (b) misses, without the chaining a global similarity threshold causes.

Also audits the OLD random split of the submitted notebooks, and writes splits.csv: per seed a
group-wise, class-stratified 80/10/10 split with nested 10/20/50 % labeled subsets.
"""
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

CLASSES = ['Comminuted Bone Fracture', 'Simple Bone Fracture']
IMG_EXT = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
DEFAULT_EMBED = 'vit_small_patch14_dinov2.lvd142m'
INLIER_BANDS = [(200, 10 ** 6), (100, 200), (60, 100), (40, 60), (30, 40), (20, 30), (12, 20)]


# ------------------------------------------------------------------ loading (each file decoded once)
def _progress(k, n, t0, what, step=1):
    """Print elapsed time and ETA each time another 10% of the n items is done (k = last finished index)."""
    every = max(1, n // 10)
    if (k + 1) // every > (k + 1 - step) // every or k + 1 == n:
        el = time.time() - t0
        print(f'  {what}: {k + 1}/{n}  ({el / 60:.1f} min elapsed, ~{el / (k + 1) * (n - k - 1) / 60:.1f} min left)',
              flush=True)


def load_small(paths, max_side=512, what='loading images'):
    """Grayscale images with the longest side <= max_side (JPEGs are downscaled while decoding)."""
    out, t0 = [], time.time()
    for k, p in enumerate(paths):
        im = Image.open(p)
        if im.format == 'JPEG':
            im.draft('L', (max_side, max_side))
        im = im.convert('L')
        im.thumbnail((max_side, max_side), Image.BILINEAR)
        out.append(im)
        _progress(k, len(paths), t0, what)
    return out


def file_md5(paths):
    out = []
    for p in paths:
        with open(p, 'rb') as fh:
            out.append(hashlib.md5(fh.read()).hexdigest())
    return out


# ------------------------------------------------------------------ (b) perceptual hash
def dihedral(img):
    out = []
    for k in range(4):
        r = img.rotate(90 * k, expand=True)
        out += [r, r.transpose(Image.FLIP_LEFT_RIGHT)]
    return out


def phash_bits(img):
    a = np.asarray(img.convert('L').resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dctn(a, norm='ortho')[:8, :8]
    return (d > np.median(d)).flatten()


def hash_images(imgs):
    """H[i, k] = 64-bit pHash of the k-th flip/rotation of image i (imgs: list of PIL images)."""
    H = np.zeros((len(imgs), 8, 64), dtype=np.float32)
    for i, img in enumerate(imgs):
        small = img.copy()
        small.thumbnail((128, 128), Image.LANCZOS)  # pHash works on 32x32 anyway
        for k, v in enumerate(dihedral(small)):
            H[i, k] = phash_bits(v)
    return H


def cross_distance(HA, HB):
    """D[i, j] = smallest Hamming distance between any flip/rotation of A_i and B_j."""
    def one_way(X, Y):
        A = X.reshape(-1, 64)
        B = Y[:, 0, :]
        m = A @ B.T + (1 - A) @ (1 - B).T
        return (64 - m).reshape(len(X), 8, len(Y)).min(axis=1)
    return np.minimum(one_way(HA, HB), one_way(HB, HA).T)


# ------------------------------------------------------------------ (c) shortlist + geometric verification
def embed_images(imgs, model_name=DEFAULT_EMBED, batch=32, what='embedding'):
    """L2-normalised DINOv2 embeddings of each image and of its mirror (used only to shortlist candidates)."""
    import torch
    import torch.nn.functional as F
    import timm
    from torchvision import transforms
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(os.cpu_count() or 4)
    model = timm.create_model(model_name, pretrained=True, num_classes=0, img_size=224).eval().to(dev)
    print(f'  model ready on {dev} ({torch.get_num_threads()} CPU threads); progress is printed every 10%', flush=True)
    t = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    E, Ef, t0 = [], [], time.time()
    with torch.inference_mode():
        for i in range(0, len(imgs), batch):
            x = torch.stack([t(im.convert('RGB')) for im in imgs[i:i + batch]]).to(dev)
            E.append(F.normalize(model(x).float(), dim=1).cpu())
            Ef.append(F.normalize(model(torch.flip(x, dims=[3])).float(), dim=1).cpu())
            done = min(i + batch, len(imgs))
            _progress(done - 1, len(imgs), t0, f'{what} ({dev})', step=done - i)
    return torch.cat(E).numpy(), torch.cat(Ef).numpy()


def cosine_sim(EA, EAf, EB):
    """S[i, j] = max cosine between image A_i (or its mirror) and B_j."""
    return np.maximum(EA @ EB.T, EAf @ EB.T)


def orb_features(imgs, n=1500):
    """ORB keypoints/descriptors of each image (already <= 512 px) and of its mirror."""
    import cv2
    orb = cv2.ORB_create(nfeatures=n)
    feats = []
    for im in imgs:
        g = np.asarray(im, dtype=np.uint8)
        views = []
        for img in (g, np.ascontiguousarray(g[:, ::-1])):
            kp, des = orb.detectAndCompute(img, None)
            views.append((np.float32([k.pt for k in kp]).reshape(-1, 2), des))
        feats.append(views)
    return feats


def verify(fa, fb):
    """Largest RANSAC inlier count of a similarity transform mapping A (or its mirror) onto B."""
    import cv2
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pb, db = fb[0]
    if db is None or len(db) < 8:
        return 0
    best = 0
    for pa, da in fa:
        if da is None or len(da) < 8:
            continue
        good = [m[0] for m in matcher.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < 8:
            continue
        src = pa[[g.queryIdx for g in good]]
        dst = pb[[g.trainIdx for g in good]]
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=6.0)
        if M is None or inl is None:
            continue
        scale = float(np.hypot(M[0, 0], M[0, 1]))
        if 0.33 < scale < 3.0:  # reject degenerate transforms
            best = max(best, int(inl.sum()))
    return best


def verify_pairs(pairs, feats_a, feats_b, what='verifying'):
    """verify() for many pairs on all CPU cores (OpenCV releases the GIL)."""
    from concurrent.futures import ThreadPoolExecutor
    out, t0 = {}, time.time()
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        for k, (p, v) in enumerate(zip(pairs, ex.map(lambda ij: verify(feats_a[ij[0]], feats_b[ij[1]]), pairs))):
            out[p] = v
            _progress(k, len(pairs), t0, what)
    return out


def candidates(S, D, topk, same_set, hamming_k=5, hamming_max=12):
    """Pairs (i, j) to verify, bounded per image: the topk most similar images by embedding, the hamming_k
    closest by pHash (copies with large rotation wedges rank low by embedding), and any pair with
    pHash distance <= hamming_max."""
    cand = set()

    def add(i, j):
        if not (same_set and i == j):
            cand.add((min(i, j), max(i, j)) if same_set else (int(i), int(j)))

    ncol = S.shape[1]
    for M, k in ((-S, topk), (D, hamming_k)):
        k = min(k, ncol - (1 if same_set else 0))
        if k > 0:
            nn = np.argpartition(M, kth=k - 1, axis=1)[:, :k]
            for i, row in enumerate(nn):
                for j in row:
                    add(i, int(j))
    for i, j in zip(*np.where(D <= hamming_max)):
        add(int(i), int(j))
    return sorted(cand)


def union_find_groups(n, pairs):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    return np.array([find(i) for i in range(n)])


# ------------------------------------------------------------------ galleries (for choosing thresholds by eye)
def band_gallery(paths_a, paths_b, rows, bands, out_png, title, per_band=3):
    """rows: (i, j, value, caption). One gallery row per band of `value` (highest band first)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sel_rows = []
    for lo, hi in bands:
        sel = sorted([r for r in rows if lo <= r[2] < hi], key=lambda r: r[2])[:per_band]  # lowest in band first
        if sel:
            sel_rows.append(sel)
    if not sel_rows:
        return
    fig, ax = plt.subplots(len(sel_rows), 2 * per_band, figsize=(2.3 * per_band * 2, 2.6 * len(sel_rows)), squeeze=False)
    for r, sel in enumerate(sel_rows):
        for c in range(per_band):
            for k in range(2):
                a = ax[r, 2 * c + k]
                a.axis('off')
                if c < len(sel):
                    i, j, v, cap = sel[c]
                    p = (paths_a if k == 0 else paths_b)[i if k == 0 else j]
                    a.imshow(Image.open(p).convert('L'), cmap='gray')
                    a.set_title(f'{cap}\n{os.path.basename(p)[:18]}', fontsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=100)
    plt.close(fig)


def hamming_rows(D, limit=12):
    iu = np.triu_indices(len(D), 1)
    return [(i, j, int(D[i, j]), f'd={int(D[i, j])}') for i, j in zip(*iu) if D[i, j] <= limit]


# ------------------------------------------------------------------ main
def main(data_root, out_dir, seeds=(42, 7, 2026), hamming_t=6, min_inliers=20, topk=10, embed_model=DEFAULT_EMBED):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for cls in CLASSES:
        for f in sorted(os.listdir(os.path.join(data_root, cls))):
            if f.lower().endswith(IMG_EXT):
                rows.append({'rel_path': f'{cls}/{f}', 'label': cls, 'label_idx': CLASSES.index(cls)})
    df = pd.DataFrame(rows)
    n = len(df)
    paths = [os.path.join(data_root, r) for r in df.rel_path]
    print(f'{n} original images:', df.label.value_counts().to_dict())

    imgs = load_small(paths)
    md5 = file_md5(paths)
    H = hash_images(imgs)
    df['md5'] = md5
    D = cross_distance(H, H)
    np.fill_diagonal(D, 99)
    print('exact duplicate files (MD5):', n - df.md5.nunique())
    print('nearest-neighbour pHash distance, counts for 0..12:',
          pd.Series(D.min(axis=1)).value_counts().sort_index().loc[:12].to_dict())
    band_gallery(paths, paths, hamming_rows(D), [(d, d + 1) for d in range(13)],
                 os.path.join(out_dir, 'dup_gallery.png'), f'pHash: closest pairs (grouped if d <= {hamming_t})')

    print(f'embedding {n} images with {embed_model} (shortlist only) ...')
    E, Ef = embed_images(imgs, embed_model)
    S = cosine_sim(E, Ef, E)
    S = np.maximum(S, S.T)
    np.fill_diagonal(S, -1)
    cand = [(i, j) for i, j in candidates(S, D, topk, same_set=True) if D[i, j] > hamming_t]
    print(f'verifying {len(cand)} candidate pairs with ORB + RANSAC ...')
    feats = orb_features(imgs)
    inl = verify_pairs(cand, feats, feats)
    band_gallery(paths, paths, [(i, j, v, f'inliers={v} cos={S[i, j]:.2f} d={int(D[i, j])}') for (i, j), v in inl.items()],
                 INLIER_BANDS, os.path.join(out_dir, 'dup_gallery_verified.png'),
                 f'Geometric verification of pairs pHash missed (grouped if inliers >= {min_inliers}); lowest of each band shown')
    np.savez_compressed(os.path.join(out_dir, 'hashes_orig.npz'), H=H.astype(np.uint8), rel_path=df.rel_path.values,
                        md5=np.array(md5), E=E.astype(np.float16), Ef=Ef.astype(np.float16), embed_model=embed_model)

    ph_pairs = [(i, j) for i, j in zip(*np.where(np.triu(D <= hamming_t, 1)))]
    vf_pairs = [p for p, v in inl.items() if v >= min_inliers]
    md5_pairs = [(idx[0], j) for _, idx in df.groupby('md5').indices.items() for j in idx[1:]]
    pairs = ph_pairs + vf_pairs + md5_pairs
    df['group'] = union_find_groups(n, pairs)
    gsize = df.groupby('group').size()
    mixed_groups = [sorted(df.rel_path[df.group == g]) for g, k in df.groupby('group').label_idx.nunique().items() if k > 1]
    pd.DataFrame([(df.rel_path[i], df.rel_path[j], int(D[i, j]), round(float(S[i, j]), 3), inl.get((i, j), ''),
                   'phash' if D[i, j] <= hamming_t else ('verified' if (i, j) in inl else 'md5')) for i, j in pairs],
                 columns=['a', 'b', 'hamming', 'cosine', 'inliers', 'found_by']).to_csv(
        os.path.join(out_dir, 'dup_pairs.csv'), index=False)
    if gsize.max() > 10:
        print(f'WARNING: largest duplicate group has {gsize.max()} images; check dup_gallery_verified.png '
              'and raise MIN_INLIERS if unrelated images are being matched.')

    # audit of the submitted split (FixMatch-ViT / Mean Teacher notebooks: os.listdir order, random_state=42)
    old = []
    for cls in os.listdir(data_root):
        cp = os.path.join(data_root, cls)
        if os.path.isdir(cp):
            old += [f'{cls}/{f}' for f in os.listdir(cp) if f.lower().endswith(IMG_EXT)]
    old = pd.DataFrame({'rel_path': old}).merge(df[['rel_path', 'label_idx', 'group']], on='rel_path')
    tr, tmp = train_test_split(old, test_size=0.2, stratify=old.label_idx, random_state=42)
    te, va = train_test_split(tmp, test_size=0.5, stratify=tmp.label_idx, random_state=42)
    leak_te, leak_va = int(te.group.isin(set(tr.group)).sum()), int(va.group.isin(set(tr.group)).sum())

    out = []
    for seed in seeds:
        folds = [t for _, t in StratifiedGroupKFold(10, shuffle=True, random_state=seed).split(df, df.label_idx, df.group)]
        split = np.array(['train'] * n, dtype=object)
        split[folds[0]], split[folds[1]] = 'test', 'val'
        tr_idx = np.where(split == 'train')[0]
        sub = [tr_idx[t] for _, t in StratifiedGroupKFold(10, shuffle=True, random_state=seed)
               .split(tr_idx, df.label_idx.values[tr_idx], df.group.values[tr_idx])]
        frac = np.full(n, np.nan)
        frac[tr_idx] = 1.0
        frac[sub[0]], frac[sub[1]] = 0.1, 0.2
        for k in (2, 3, 4):
            frac[sub[k]] = 0.5
        s = df[['rel_path', 'label', 'label_idx', 'group']].copy()
        s['seed'], s['split'], s['label_frac'] = seed, split, frac
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            assert not set(s.group[s.split == a]) & set(s.group[s.split == b]), (seed, a, b)
        out.append(s)
        print(f'seed {seed}: ' + ', '.join(f'{k}={v}' for k, v in s.split.value_counts().items())
              + f" | labeled @10/20/50%: {int((frac <= .1).sum())}/{int((frac <= .2).sum())}/{int((frac <= .5).sum())}")
    pd.concat(out, ignore_index=True).to_csv(os.path.join(out_dir, 'splits.csv'), index=False)

    audit = dict(n_originals=n, exact_duplicates=int(n - df.md5.nunique()), hamming_threshold=hamming_t,
                 min_inliers=min_inliers, topk=topk, embed_model=embed_model, candidates_verified=len(cand),
                 duplicate_pairs_phash=len(ph_pairs), duplicate_pairs_verified_only=len(vf_pairs),
                 n_groups=int(df.group.nunique()), images_in_multi_groups=int(gsize[gsize > 1].sum()),
                 largest_group=int(gsize.max()), groups_with_both_labels=len(mixed_groups),
                 both_label_groups=mixed_groups,  # inspect: a false match or a labelling error?
                 old_split_test_with_dup_in_train=f'{leak_te}/{len(te)}',
                 old_split_val_with_dup_in_train=f'{leak_va}/{len(va)}')
    json.dump(audit, open(os.path.join(out_dir, 'split_audit.json'), 'w'), indent=2)
    print('AUDIT (for the response letter):', json.dumps(audit, indent=2))
    return audit
