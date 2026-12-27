"""Build the single Kaggle notebook for the revision reruns.

    python src/build_notebooks.py      ->  notebooks/BF_REVISION_ALL.ipynb

The notebook embeds (via %%writefile) bf_common.py, make_splits.py, make_external.py,
ssl_train.py and aggregate_results.py, so the only inputs are the two datasets.
Regenerate after editing any of those files.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / 'notebooks'
EMBED = {
    'bf_common.py': ROOT / 'bf_common.py',
    'make_splits.py': ROOT / 'src' / 'make_splits.py',
    'make_external.py': ROOT / 'src' / 'make_external.py',
    'near_copy_audit.py': ROOT / 'src' / 'near_copy_audit.py',
    'ssl_train.py': ROOT / 'src' / 'ssl_train.py',
    'aggregate_results.py': ROOT / 'analysis' / 'aggregate_results.py',
}


def code(src):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': src.strip('\n').splitlines(keepends=True)}


def md(src):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': src.strip('\n').splitlines(keepends=True)}


INTRO = md('''
# Bone-fracture SSL: all revision experiments in one notebook (ICCIT 2026)

**Kaggle settings:** Accelerator **GPU T4 x2** · Internet **on** · then *Save Version → Save & Run All*.

**Inputs (Add Input):**
1. X-ray Bone Fracture Dataset (Mendeley 8d9kn57pdj; the `Orginal` folder is used)
2. Human Bone Fracture C17 (external test set; leave out and set `USE_EXTERNAL = False` to skip)
3. *From the 2nd session on:* this notebook's own previous output (to resume)

**What it does:** step 1 makes the duplicate audit and the leakage-safe splits; step 2 builds the external set
(C17 comminuted vs transverse/oblique/spiral, minus any image that duplicates one of the 2,384 originals);
step 3 runs every experiment, one per GPU, in priority order; step 4 writes the tables, tests and figure.

**Sessions:** all runs need more than one 12-hour session. Kaggle keeps the output only when the notebook
finishes, so the notebook watches the clock: it starts no run that would not finish by `TIME_BUDGET_H`, stops
anything still running at `HARD_STOP_H`, and ends normally. For the next session, attach this notebook's output
as an input and run it again. Finished runs, the splits and the external set are reused, and only the
remaining runs are trained. Step 4 always summarises everything finished so far.

`SMOKE_TEST = True` checks the whole pipeline in about 15 minutes (two tiny runs).
''')

CONFIG = code('''
import time; T0 = time.time()     # session clock

SMOKE_TEST = False
TIME_BUDGET_H = 11.0   # no run is started unless it is expected to finish by then
HARD_STOP_H = 11.5     # runs still going are stopped (and redone next session) so the notebook can finish
HAMMING_T = 6          # pHash duplicate threshold (bits of 64): exact copies up to flips/90-degree rotations
MIN_INLIERS = 20       # copies with crops/padding/overlays/small rotations: DINOv2 shortlists TOPK neighbours,
TOPK = 20              # ORB+RANSAC confirms a pair if >= MIN_INLIERS keypoints match under one transform.
                       # Check dup_gallery_verified.png: pairs at/above MIN_INLIERS must be the same image.
USE_EXTERNAL = True
EXTERNAL_ROOT = None   # None = auto-detect the folder that has "comminuted" and "transverse" subfolders
EXTERNAL_MAP = [('comminut', 0), ('transverse', 1), ('oblique', 1), ('spiral', 1)]  # 0 comminuted, 1 simple
RUN_P2, RUN_P3 = True, True
WORKERS = 2            # DataLoader workers per run (4 CPUs shared by the two GPU jobs)
SEEDS = [42, 7, 2026]

MAIN = [('flexmatch', 'vit_b16'), ('flexmatch', 'effnetv2_s'), ('fixmatch', 'vit_b16'),
        ('fixmatch', 'effnetv2_s'), ('meanteacher', 'vit_b16'), ('meanteacher', 'effnetv2_s')]
FV = dict(method='flexmatch', backbone='vit_b16')
s0 = SEEDS[0]
# P1 (21 runs): Table III (3 frameworks x 2 backbones) + supervised baseline on the same 20 % labels, x 3 seeds.
#               Seed-major, so a finished seed always has every configuration (paired tests).
P1 = [r for s in SEEDS for r in [dict(method=m, backbone=b, seed=s) for m, b in MAIN] + [dict(FV, seed=s, mode='sup_only')]]
# P2 (7 runs): the ablations named in the paper: augmentation strength, freeze schedule, label ratio, all labels.
P2 = [dict(FV, seed=s0, mode='sup_strong'), dict(FV, seed=s0, freeze=0), dict(FV, seed=s0, mode='sup_only', label_ratio=1.0),
      dict(FV, seed=s0, label_ratio=0.1), dict(FV, seed=s0, mode='sup_only', label_ratio=0.1),
      dict(FV, seed=s0, label_ratio=0.5), dict(FV, seed=s0, mode='sup_only', label_ratio=0.5)]
# P3 (3 runs): more seeds for the augmentation ablation; supervised baseline for the CNN.
P3 = [dict(FV, seed=s, mode='sup_strong') for s in SEEDS[1:]] + [dict(method='flexmatch', backbone='effnetv2_s', seed=s0, mode='sup_only')]
RUNS = P1 + (P2 if RUN_P2 else []) + (P3 if RUN_P3 else [])
print(len(RUNS), 'runs configured')
''')

STEP1 = [md('## Step 1: duplicate audit and leakage-safe splits'), code('''
import glob, json, os, shutil, subprocess, sys
from IPython.display import Image as ShowImage, Markdown, display
import bf_common as bf, make_splits

DATA_ROOT = bf.find_data_root()
print('primary dataset:', DATA_ROOT)

def reuse(name, audit):
    """Copy `name` (and its sibling step-1/2 files) from an attached previous output, if any, but only if
    that output was made with the current HAMMING_T / MIN_INLIERS / TOPK (otherwise it is recomputed)."""
    hits = [h for h in glob.glob('/kaggle/input/**/' + name, recursive=True)]
    if not hits:
        return False
    src = os.path.dirname(hits[0])
    a = json.load(open(os.path.join(src, audit))) if os.path.exists(os.path.join(src, audit)) else {}
    old = (a.get('hamming_threshold'), a.get('min_inliers'), a.get('topk'))
    if old != (HAMMING_T, MIN_INLIERS, TOPK):
        print(f'NOT reusing {name} from {src}: made with (HAMMING_T, MIN_INLIERS, TOPK) = {old}, '
              f'now {(HAMMING_T, MIN_INLIERS, TOPK)}; recomputing')
        return False
    for f in os.listdir(src):
        if os.path.isfile(os.path.join(src, f)) and not os.path.exists(f):
            shutil.copy(os.path.join(src, f), f)
    print(f'reusing {name} from {src}')
    return True

import numpy as np
if not reuse('splits.csv', 'split_audit.json'):
    make_splits.main(DATA_ROOT, '.', SEEDS, HAMMING_T, MIN_INLIERS, TOPK)
if USE_EXTERNAL and (not os.path.exists('hashes_orig.npz') or 'E' not in np.load('hashes_orig.npz').files):
    make_splits.main(DATA_ROOT, 'step1_hashes', SEEDS, HAMMING_T, MIN_INLIERS, TOPK)  # only hashes/embeddings needed
    shutil.copy('step1_hashes/hashes_orig.npz', 'hashes_orig.npz')
SPLIT_CSV = os.path.abspath('splits.csv')
if os.path.exists('split_audit.json'):
    print(json.dumps(json.load(open('split_audit.json')), indent=2))
for png in ('dup_gallery.png', 'dup_gallery_verified.png'):
    if os.path.exists(png):
        display(ShowImage(png))
''')]

STEP2 = [md('''
## Step 2: external test set (C17)
Check the printed folder mapping and `external_overlap_gallery.png` (C17 image next to a shortlisted original,
by inlier band): C17 images with >= `MIN_INLIERS` verified matches or pHash d <= `HAMMING_T` are removed.
'''), code('''
EXTERNAL_CSV = None
if USE_EXTERNAL:
    import make_external, pandas as pd
    if not reuse('external.csv', 'external_audit.json'):
        root = EXTERNAL_ROOT or make_external.find_external_root(exclude=os.path.dirname(DATA_ROOT))
        make_external.main(root, 'hashes_orig.npz', DATA_ROOT, '.', HAMMING_T, EXTERNAL_MAP,
                           min_inliers=MIN_INLIERS, topk=TOPK)
    else:
        print(json.dumps(json.load(open('external_audit.json')), indent=2, default=str))
    ext = pd.read_csv('external.csv')
    missing = (~ext.image_path.map(os.path.exists)).sum()
    assert missing == 0, f'{missing} external images not found: attach the same C17 dataset as before'
    EXTERNAL_CSV = os.path.abspath('external.csv')
    print('external set:', ext.label.value_counts().to_dict())
    if os.path.exists('external_overlap_gallery.png'):
        display(ShowImage('external_overlap_gallery.png'))
''')]

STEP2B = [md('''
## Step 2b: weak-match audit (sensitivity check; runs once, about 10 minutes)
Finds pairs the grouping rule left apart that still share 8-19 ORB+RANSAC inliers: originals in different
groups, and C17 images vs any original. Nothing is retrained: step 4 re-scores the saved predictions without
the test (C17) images that have >= 10 inliers to a training image (to any original): the `*_strict` tables.
Check `near_copies_primary.png`, `external_near.png` and `mixed_label_links.png`.
'''), code('''
import near_copy_audit
if not os.path.exists('near_copy_audit.json'):
    near_copy_audit.main(SPLIT_CSV, 'hashes_orig.npz', DATA_ROOT, '.', EXTERNAL_CSV, MIN_INLIERS, TOPK)
else:
    print(json.dumps(json.load(open('near_copy_audit.json')), indent=2))
for png in ('near_copies_primary.png', 'external_near.png', 'mixed_label_links.png'):
    if os.path.exists(png):
        display(ShowImage(png))
''')]

STEP3 = [md('## Step 3: experiments (one run per GPU, priority order, time-budgeted)'), code('''
import numpy as np, torch, ssl_train

CACHE = '/tmp/bf_cache_224.npy'
OUT = 'results_smoke' if SMOKE_TEST else 'results'
os.makedirs(OUT, exist_ok=True); os.makedirs('logs', exist_ok=True)
ssl_train.build_cache(SPLIT_CSV, DATA_ROOT, CACHE)        # decode + resize the originals once
for b in sorted({r['backbone'] for r in RUNS}):           # download pretrained weights once
    ssl_train.Net(b)

copied = 0                                                 # resume: finished runs from a previous output
for f in glob.glob(f'/kaggle/input/**/{OUT}/*_metrics.json', recursive=True):
    for g in glob.glob(f[:-len('_metrics.json')] + '_*'):
        if not os.path.exists(os.path.join(OUT, os.path.basename(g))):
            shutil.copy(g, OUT); copied += 1
print(f'GPUs: {torch.cuda.device_count()} | copied {copied} files from previous outputs | '
      f'{(time.time() - T0) / 60:.0f} min used so far')
'''), code('''
queue = [dict(r, epochs=2, freeze=1, max_steps_per_epoch=5) for r in RUNS[:2]] if SMOKE_TEST else list(RUNS)
queue = [r for r in queue if not os.path.exists(f'{OUT}/{ssl_train.make_run_name(r)}_metrics.json')]
print(len(queue), 'runs to do')

DEFAULT_MIN = {('ssl', 'vit_b16'): 70, ('ssl', 'effnetv2_s'): 45}   # replaced by measured times once runs finish
def steps_factor(r):  # optimisation steps relative to a 20 %-label run
    q = r.get('label_ratio', 0.2)
    return max(q, 1 - q) / 0.8
def expected_min(r):
    mode = r.get('mode', 'ssl')
    seen = []
    for f in glob.glob(f'{OUT}/*_metrics.json'):
        d = json.load(open(f))
        if d['method'] == r['method'] and d['backbone'] == r['backbone'] and d['mode'] == mode and d.get('minutes'):
            seen.append(d['minutes'] / steps_factor(d))
    base = np.mean(seen) if seen else DEFAULT_MIN.get((mode, r['backbone']), 30)
    return base * steps_factor(r) * 1.1

def tail(path, n=1):
    try:
        return ''.join(open(path).readlines()[-n:]).rstrip()
    except OSError:
        return ''

slots = list(range(torch.cuda.device_count())) or [None]
running, failed, stopped, last_report = {}, [], [], 0
while queue or running:
    hours = (time.time() - T0) / 3600
    for g in slots:
        if g in running or not queue:
            continue
        fit = [r for r in queue if hours + expected_min(r) / 60 <= TIME_BUDGET_H]
        if not fit:
            continue
        r = fit[0]; queue.remove(r); name = ssl_train.make_run_name(r)
        env = dict(os.environ)
        if g is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(g)
        cmd = [sys.executable, 'ssl_train.py', '--run', json.dumps(r), '--split_csv', SPLIT_CSV, '--data_root', DATA_ROOT,
               '--cache', CACHE, '--out', OUT, '--workers', str(WORKERS)] + (['--external', EXTERNAL_CSV] if EXTERNAL_CSV else [])
        log = f'logs/{name}.log'
        running[g] = (subprocess.Popen(cmd, stdout=open(log, 'w'), stderr=subprocess.STDOUT, env=env), name, log, time.time())
        print(f'[{hours:4.1f} h] start {name} on GPU {g} (expected {expected_min(r):.0f} min)', flush=True)
    if not running:
        break                                              # nothing fits in the remaining time
    time.sleep(15)
    for g, (p, name, log, t0) in list(running.items()):
        if p.poll() is not None:
            ok = p.returncode == 0
            print(f'[{(time.time() - T0) / 3600:4.1f} h] {"done  " if ok else "FAILED"} {name} '
                  f'({(time.time() - t0) / 60:.0f} min)' + ('' if ok else '\\n' + tail(log, 25)), flush=True)
            if not ok:
                failed.append(name)
            del running[g]
    if (time.time() - T0) / 3600 > HARD_STOP_H:
        for g, (p, name, log, t0) in running.items():
            p.terminate(); stopped.append(name)
        running = {}
        break
    if time.time() - last_report > 900 and running:
        last_report = time.time()
        for g, (p, name, log, t0) in running.items():
            print(f'    GPU {g} {name}: {tail(log)[-150:]}', flush=True)

left = [ssl_train.make_run_name(r) for r in queue] + stopped
json.dump(left, open('remaining_runs.json', 'w'), indent=1)
print(f'session used {(time.time() - T0) / 3600:.1f} h | failed: {failed or "none"} | '
      f'left for next session: {len(left)}' + (' -> attach this output and run again' if left else ' -> all done'))
''')]

STEP4 = [md('## Step 4: summary (Table III with external columns, ablations, paired tests, figure)'), code('''
!python aggregate_results.py {OUT} --boot 5000
for f in ['summary.md', 'comparisons.md', 'comparisons_external.md',
          'summary_strict.md', 'comparisons_strict.md', 'comparisons_external_strict.md']:
    if os.path.exists(os.path.join(OUT, f)):
        display(Markdown(f'**{f}**\\n\\n' + open(os.path.join(OUT, f), encoding='utf-8').read()))
if os.path.exists(os.path.join(OUT, 'val_curves.png')):
    display(ShowImage(os.path.join(OUT, 'val_curves.png')))
'''), md('''
**Download for the paper and the letter:** `split_audit.json`, `external_audit.json`, `near_copy_audit.json`,
the `*.png` galleries, and from `results/`: `summary*.md`, `comparisons*.md`, `val_curves.pdf`.
''')]


def build():
    writes = [code(f'%%writefile {name}\n' + path.read_text(encoding='utf-8')) for name, path in EMBED.items()]
    cells = [INTRO, *writes, CONFIG, *STEP1, *STEP2, *STEP2B, *STEP3, *STEP4]
    nb = {'cells': cells,
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 5}
    OUT_NB.mkdir(parents=True, exist_ok=True)
    out = OUT_NB / 'BF_REVISION_ALL.ipynb'
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
    print('wrote', out)


if __name__ == '__main__':
    build()
