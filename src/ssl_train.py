"""One training run (FixMatch / FlexMatch / Mean Teacher, or a supervised ablation).

Used by the three framework notebooks; each run is launched as
    python ssl_train.py --run '{"method": "flexmatch", "backbone": "vit_b16", "seed": 42}'

Recipes follow the submitted ViT-B/16 notebooks of each framework, with the bugs fixed.
Both backbones share one recipe per framework; only the backbone learning rate differs
(EfficientNetV2-S: 1e-4 in every framework). Speed-ups that do not change the method:
mixed precision (fp16 autocast), images decoded and resized to 224x224 once (cache),
and the notebook runs one job per GPU.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import bf_common as bf

IMNET = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
SIZE = 224

# ------------------------------------------------------------------ recipes (Table I)
RECIPES = {
    # single AdamW over the whole network, cosine per epoch
    'fixmatch': dict(epochs=50, batch=16, freeze=5, tau=0.95, lambda_u=1.0, wd=0.01,
                     lr={'vit_b16': 3e-5, 'effnetv2_s': 1e-4}),
    # head-only AdamW while frozen; afterwards backbone `lr` / head `head_lr`, cosine per epoch
    'flexmatch': dict(epochs=50, batch=16, freeze=5, tau=0.95, lambda_u=1.0, wd=1e-4, head_lr=1e-4,
                      lr={'vit_b16': 1e-5, 'effnetv2_s': 1e-4}),
    # AdamW backbone `lr`, head 10x, cosine per step (eta_min 1e-6), grad clip 1.0, EMA teacher
    'meanteacher': dict(epochs=50, batch=16, freeze=5, ema=0.999, cons_w=1.0, wd=1e-4, head_mult=10,
                        clip=1.0, lr={'vit_b16': 2e-5, 'effnetv2_s': 1e-4}),
}


class GaussianNoise:
    def __init__(self, std=0.05):
        self.std = std

    def __call__(self, t):
        return t + torch.randn_like(t) * self.std


def _T(*ops, post=()):
    return transforms.Compose([transforms.Resize((SIZE, SIZE)), *ops, transforms.ToTensor(), *post,
                               transforms.Normalize(**IMNET)])


def make_transforms(method):
    """Weak / strong views exactly as in each framework's submitted ViT notebook."""
    if method == 'fixmatch':
        weak = _T(transforms.RandomHorizontalFlip(0.5))
        strong = _T(transforms.RandomHorizontalFlip(0.5), transforms.RandomRotation(15),
                    transforms.ColorJitter(0.2, 0.2, 0.2, 0.1), transforms.RandomAffine(0, translate=(0.1, 0.1)))
    elif method == 'flexmatch':
        weak = _T(transforms.RandomHorizontalFlip(0.3))
        strong = _T(transforms.RandomHorizontalFlip(0.5), transforms.RandomRotation(15),
                    transforms.ColorJitter(0.2, 0.2, 0.2, 0.1), transforms.RandomAffine(0, translate=(0.1, 0.1)),
                    transforms.RandomPerspective(distortion_scale=0.2, p=0.5))
    else:  # meanteacher
        weak = _T(transforms.RandomHorizontalFlip(0.5), transforms.RandomRotation(5))
        strong = _T(transforms.RandomHorizontalFlip(0.5), transforms.RandomVerticalFlip(0.3),
                    transforms.RandomRotation(15), transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
                    transforms.RandomAffine(0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                    post=(GaussianNoise(0.05),))
    return weak, strong, _T()


# ------------------------------------------------------------------ image cache
def build_cache(split_csv, data_root, cache_path):
    """Decode + resize every original once (identical to transforms.Resize((224,224)) on PIL)."""
    import pandas as pd
    if os.path.exists(cache_path) and os.path.exists(cache_path + '.json'):
        return
    rels = sorted(pd.read_csv(split_csv)['rel_path'].unique())
    arr = np.lib.format.open_memmap(cache_path + '.tmp.npy', mode='w+', dtype=np.uint8, shape=(len(rels), SIZE, SIZE, 3))
    for i, r in enumerate(rels):
        img = Image.open(os.path.join(data_root, r)).convert('RGB')
        arr[i] = np.asarray(img.resize((SIZE, SIZE), Image.BILINEAR))
    arr.flush(); del arr
    os.replace(cache_path + '.tmp.npy', cache_path)
    json.dump(rels, open(cache_path + '.json', 'w'))


class CachedImages(Dataset):
    def __init__(self, df, cache_path, transform=None, transform2=None, return_index=False):
        rels = json.load(open(cache_path + '.json'))
        pos = {r: i for i, r in enumerate(rels)}
        self.rows = [pos[r] for r in df['rel_path']]
        self.labels = df['label_idx'].tolist()
        self.cache_path, self.arr = cache_path, None
        self.transform, self.transform2, self.return_index = transform, transform2, return_index

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.arr is None:  # opened lazily inside each worker
            self.arr = np.load(self.cache_path, mmap_mode='r')
        img = Image.fromarray(np.array(self.arr[self.rows[i]]))
        if self.transform2 is not None:  # unlabeled: weak view, strong view, position
            return self.transform(img), self.transform2(img), i
        return self.transform(img), self.labels[i]


# ------------------------------------------------------------------ model
class Net(nn.Module):
    """Pretrained backbone + two-node linear head (as described in the paper, Sec. IV-D)."""

    def __init__(self, backbone, pretrained=True):
        super().__init__()
        self.weights = None
        if backbone == 'vit_b16':
            import timm
            err = None
            # orig_in21k_ft_in1k = the google/vit-base-patch16-224 weights used by the FixMatch/MT notebooks
            for name in ('vit_base_patch16_224.orig_in21k_ft_in1k', 'vit_base_patch16_224'):
                try:
                    self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0)
                    self.weights = name
                    break
                except Exception as e:  # tag missing in an old timm
                    err = e
            else:
                raise err
            dim = self.backbone.num_features
        elif backbone == 'effnetv2_s':
            from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
            self.backbone = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None)
            self.backbone.classifier = nn.Identity()
            self.weights, dim = 'torchvision IMAGENET1K_V1', 1280
        elif backbone == 'debug_tiny':  # local tests only
            self.backbone = nn.Sequential(nn.Conv2d(3, 8, 7, 4), nn.BatchNorm2d(8), nn.ReLU(),
                                          nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.weights, dim = 'random', 8
        else:
            raise ValueError(backbone)
        self.classifier = nn.Linear(dim, 2)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def set_backbone_trainable(self, flag):
        for p in self.backbone.parameters():
            p.requires_grad = flag

    def forward(self, x):
        return self.classifier(self.backbone(x))


def make_optimizer(method, model, R, backbone, phase, epochs_left, steps_per_epoch):
    """phase: 'frozen' (head only) or 'full'. Returns (optimizer, scheduler, step_every)."""
    head = list(model.classifier.parameters())
    body = list(model.backbone.parameters())
    lr = R['lr'].get(backbone, R['lr']['effnetv2_s'])  # debug_tiny (tests) uses the CNN rate
    if method == 'fixmatch':
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=R['wd'])
        return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=R['epochs']), 'epoch'
    if method == 'flexmatch':
        if phase == 'frozen':
            opt = torch.optim.AdamW(head, lr=R['head_lr'], weight_decay=R['wd'])
            return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=R['epochs']), 'none'
        opt = torch.optim.AdamW([{'params': body, 'lr': lr}, {'params': head, 'lr': R['head_lr']}], weight_decay=R['wd'])
        return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs_left)), 'epoch'
    groups = [{'params': head, 'lr': lr * R['head_mult']}]
    if phase == 'full':
        groups.insert(0, {'params': body, 'lr': lr})
    opt = torch.optim.AdamW(groups, weight_decay=R['wd'])
    T = max(1, epochs_left * steps_per_epoch)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T, eta_min=1e-6), 'step'


def _next(it, loader):
    try:
        return next(it), it
    except StopIteration:
        it = iter(loader)
        return next(it), it


# ------------------------------------------------------------------ one run
def make_run_name(cfg):
    freeze = cfg.get('freeze', RECIPES[cfg['method']]['freeze'])
    ratio = cfg.get('label_ratio', 0.2)
    name = f"{cfg['method']}_{cfg['backbone']}_{cfg.get('mode', 'ssl')}_r{int(round(ratio * 100))}_s{cfg['seed']}"
    return name + ('' if freeze == 5 else f'_f{freeze}') + ('_smoke' if cfg.get('max_steps_per_epoch') else '')


def run(cfg, split_csv, data_root, cache_path, out_dir, num_workers=2, external_csv=None):
    method, backbone = cfg['method'], cfg['backbone']
    mode, seed, ratio = cfg.get('mode', 'ssl'), cfg['seed'], cfg.get('label_ratio', 0.2)
    R = copy.deepcopy(RECIPES[method])
    for k in ('epochs', 'freeze', 'batch'):
        if k in cfg:
            R[k] = cfg[k]
    max_steps = cfg.get('max_steps_per_epoch')  # smoke tests only
    freeze, epochs = R['freeze'], R['epochs']
    run_name = make_run_name(cfg)
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, f'{run_name}_metrics.json')):
        print('already done:', run_name); return

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = dev == 'cuda'
    torch.backends.cudnn.benchmark = True
    bf.set_seed(seed)
    parts = bf.load_split(split_csv, data_root, seed, ratio)
    weak, strong, eval_t = make_transforms(method)
    lab_t = strong if mode == 'sup_strong' else weak
    use_unl = mode == 'ssl'
    bf.audit_transforms(train={'labeled': lab_t, 'unlabeled weak': weak, 'unlabeled strong': strong},
                        eval={'val/test': eval_t})

    kw = dict(num_workers=num_workers, persistent_workers=num_workers > 0, pin_memory=amp)
    lab_loader = DataLoader(CachedImages(parts['labeled'], cache_path, lab_t), R['batch'], shuffle=True, drop_last=True, **kw)
    unl_loader = None
    if len(parts['unlabeled']):
        unl_loader = DataLoader(CachedImages(parts['unlabeled'], cache_path, weak, strong), R['batch'],
                                shuffle=True, drop_last=True, **kw)
    if use_unl:
        assert unl_loader is not None, 'SSL needs LABEL_RATIO < 1'
    val_loader = DataLoader(CachedImages(parts['val'], cache_path, eval_t), 64, shuffle=False, **kw)
    # same number of optimisation steps in every mode (the supervised ablations cycle the labeled set)
    steps = max(len(lab_loader), len(unl_loader) if unl_loader else 0)
    if max_steps:
        steps = min(steps, max_steps)

    model = Net(backbone, cfg.get('pretrained', True)).to(dev)
    teacher = None
    if method == 'meanteacher' and use_unl:
        teacher = copy.deepcopy(model).to(dev).eval()  # teacher always in eval mode (as submitted)
        for p in teacher.parameters():
            p.requires_grad = False
    flex = bf.FlexMatchThreshold(len(parts['unlabeled']), 2, tau=R['tau'], device=dev) \
        if method == 'flexmatch' and use_unl else None
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=amp)
    except (AttributeError, TypeError):  # older torch
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    ce = nn.CrossEntropyLoss()

    model.set_backbone_trainable(freeze == 0)
    opt, sched, step_every = make_optimizer(method, model, R, backbone, 'full' if freeze == 0 else 'frozen',
                                            epochs, steps)
    history, best_acc, best_state, t0 = [], -1.0, None, time.time()
    lab_it = iter(lab_loader)
    unl_it = iter(unl_loader) if unl_loader is not None and use_unl else None

    for epoch in range(epochs):
        if freeze and epoch == freeze:
            model.set_backbone_trainable(True)
            if method != 'fixmatch':  # submitted FixMatch kept one optimizer/schedule for the whole run
                opt, sched, step_every = make_optimizer(method, model, R, backbone, 'full', epochs - freeze, steps)
        unl_on = use_unl and epoch >= freeze
        model.train()
        tot = sup_t = uns_t = mask_t = 0.0
        te = time.time()
        for _ in range(steps):
            (xl, yl), lab_it = _next(lab_it, lab_loader)
            xl, yl = xl.to(dev, non_blocking=True), yl.to(dev, non_blocking=True)
            with torch.autocast(dev, dtype=torch.float16, enabled=amp):
                loss_sup = ce(model(xl).float(), yl)
                loss_uns = torch.zeros((), device=dev)
                mask_rate = 0.0
                if unl_on:
                    (xw, xs, idx), unl_it = _next(unl_it, unl_loader)
                    xw, xs = xw.to(dev, non_blocking=True), xs.to(dev, non_blocking=True)
                    if method == 'meanteacher':
                        with torch.no_grad():
                            p_t = F.softmax(teacher(xw).float(), dim=1)
                        p_s = F.softmax(model(xs).float(), dim=1)
                        loss_uns = R['cons_w'] * F.mse_loss(p_s, p_t)
                        mask_rate = 1.0
                    else:
                        with torch.no_grad():
                            probs = F.softmax(model(xw).float(), dim=1)
                        if flex is not None:
                            mask, pseudo = flex.mask(probs, idx)
                        else:
                            maxp, pseudo = probs.max(1)
                            mask = (maxp >= R['tau']).float()
                        loss_uns = R['lambda_u'] * (F.cross_entropy(model(xs).float(), pseudo, reduction='none') * mask).mean()
                        mask_rate = mask.mean().item()
                loss = loss_sup + loss_uns
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if R.get('clip'):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), R['clip'])
            scaler.step(opt)
            scaler.update()
            if step_every == 'step':
                sched.step()
            if teacher is not None:
                bf.ema_update(teacher, model, R['ema'] if unl_on else 0.0)
            tot += loss.item(); sup_t += loss_sup.item(); uns_t += loss_uns.item(); mask_t += mask_rate
        if step_every == 'epoch':
            sched.step()

        model.eval()
        correct = n = 0; vloss = 0.0
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=amp):
            for x, y in val_loader:
                x, y = x.to(dev), y.to(dev)
                out = model(x).float()
                vloss += F.cross_entropy(out, y, reduction='sum').item()
                correct += (out.argmax(1) == y).sum().item(); n += len(y)
        val_acc, val_loss = correct / n, vloss / n
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().to('cpu', copy=True) for k, v in model.state_dict().items()}
        history.append(dict(epoch=epoch + 1, train_loss=tot / steps, sup_loss=sup_t / steps, unsup_loss=uns_t / steps,
                            mask_rate=mask_t / steps, val_loss=val_loss, val_acc=val_acc,
                            thresholds=flex.thresholds() if flex is not None else None,
                            lr=opt.param_groups[0]['lr'], sec=round(time.time() - te, 1)))
        print(f"[{run_name}] ep {epoch + 1}/{epochs} loss {tot / steps:.4f} (sup {sup_t / steps:.4f}, "
              f"unsup {uns_t / steps:.4f}, mask {mask_t / steps:.2f}) val_acc {val_acc:.4f} best {best_acc:.4f} "
              f"[{time.time() - te:.0f}s]", flush=True)

    model.load_state_dict(best_state)
    if external_csv:  # second dataset: same model, no training or tuning on it
        import pandas as pd
        parts['external'] = pd.read_csv(external_csv)
    json.dump(history, open(os.path.join(out_dir, f'{run_name}_history.json'), 'w'))
    meta = dict(method=method, backbone=backbone, mode=mode, seed=seed, label_ratio=ratio, freeze=freeze,
                epochs=epochs, batch=R['batch'], steps_per_epoch=steps, weights=model.weights, amp=amp,
                n_labeled=len(parts['labeled']), n_unlabeled=len(parts['unlabeled']),
                n_external=len(parts['external']) if 'external' in parts else 0, best_val_acc=best_acc, minutes=round((time.time() - t0) / 60, 1),
                gpu=torch.cuda.get_device_name(0) if amp else 'cpu')
    bf.final_eval(model, parts, dev, run_name, meta, out_dir, num_workers=num_workers)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='JSON dict: method, backbone, seed, [mode, label_ratio, freeze, ...]')
    ap.add_argument('--split_csv', default=None)
    ap.add_argument('--data_root', default=None)
    ap.add_argument('--cache', default='/tmp/bf_cache_224.npy')
    ap.add_argument('--out', default='results')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--external', default=None, help='external.csv from make_external.py (optional)')
    a = ap.parse_args()
    split_csv, data_root = bf.find_split_csv(a.split_csv), bf.find_data_root(a.data_root)
    build_cache(split_csv, data_root, a.cache)
    run(json.loads(a.run), split_csv, data_root, a.cache, a.out, a.workers, a.external)
