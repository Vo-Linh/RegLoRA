"""Whole-image evaluation, per-image confusion matrices, mIoU and seen / unseen-city analysis with a paired city bootstrap."""
import numpy as np
import torch
import torch.nn.functional as F

from .data import CLASSES, NUM_CLASSES, city

K = NUM_CLASSES


@torch.no_grad()
def predict_confusions(model, oem, names, sub='val', test_size=1024, device='cuda'):
    """Each image is resized to test_size x test_size, the logits are resized back to the label size.
    Returns per-image confusion matrices (N, K*K) [row = GT, col = prediction] and the city of every image."""
    was_training = model.training
    model.eval()
    CM, CITY = [], []
    for n in names:
        g = torch.from_numpy(oem.label(sub, n)).to(device)
        x = torch.from_numpy(oem.image(sub, n)).to(device).permute(2, 0, 1)[None].float() / 255.
        x = F.interpolate(x, size=(test_size, test_size), mode='bilinear', align_corners=False)
        z = F.interpolate(model(x), size=g.shape, mode='bilinear', align_corners=False)[0]
        p = z.argmax(0)
        v = g < K
        CM.append(torch.bincount(g[v] * K + p[v], minlength=K * K).cpu().numpy())
        CITY.append(city(n))
    model.train(was_training)
    return np.stack(CM), np.array(CITY)


def iou(cm):
    cm = np.asarray(cm, dtype=float).reshape(K, K)
    d = np.diag(cm)
    return d / np.maximum(cm.sum(0) + cm.sum(1) - d, 1)


def format_iou(per_class):
    return ' '.join('%s %.2f' % (c, 100 * v) for c, v in zip(CLASSES, per_class))


def seen_unseen(cm, cities, seen_cities):
    """mIoU over all / seen / unseen-city images and the gap G = unseen - seen (all in %)."""
    cm = cm.reshape(-1, K, K).astype(float)
    s = np.array([c in seen_cities for c in cities])
    out = {}
    for k, m in (('all', np.ones_like(s)), ('seen', s), ('unseen', ~s)):
        out[k] = 100 * iou(cm[m].sum(0)).mean()
        out[k + '_per_class'] = 100 * iou(cm[m].sum(0))
    out['gap'] = out['unseen'] - out['seen']
    return out


def paired_city_bootstrap(cm_a, city_a, cm_b, city_b, seen_cities, n_boot=2000, seed=0):
    """95% CI of (A - B) for mIoU on all / seen / unseen cities and for the gap closure (G_A - G_B).
    Seen and unseen cities are resampled separately; both runs are aggregated per city first, so the result does not
    depend on the image order of the two prediction files."""
    U = sorted(set(city_a))
    assert U == sorted(set(city_b)), 'the two runs were evaluated on different images'
    ca = np.stack([cm_a.reshape(-1, K, K)[city_a == u].sum(0) for u in U]).astype(float)
    cb = np.stack([cm_b.reshape(-1, K, K)[city_b == u].sum(0) for u in U]).astype(float)
    su = [i for i, u in enumerate(U) if u in seen_cities]
    uu = [i for i, u in enumerate(U) if u not in seen_cities]
    rng = np.random.default_rng(seed)

    def stats(c, si, ui):
        S, Un = iou(c[si].sum(0)).mean(), iou(c[ui].sum(0)).mean()
        return np.array([iou(c[np.concatenate([si, ui])].sum(0)).mean(), S, Un, Un - S])

    point = 100 * (stats(ca, su, uu) - stats(cb, su, uu))
    draws = []
    for _ in range(n_boot):
        si = rng.choice(su, len(su))
        ui = rng.choice(uu, len(uu))
        draws.append(stats(ca, si, ui) - stats(cb, si, ui))
    lo, hi = 100 * np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    return {k: (point[i], lo[i], hi[i]) for i, k in enumerate(('all', 'seen', 'unseen', 'gap_closure'))}
