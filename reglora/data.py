"""OpenEarthMap (8 classes) I/O, city-biased splits and the random-crop sampler used for training."""
import os
import re

import cv2
import numpy as np
import torch

CLASSES = ('bareland', 'rangeland', 'developed', 'road', 'tree', 'water', 'agriculture', 'building')
NUM_CLASSES = len(CLASSES)
IGNORE = 255


def read_list(path):
    """One image name per line ('.tif' suffix optional)."""
    with open(path) as f:
        return [re.sub(r'\.tif$', '', l.strip()) for l in f if l.strip()]


def city(name):
    """OEM tiles are named <city>_<index>."""
    return re.sub(r'_\d+$', '', name)


class OEM:
    """<root>/images/{train,val}/<name>.tif and <root>/annotations/{train,val}/<name>.tif (labels 1..8, 0 = unknown)."""

    def __init__(self, root):
        self.root = root

    def image(self, sub, name):  # RGB uint8 (H, W, 3)
        im = cv2.imread(os.path.join(self.root, 'images', sub, name + '.tif'), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(os.path.join(self.root, 'images', sub, name + '.tif'))
        return im[:, :, ::-1].copy()

    def label(self, sub, name):  # int64 (H, W), classes 0..7, 255 = unknown
        g = cv2.imread(os.path.join(self.root, 'annotations', sub, name + '.tif'), cv2.IMREAD_UNCHANGED).astype(np.int64) - 1
        g[g < 0] = IGNORE
        return g


def split_files(split_dir, split):
    return (os.path.join(split_dir, 'train_labeled_%s.txt' % split),
            os.path.join(split_dir, 'train_unlabeled_%s.txt' % split),
            os.path.join(split_dir, 'val.txt'))


class CropSampler:
    """Random CROP x CROP crops at native resolution (small tiles zero-padded, label ignore) + random h / v flips.

    Holds the whole pool in memory; every draw comes from its own numpy Generator so that the labeled and the
    unlabeled streams are reproducible independently of each other."""

    def __init__(self, pool, rng, crop=512, device='cuda'):
        self.pool, self.rng, self.crop, self.device = pool, rng, crop, device

    def __call__(self, bs):
        X, Y, C = [], [], self.crop
        for j in self.rng.integers(0, len(self.pool), bs):
            im, g = self.pool[j]
            H, W = g.shape
            if H < C or W < C:
                im = np.pad(im, ((0, max(C - H, 0)), (0, max(C - W, 0)), (0, 0)))
                g = np.pad(g, ((0, max(C - H, 0)), (0, max(C - W, 0))), constant_values=IGNORE)
                H, W = g.shape
            y0, x0 = self.rng.integers(0, H - C + 1), self.rng.integers(0, W - C + 1)
            im, g = im[y0:y0 + C, x0:x0 + C], g[y0:y0 + C, x0:x0 + C]
            if self.rng.random() < 0.5:
                im, g = im[:, ::-1], g[:, ::-1]
            if self.rng.random() < 0.5:
                im, g = im[::-1], g[::-1]
            X.append(np.ascontiguousarray(im))
            Y.append(np.ascontiguousarray(g))
        x = torch.from_numpy(np.stack(X)).to(self.device).permute(0, 3, 1, 2).float() / 255.
        return x, torch.from_numpy(np.stack(Y)).to(self.device).long()


def load_pool(oem, names, sub='train'):
    """[(image uint8, label uint8)] -- labels of the unlabeled pool are kept only for logging pseudo-label accuracy."""
    return [(oem.image(sub, n), oem.label(sub, n).astype(np.uint8)) for n in names]
