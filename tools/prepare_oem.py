"""Arrange the official OpenEarthMap release into the layout used here.

    python tools/prepare_oem.py --oem /path/to/OpenEarthMap --out data/OpenEarthMap [--link]

The official release stores tiles as <city>/images/<name>.tif and <city>/labels/<name>.tif. This script finds every
tile listed in data/splits/oem_city_biased/{train_all,val}.txt and places it at
    <out>/images/{train,val}/<name>.tif   and   <out>/annotations/{train,val}/<name>.tif
(copy by default, symlink with --link)."""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from reglora.data import read_list  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oem', required=True)
    ap.add_argument('--out', default='data/OpenEarthMap')
    ap.add_argument('--split-dir', default='data/splits/oem_city_biased')
    ap.add_argument('--link', action='store_true')
    a = ap.parse_args()
    idx = {}
    for dp, _, fs in os.walk(a.oem):
        kind = os.path.basename(dp)
        if kind in ('images', 'labels'):
            for f in fs:
                if f.endswith('.tif'):
                    idx[(kind, f[:-4])] = os.path.join(dp, f)
    missing = 0
    for sub, lst in (('train', 'train_all.txt'), ('val', 'val.txt')):
        for n in read_list(os.path.join(a.split_dir, lst)):
            for kind, dst in (('images', 'images'), ('labels', 'annotations')):
                src = idx.get((kind, n))
                if src is None:
                    missing += 1
                    print('missing', kind, n)
                    continue
                d = os.path.join(a.out, dst, sub, n + '.tif')
                os.makedirs(os.path.dirname(d), exist_ok=True)
                if not os.path.exists(d):
                    os.symlink(os.path.abspath(src), d) if a.link else shutil.copy2(src, d)
    print('done, %d missing files' % missing)


if __name__ == '__main__':
    main()
