"""Evaluate a checkpoint on the OEM val set (whole image at 1024 px) and save per-image confusion matrices.

    python tools/test.py configs/oem_1_8/reglora.yaml work_dirs/oem_1_8_reglora/last.pth [--teacher] [--out pred.npz]

Prints mIoU / per-class IoU and, with --split-analysis, mIoU on seen / unseen cities of the config's split."""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from reglora.config import load_config  # noqa: E402
from reglora.data import OEM, city, read_list, split_files  # noqa: E402
from reglora.evaluation import format_iou, iou, predict_confusions, seen_unseen  # noqa: E402
from reglora.model import setup_precision  # noqa: E402
from reglora.trainer import build_model  # noqa: E402


def load_weights(model, path, teacher=False):
    c = torch.load(path, map_location='cpu')
    if isinstance(c, dict) and ('model' in c or 'net' in c):   # 'net' / 'tea': checkpoints of the original research code
        c = c['teacher' if 'teacher' in c else 'tea'] if teacher else c.get('model', c.get('net'))
    r = model.load_state_dict(c, strict=False)
    assert not r.unexpected_keys, r.unexpected_keys
    missing = [k for k in r.missing_keys if not (k.startswith('bb.') and '.A' not in k and '.B' not in k)]
    assert not missing, missing   # only the frozen DINOv3 weights may come from the pretrained file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('checkpoint')
    ap.add_argument('--teacher', action='store_true', help='evaluate the EMA teacher instead of the student')
    ap.add_argument('--out', default=None, help='per-image confusion matrices (.npz)')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--split-analysis', action='store_true')
    ap.add_argument('opts', nargs='*')
    a = ap.parse_intermixed_args()
    cfg = load_config(a.config, a.opts)
    dev = 'cuda:%d' % a.gpu
    setup_precision(cfg['precision'])
    model = build_model(cfg, dev)
    load_weights(model, a.checkpoint, a.teacher)
    f_lab, _, f_val = split_files(cfg['data']['split_dir'], cfg['data']['split'])
    cm, cities = predict_confusions(model, OEM(cfg['data']['root']), read_list(f_val), 'val', cfg['data']['test_size'], dev)
    if a.out:
        np.savez(a.out, cm=cm, city=cities)
    per_class = iou(cm.sum(0))
    print('mIoU %.2f | %s' % (100 * per_class.mean(), format_iou(per_class)))
    if a.split_analysis:
        r = seen_unseen(cm, cities, set(map(city, read_list(f_lab))))
        print('seen %.2f | unseen %.2f | gap (unseen - seen) %+.2f' % (r['seen'], r['unseen'], r['gap']))


if __name__ == '__main__':
    main()
