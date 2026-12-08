"""Train RegLoRA (or one of its ablations).

    python tools/train.py configs/oem_1_8/reglora.yaml [--work-dir work_dirs/x] [--gpu 0] [key=value ...]

Overrides use dotted keys, e.g.  data.root=/path/to/OEM  optim.iters=100  anchor_loss.weight=0.1
The run is resumable: re-running the same command continues from <work-dir>/resume.pth."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from reglora.config import load_config  # noqa: E402
from reglora.trainer import Trainer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--work-dir', default=None)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('opts', nargs='*', help='config overrides key=value')
    a = ap.parse_intermixed_args()
    cfg = load_config(a.config, a.opts)
    wd = a.work_dir or os.path.join('work_dirs', os.path.splitext(os.path.relpath(a.config, 'configs'))[0].replace(os.sep, '_'))
    Trainer(cfg, wd, 'cuda:%d' % a.gpu).fit()


if __name__ == '__main__':
    main()
