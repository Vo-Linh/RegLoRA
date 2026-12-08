"""Seen / unseen-city comparison of runs with a paired city bootstrap (95% CI).

    python tools/compare_runs.py --split 1_8 REF=work_dirs/a/pred_last.npz B=work_dirs/b/pred_last.npz [...]

The first run is the reference; every other run is reported as (run - reference).
A city is 'seen' if at least one of its tiles is in the labeled list of the split."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from reglora.data import CLASSES, city, read_list, split_files  # noqa: E402
from reglora.evaluation import paired_city_bootstrap, seen_unseen  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True)
    ap.add_argument('--split-dir', default='data/splits/oem_city_biased')
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('runs', nargs='+', help='NAME=path/to/pred.npz')
    a = ap.parse_args()
    seen = set(map(city, read_list(split_files(a.split_dir, a.split)[0])))
    R = []
    for r in a.runs:
        name, path = r.rsplit('=', 1)
        d = np.load(path)
        R.append((name, d['cm'], d['city']))
    cities = sorted(set(R[0][2]))
    print('split %s: %d seen / %d unseen cities' % (a.split, sum(c in seen for c in cities), sum(c not in seen for c in cities)))
    print('%-28s %7s %7s %7s %7s   unseen per-class IoU (%s)' % ('', 'all', 'seen', 'unseen', 'gap', ' '.join(c[:5] for c in CLASSES)))
    for name, cm, c in R:
        s = seen_unseen(cm, c, seen)
        print('%-28s %7.2f %7.2f %7.2f %+7.2f   %s' % (name, s['all'], s['seen'], s['unseen'], s['gap'],
                                                     ' '.join('%5.1f' % v for v in s['unseen_per_class'])))
    if len(R) > 1:
        print('\n(run - %s), 95%% CI from %d paired city-bootstrap draws (seen and unseen cities resampled separately)' % (R[0][0], a.n_boot))
        for name, cm, c in R[1:]:
            b = paired_city_bootstrap(cm, c, R[0][1], R[0][2], seen, a.n_boot)
            print('%-28s ' % name + '  '.join('%s %+.2f [%+.2f, %+.2f]' % ((k,) + b[k]) for k in ('all', 'seen', 'unseen', 'gap_closure')))


if __name__ == '__main__':
    main()
