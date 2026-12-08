# Data

## OpenEarthMap

Download [OpenEarthMap](https://open-earth-map.org/). This project uses 3,500 of its tiles:

- 1,500 tiles for training, listed in `data/splits/oem_city_biased/train_all.txt`;
- 2,000 tiles for evaluation, listed in `data/splits/oem_city_biased/val.txt`.

Together they cover 97 cities, and the validation tiles include all 97.

`tools/prepare_oem.py` searches the downloaded release for every listed tile. It expects each tile under a directory
named `images/` and its label under a directory named `labels/`, as in the per-city folders of the official release
(`<city>/images/*.tif`, `<city>/labels/*.tif`), and it reports any tile it cannot find. It then creates the layout
below:

```
data/OpenEarthMap/
├── images/
│   ├── train/<city>_<id>.tif        # RGB
│   └── val/<city>_<id>.tif
└── annotations/
    ├── train/<city>_<id>.tif        # 0 = unknown (ignored), 1..8 = classes below
    └── val/<city>_<id>.tif
```

| Label | Class |
|---|---|
| 1 | Bareland |
| 2 | Rangeland |
| 3 | Developed space |
| 4 | Road |
| 5 | Tree |
| 6 | Water |
| 7 | Agriculture land |
| 8 | Building |

The code shifts these to 0..7 and maps unknown to 255 (ignored).

## City-biased semi-supervised splits

`data/splits/oem_city_biased/` holds `train_labeled_<r>.txt` and `train_unlabeled_<r>.txt` for r ∈ {1/16, 1/8, 1/4}.
For each ratio, the two files partition `train_all.txt`.

The labeled images come from only some of the cities. A validation city is **seen** if at least one of its tiles is
labeled, and **unseen** otherwise:

| Split | Labeled | Unlabeled | Cities with labels | Seen val cities | Unseen val cities |
|---|---:|---:|---:|---:|---:|
| 1/16 | 93 | 1407 | 40 | 40 | 57 |
| 1/8 | 187 | 1313 | 58 | 58 | 39 |
| 1/4 | 375 | 1125 | 82 | 82 | 15 |

## Seen / unseen evaluation

`tools/test.py --split-analysis` and `tools/compare_runs.py` report mIoU on all, seen and unseen validation cities, and
the gap G = mIoU(unseen) − mIoU(seen).

`compare_runs.py` also computes a 95% confidence interval for the difference between two runs on the same images, with
a paired bootstrap over cities. Seen and unseen cities are resampled separately, and the confusion matrices are summed
per city before resampling, so the result does not depend on image order. This interval covers the choice of test
cities, not training randomness; run several seeds (`seed=<k>`) to measure the latter.
