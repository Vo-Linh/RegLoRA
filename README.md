<div align="center">

# RegLoRA

<!-- TODO: paper title -->
**TODO: paper title**

**TODO: authors**

**TODO: venue**

[![Paper](https://img.shields.io/badge/Paper-TODO-b31b1b.svg)](#)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-EE4C2C.svg)](https://pytorch.org/)

</div>

> **TL;DR.** In semi-supervised land-cover segmentation the labeled images often come from only some of the cities, so
> the model must also work on cities it never saw labels for. RegLoRA adapts a frozen DINOv3 satellite foundation
> model with LoRA (3.2M trainable encoder parameters), trains it by mean-teacher self-training, and adds a label-free
> anchor regulariser on the unlabeled pixels. On city-biased OpenEarthMap splits it beats recent semi-supervised methods
> by 3.4–11.1 mIoU at every label ratio.

<!-- TODO: teaser figure, e.g. <p align="center"><img src="assets/teaser.png" width="90%"></p> -->

## Highlights

- **City-biased semi-supervised benchmark.** OpenEarthMap splits where the labeled images (1/16, 1/8, 1/4 of the train
  set) come from a subset of the cities. Every result is also reported separately on *seen* and *unseen* cities, with a
  paired city-bootstrap confidence interval.
- **Parameter-efficient adaptation.** DINOv3 ViT-L/16 (SAT-493M) stays frozen. LoRA (rank 8) on all 24 blocks plus a
  UPerNet decoder are the only trained weights.
- **Simple training recipe.** EMA teacher, confidence-thresholded pseudo-labels, ClassMix, and an optional label-free
  anchor loss L<sub>U</sub>. Training takes 2,500 iterations on a single 24 GB GPU (NVIDIA L4).

## Method

<!-- TODO: method figure, e.g. <p align="center"><img src="assets/method.png" width="95%"></p> -->

| Component | Details |
|---|---|
| Encoder | DINOv3 ViT-L/16 pretrained on SAT-493M, frozen. Features are taken from blocks 5 / 11 / 17 / 23. |
| Adaptation | LoRA, rank 8, α = 16, on `attn.qkv`, `attn.proj`, `mlp.fc1` and `mlp.fc2` of every block (3.15M parameters). |
| Decoder | Feature2Pyramid neck (×4, ×2, ×1, ×0.5) and a UPerNet head with 256 channels (23.3M parameters). |
| Self-training | EMA teacher (0.996). Pseudo-labels with confidence ≥ 0.968. ClassMix, colour jitter and Gaussian blur on the student input. The unlabeled loss weight ramps up over 250 iterations. |
| L<sub>U</sub> | On the raw unlabeled crop, decoder features are softly assigned to 32 anchors by a 3-step differentiable EM seeded from an EMA anchor bank. The loss pulls features to their anchors and pushes the anchors apart. Weight λ<sub>U</sub> = 0.05. |
| Optimisation | AdamW (decoder lr 1e-3, LoRA lr 1e-4, no weight decay) with a cosine schedule. 2,500 iterations, effective batch 16 labeled + 16 unlabeled crops of 512 px. |
| Evaluation | Whole image resized to 1024 px. The score is the student at the **last** iteration; there is no validation-based checkpoint selection. |

## Results

All numbers are mIoU (%) on the 2,000-image OpenEarthMap validation set (8 classes). Each result comes from one run
with seed 0. The baselines were re-run by us with their official code on the same splits, and each is reported at its
best validation epoch. RegLoRA is reported at its last iteration.

### City-biased OpenEarthMap

| Method | Encoder | 1/16 | 1/8 | 1/4 |
|---|---|:---:|:---:|:---:|
| MUCA | SegFormer-B2 | 51.75 | 55.38 | 57.92 |
| RS-MTDF | DINOv2-S | 58.40 | 59.36 | 60.68 |
| UniMatch V2 | DINOv2-S | – | 60.19 | 61.14 |
| **RegLoRA (ours)** | DINOv3-SAT ViT-L + LoRA | **62.86** | **64.42** | **64.51** |

1/16 and 1/8 use `configs/oem_1_{16,8}/reglora.yaml` (fp32). 1/4 uses `configs/oem_1_4/reglora.yaml` (bf16 encoder,
batch 4 × 4).

### Seen vs. unseen cities (1/8 split: 58 seen, 39 unseen cities)

| Method | All | Seen | Unseen | Gap (unseen − seen) |
|---|:---:|:---:|:---:|:---:|
| MUCA | 55.38 | 56.28 | 51.83 | −4.45 |
| RS-MTDF | 59.36 | 60.04 | 56.52 | −3.52 |
| UniMatch V2 | 60.19 | 60.90 | 57.31 | −3.59 |
| **RegLoRA (ours)** | **64.11** | **65.30** | **59.63** | −5.67 |

RegLoRA here uses `configs/oem_1_8/reglora_bf16.yaml`. The baselines have a smaller gap mostly because their
seen-city mIoU is lower: RegLoRA is ahead on unseen cities as well.

### Ablations

| Configuration | Trainable params | 1/16 | 1/8 |
|---|:---:|:---:|:---:|
| Labeled images only (`sup_only.yaml`) | 26.4M | 61.43 | 63.81 |
| + pseudo-labels (`pl_only.yaml`) | 26.4M | 62.74 | 64.22 |
| + L<sub>U</sub> = RegLoRA (`reglora.yaml`) | 26.4M | 62.86 | 64.42 |

| Encoder update, 1/8 | Trainable params | mIoU |
|---|:---:|:---:|
| Frozen encoder, labeled images only (`frozen_encoder.yaml`) | 23.3M | 62.05 |
| LoRA + PL + L<sub>U</sub> (`reglora_bf16.yaml`) | 26.4M | 64.11 |
| Full fine-tuning + PL + L<sub>U</sub> (`full_ft.yaml`) | 326M | 64.70 |

## Installation

```bash
git clone https://github.com/Vo-Linh/RegLoRA.git && cd RegLoRA
conda create -n reglora python=3.10 -y && conda activate reglora
pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Data

1. Download [OpenEarthMap](https://open-earth-map.org/), then arrange the tiles used here (1,500 train and 2,000 val
   images, listed in `data/splits/oem_city_biased/`):

   ```bash
   python tools/prepare_oem.py --oem /path/to/OpenEarthMap --out data/OpenEarthMap --link
   ```

2. Download the DINOv3 SAT-493M ViT-L/16 weights. Access is gated: first accept the
   [DINOv3 license](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) on Hugging Face.

   ```bash
   huggingface-cli login
   huggingface-cli download timm/vit_large_patch16_dinov3.sat493m --local-dir pretrained/dinov3_vitl16_sat493m
   # or: python tools/download_dinov3.py  (same weights, re-saved through timm)
   ```

See [docs/DATA.md](docs/DATA.md) for the expected layout and how the city-biased splits are defined.

## Training

```bash
# RegLoRA, 1/8 city-biased split. On one NVIDIA L4: about 12 h in fp32 (20 GB);
# about 4.6 h with configs/oem_1_8/reglora_bf16.yaml (8 GB)
python tools/train.py configs/oem_1_8/reglora.yaml

# ablations
python tools/train.py configs/oem_1_8/pl_only.yaml
python tools/train.py configs/oem_1_8/sup_only.yaml

# any config value can be overridden from the command line
python tools/train.py configs/oem_1_16/reglora.yaml anchor_loss.weight=0.1 seed=1 --work-dir work_dirs/lu0.1_s1
```

Outputs go to `work_dirs/<config>/`:

| File | Contents |
|---|---|
| `last.pth` | Student, teacher and anchor bank. Only the trained weights are stored. |
| `pred_last.npz` | Per-image confusion matrices on the validation set. |
| `resume.pth` | Periodic checkpoint. Re-running the same command resumes from it. |

## Evaluation

```bash
# mIoU and seen / unseen-city mIoU of a checkpoint
python tools/test.py configs/oem_1_8/reglora.yaml work_dirs/oem_1_8_reglora/last.pth --split-analysis --out pred.npz

# compare runs on seen / unseen cities with a paired city bootstrap (the first run is the reference)
python tools/compare_runs.py --split 1_8 \
    PL-only=work_dirs/oem_1_8_pl_only/pred_last.npz \
    RegLoRA=work_dirs/oem_1_8_reglora/pred_last.npz
```

## Model zoo

TODO: release checkpoints (LoRA + decoder weights only; the DINOv3 weights must be obtained under their own license).

## Repository structure

```
RegLoRA/
├── configs/                 # YAML configs (single inheritance via `_base_`)
│   ├── _base_/default.yaml
│   └── oem_1_{4,8,16}/      # one file per experiment in the tables above
├── data/splits/oem_city_biased/
├── docs/DATA.md
├── reglora/
│   ├── model.py             # DINOv3 + LoRA + Feature2Pyramid + UPerNet
│   ├── anchor_loss.py       # label-free anchor regulariser L_U
│   ├── trainer.py           # supervised / self-training loops
│   ├── data.py              # OpenEarthMap I/O, crop sampler
│   ├── evaluation.py        # mIoU, seen / unseen analysis, paired city bootstrap
│   └── config.py
└── tools/                   # train.py, test.py, compare_runs.py, prepare_oem.py, download_dinov3.py
```

## Citation

```bibtex
@inproceedings{TODO2026reglora,
  title     = {TODO},
  author    = {TODO},
  booktitle = {TODO},
  year      = {2026}
}
```

## Acknowledgements

This code builds on [DINOv3](https://github.com/facebookresearch/dinov3), [timm](https://github.com/huggingface/pytorch-image-models),
[Transformers](https://github.com/huggingface/transformers) (UPerNet head), [Kornia](https://github.com/kornia/kornia) and
[OpenEarthMap](https://open-earth-map.org/). The self-training recipe follows DACS / DAFormer, and the baselines are
[UniMatch V2](https://github.com/LiheYoung/UniMatch-V2), [RS-MTDF](https://github.com/earth-insights/RS-MTDF) and
[MUCA](https://github.com/wangshanwen001/RS-MUCA).

## License

The code is released under the [Apache 2.0 license](LICENSE). The DINOv3 weights are subject to the
[DINOv3 license](https://ai.meta.com/resources/models-and-libraries/dinov3-license/), and OpenEarthMap to its own terms of use.
