"""Fetch the DINOv3 ViT-L/16 SAT-493M weights (timm format) and store them as a single safetensors file.

    huggingface-cli login            # the repository is gated: accept the DINOv3 license on Hugging Face first
    python tools/download_dinov3.py  # -> pretrained/dinov3_vitl16_sat493m/model.safetensors"""
import argparse
import os

import timm
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='pretrained/dinov3_vitl16_sat493m/model.safetensors')
    a = ap.parse_args()
    m = timm.create_model('vit_large_patch16_dinov3.sat493m', pretrained=True, num_classes=0)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, a.out)
    print('saved', a.out)


if __name__ == '__main__':
    main()
