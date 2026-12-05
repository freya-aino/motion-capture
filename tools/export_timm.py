#!/usr/bin/env python3
"""Export a timm backbone for the Rust port: weights + golden activations.

Usage:
    uv run --with torch --with timm --with safetensors --with numpy \
        tools/export_timm.py convnextv2_atto.fcmae_ft_in1k out_dir [--random-init]

Writes, in out_dir:
    <name>.safetensors         float32 state_dict (PyTorch layouts, timm tensor names)
    <name>.golden.safetensors  `input` [2,3,H,W] in [0, 1] and `feature.{1,2,3}` (stage outputs)

The Rust side only reads these files. `--random-init` skips the pretrained download
and exports randomly initialised weights, which is enough to test numerical parity of the port.
"""
import argparse
import pathlib

import timm
import torch
from safetensors.torch import save_file

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out_dir", type=pathlib.Path)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--random-init", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    model = timm.create_model(args.model, pretrained=not args.random_init).eval()
    if args.random_init:
        # Zero-initialised GRN parameters would make that layer an identity; perturb them.
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "grn" in name:
                    p.normal_(0.0, 0.5)

    x = torch.rand(2, 3, args.size, args.size)
    feats = {}
    with torch.no_grad():
        h = model.stem((x - MEAN) / STD)
        for i, stage in enumerate(model.stages):
            h = stage(h)
            if i in (1, 2, 3):
                feats[f"feature.{i}"] = h.contiguous()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = args.model.split(".")[0]
    weights = {k: v.detach().float().contiguous() for k, v in model.state_dict().items()}
    save_file(weights, args.out_dir / f"{name}.safetensors")
    save_file({"input": x.contiguous(), **feats}, args.out_dir / f"{name}.golden.safetensors")
    print(f"wrote {len(weights)} tensors for {name} to {args.out_dir}")


if __name__ == "__main__":
    main()
