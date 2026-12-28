#!/usr/bin/env python3
"""Export a timm backbone for the Rust port: weights + golden activations.

Usage (the flake's torch shell supplies torch, timm and safetensors):
    nix develop .#torch -c python3 tools/export_timm.py \
        convnextv2_atto.fcmae_ft_in1k target/golden [--random-init]

    # The small pair committed under crates/mocap-burn/tests/assets:
    nix develop .#torch -c python3 tools/export_timm.py convnextv2_atto \
        crates/mocap-burn/tests/assets --random-init --name convnextv2_tiny \
        --dims 4,8,16,32 --depths 1,1,2,1 --size 64

Writes, in out_dir:
    <name>.safetensors         float32 state_dict (PyTorch layouts, timm tensor names)
    <name>.golden.safetensors  `input` [2,3,H,W] in [0, 1] and `feature.{1,2,3}` (stage outputs)

The golden file's safetensors metadata records where the numbers came from: the torch and timm
versions, the model, and whether the weights are `pretrained` or `random-init`.

The Rust side only reads these files. `--random-init` skips the pretrained download
and exports randomly initialised weights, which is enough to test numerical parity of the port.
`--dims`/`--depths` override the widths and depths (random init only), for a pair small enough
to commit.
"""
import argparse
import pathlib

import timm
import torch
from safetensors.torch import save_file

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def ints(text: str) -> tuple[int, ...]:
    return tuple(int(v) for v in text.split(","))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out_dir", type=pathlib.Path)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--name", help="file stem; defaults to the model name before the first dot")
    ap.add_argument("--dims", type=ints, help="four stage widths, e.g. 4,8,16,32")
    ap.add_argument("--depths", type=ints, help="four stage depths, e.g. 1,1,2,1")
    args = ap.parse_args()

    overrides = {}
    if args.dims or args.depths:
        if not args.random_init:
            ap.error("--dims/--depths have no pretrained weights; pass --random-init")
        if args.dims:
            overrides["dims"] = args.dims
        if args.depths:
            overrides["depths"] = args.depths
        # No classifier: it is unused by the port and would be most of a small file.
        overrides["num_classes"] = 0

    torch.manual_seed(0)
    model = timm.create_model(args.model, pretrained=not args.random_init, **overrides).eval()
    if args.random_init:
        # timm initialises biases and GRN parameters to zero and norm weights to one. A port that
        # dropped or swapped any of those would still agree, so perturb every constant tensor.
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "grn" in name:
                    p.normal_(0.0, 0.5)
                elif p.numel() > 1 and p.std() == 0:
                    p.add_(torch.randn_like(p) * 0.1)

    x = torch.rand(2, 3, args.size, args.size)
    feats = {}
    with torch.no_grad():
        h = model.stem((x - MEAN) / STD)
        for i, stage in enumerate(model.stages):
            h = stage(h)
            if i in (1, 2, 3):
                feats[f"feature.{i}"] = h.contiguous()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or args.model.split(".")[0]
    weights = {k: v.detach().float().contiguous() for k, v in model.state_dict().items()}
    meta = {
        "model": args.model,
        "weights": "random-init" if args.random_init else "pretrained",
        "torch": torch.__version__,
        "timm": timm.__version__,
        "size": str(args.size),
    }
    save_file(weights, args.out_dir / f"{name}.safetensors", metadata=meta)
    save_file(
        {"input": x.contiguous(), **feats},
        args.out_dir / f"{name}.golden.safetensors",
        metadata=meta,
    )
    print(f"wrote {len(weights)} tensors for {name} to {args.out_dir} ({meta})")


if __name__ == "__main__":
    main()
