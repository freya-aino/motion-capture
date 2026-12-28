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

# Widths for `--tiny`: small enough that the files can be committed as test assets, and still
# every tensor name and every code path of the full-size model.
VIT_TINY = {"embed_dim": 16, "depth": 2, "num_heads": 2}


def is_vit(model: str) -> bool:
    return model.split(".")[0].startswith("vit_")


def export_vit(args) -> None:
    """A plain ViT (timm `VisionTransformer` or `Eva`: the DINOv2 and DINOv3 models).

    Writes `<name>.safetensors` as for a ConvNeXt, and in `<name>.golden.safetensors` the
    `input` [2,3,H,W] in [0, 1] and `tokens` [2, prefix + patches, dim]: `forward_features`,
    which is the class token, the registers and the patch tokens after the final norm.

    The model is built with `dynamic_img_size`, so a learned positional table stays on the grid
    it was created on (`--native-size`) and timm resamples it for the `--size`/`--width` the
    goldens are computed at; the Rust loader has to do the same resampling to match.
    """
    name = args.model.split(".")[0]
    kwargs = {"dynamic_img_size": True}
    if args.native_size is not None:
        kwargs["img_size"] = args.native_size
    if args.tiny:
        if not args.random_init:
            raise SystemExit("--tiny has no pretrained weights; pass --random-init")
        kwargs.update(VIT_TINY)
        name += "_tiny"

    torch.manual_seed(0)
    model = timm.create_model(args.model, pretrained=not args.random_init, **kwargs).eval()
    if args.random_init:
        # timm starts layer scale at 1e-5 and biases, tokens and norms at zero or one, which
        # would make a block close to the identity and hide a wrongly loaded tensor. Give every
        # one-dimensional parameter and every token a value that matters.
        #
        # The matrices need it too. timm draws them at a standard deviation of 0.02, which
        # leaves every attention logit near zero and the attention uniform: the queries, the
        # keys, their biases and the rotary position then change nothing, and a port that got
        # any of them wrong would still match (the Rust tests found this by matching at the
        # wrong rotary temperature). Fan-in scaling gives logits of order one.
        with torch.no_grad():
            for pname, p in model.named_parameters():
                if "gamma" in pname or pname.endswith(("token", "pos_embed")):
                    p.normal_(0.0, 0.5)
                elif pname.endswith("bias"):
                    p.normal_(0.0, 0.2)
                elif p.ndim == 1:  # LayerNorm weights
                    p.normal_(1.0, 0.2)
                elif p.ndim == 2:  # Linear weights, [out, in]
                    gain = 1.5 if "qkv" in pname else 1.0
                    p.normal_(0.0, gain / p.shape[1] ** 0.5)

    x = torch.rand(2, 3, args.size, args.width or args.size)
    with torch.no_grad():
        tokens = model.forward_features((x - MEAN) / STD)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().float().contiguous() for k, v in model.state_dict().items()}
    save_file(weights, args.out_dir / f"{name}.safetensors")
    save_file(
        {"input": x.contiguous(), "tokens": tokens.float().contiguous()},
        args.out_dir / f"{name}.golden.safetensors",
    )
    print(f"wrote {len(weights)} tensors for {name} to {args.out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out_dir", type=pathlib.Path)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--random-init", action="store_true")
    # ViT only (see `export_vit`).
    ap.add_argument("--width", type=int, default=None, help="input width when not square")
    ap.add_argument("--native-size", type=int, default=None, help="image size the model is built at")
    ap.add_argument("--tiny", action="store_true", help="tiny widths, for committed test assets")
    args = ap.parse_args()
    if is_vit(args.model):
        return export_vit(args)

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
