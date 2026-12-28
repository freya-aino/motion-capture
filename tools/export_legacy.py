#!/usr/bin/env python3
"""Export the legacy PyTorch blocks for the Rust port: weights + golden activations.

Usage (the flake's torch shell supplies torch and safetensors):
    nix develop .#torch -c python3 tools/export_legacy.py crates/mocap-burn/tests/assets

Writes, in out_dir, one pair per module of `legacy/motion_capture`:
    legacy_<module>.safetensors         float32 state_dict (PyTorch layouts and names)
    legacy_<module>.golden.safetensors  `input.<i>` and `output.<i>`, in forward order

for `backbone` (`model.Backbone`), `head` (`model.PyramidTransformerHead`) and `detection`
(`components.convolution.Detection`), which between them contain every ported block: ConvBlock,
BottleneckBlock, C2f, SPPF, AttentionBlock, PyramidTransformer and LL_LM_Attention.

There are no trained legacy checkpoints, so the weights are randomly initialised (seed 0) and
every tensor PyTorch initialises to a constant - biases, norm weights, BatchNorm running
statistics - is perturbed, so that a port which dropped or swapped one could not agree. Modules
run in eval mode. The Rust side only reads these files (`crates/mocap-burn/tests/legacy.rs`).
"""
import argparse
import pathlib
import sys
import types

import torch
from safetensors.torch import save_file

# `motion_capture.utils.torchhelpers` imports numpy-quaternion at module level for helpers that
# none of the exported modules call. Stub it instead of adding a dependency or editing legacy/.
sys.modules.setdefault("quaternion", types.ModuleType("quaternion"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "legacy"))

from motion_capture.components.convolution import Detection  # noqa: E402
from motion_capture.model import Backbone, PyramidTransformerHead  # noqa: E402


def perturb(model: torch.nn.Module) -> torch.nn.Module:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad and p.numel() > 1 and p.std() == 0:
                p.add_(torch.randn_like(p) * 0.1)
            # At PyTorch's initial scale the attention output is a small correction to the
            # residual it is added to, so an error on the key/value path (the upsampled memory,
            # say) barely reaches the outputs. Scale the projections so that it does.
            if "multi_head_attention" in name and p.dim() == 2:
                p.mul_(4.0)
        for name, b in model.named_buffers():
            if name.endswith("running_mean"):
                b.normal_(0.0, 0.2)
            elif name.endswith("running_var"):
                b.uniform_(0.5, 1.5)
    return model.eval()


def export(out_dir: pathlib.Path, name: str, model: torch.nn.Module, inputs, call) -> None:
    with torch.no_grad():
        outputs = call(model, inputs)
    # BatchNorm's step counter is an integer the forward pass never reads.
    weights = {
        k: v.detach().float().contiguous()
        for k, v in model.state_dict().items()
        if v.is_floating_point()
    }
    meta = {"module": type(model).__name__, "weights": "random-init", "torch": torch.__version__}
    golden = {f"input.{i}": t.contiguous() for i, t in enumerate(inputs)}
    golden |= {f"output.{i}": t.contiguous() for i, t in enumerate(outputs)}
    save_file(weights, out_dir / f"legacy_{name}.safetensors", metadata=meta)
    save_file(golden, out_dir / f"legacy_{name}.golden.safetensors", metadata=meta)
    print(f"wrote {len(weights)} tensors for legacy_{name} to {out_dir} ({meta})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=pathlib.Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    export(
        args.out_dir,
        "backbone",
        perturb(Backbone(output_channels=32, depth=1, input_channels=3)),
        [torch.rand(2, 3, 64, 64)],
        lambda m, x: m(x[0]),
    )
    # The deepest map is 5x5: the initial predictor shrinks it by four.
    export(
        args.out_dir,
        "head",
        perturb(
            PyramidTransformerHead(
                input_dims=16, input_length=25, output_dims=4, output_length=2, num_heads=2
            )
        ),
        [torch.randn(2, 4, 20, 20), torch.randn(2, 8, 10, 10), torch.randn(2, 16, 5, 5)],
        lambda m, x: m(x),
    )
    export(
        args.out_dir,
        "detection",
        perturb(Detection(in_channels=8, out_length=2, num_classes=3)),
        [torch.randn(2, 8, 6, 6)],
        lambda m, x: m(x[0]),
    )


if __name__ == "__main__":
    main()
