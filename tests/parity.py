"""Development-only numerical comparison with the official DeFormer package."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from deformer import DeFormer, DeFormerConfig, Separator, export_checkpoint, load_model


def fixture(path, levels, segment):
    cfg = DeFormerConfig(dims=[4, 16, 32, 48][:levels + 1], slot_width=32,
                         segment_samples=segment, n_demix_layers=1)
    model = DeFormer(cfg).eval()
    # Fresh models initialize several residual projections to zero. Exercise
    # the attention and MLP paths as well as the encoder and decoder.
    with torch.no_grad():
        for weight in model.parameters():
            if not weight.count_nonzero():
                weight.normal_(std=0.015)
    export_checkpoint(model, path)


def compare(args, directory, path, channels, frames, mask):
    audio = torch.randn(channels, frames, dtype=torch.float32) * 0.1
    source = directory / "input.f32"
    output = directory / "output.f32"
    audio.numpy().tofile(source)
    subprocess.run([args.executable, path, source, output, str(channels), str(mask), args.device], check=True)

    model = load_model(path)
    selected = [name for i, name in enumerate(model.cfg.sources) if mask & (1 << i)]
    with torch.inference_mode():
        reference = Separator(model).separate(audio, 44100, stems=selected)
    expected = torch.stack(list(reference.values())).numpy()
    actual = np.fromfile(output, np.float32).reshape(expected.shape)
    error = np.max(np.abs(actual - expected))
    print(f"{channels} channels, {frames} frames, {len(selected)} stems: max absolute error {error:.3g}")
    if args.device == "auto" and torch.backends.mps.is_available():
        # MLX uses FP16. Check the peak sample error and the relative RMS error.
        relative = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
        print(f"Relative RMS error {relative:.3g}")
        assert error < 0.002 and relative < 0.005
    else:
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=1e-5, equal_nan=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", choices=["cpu", "auto", "gpu"], default="cpu")
    parser.add_argument("--checkpoint", type=Path, help="Also test a trusted release checkpoint (memory intensive)")
    args = parser.parse_args()
    torch.manual_seed(997)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "test model.pt"
        fixture(path, 2, 44100)
        compare(args, root, path, 1, 4097, 4095)
        compare(args, root, path, 2, 44100, 1 << 2)
        compare(args, root, path, 2, 70001, 5)
        fixture(path, 3, 176400)
        compare(args, root, path, 2, 67213, 1 << 11)
        if args.checkpoint:
            compare(args, root, args.checkpoint, 2, 176400, 1 << 2)


if __name__ == "__main__":
    main()
