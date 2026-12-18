# DeFormer Stem Separation for Audacity 4

This offline effect separates one selected mono or stereo track into any subset
of 12 stereo stems. It adds tracks in one project edit and leaves the input
unchanged. Mute the input to hear the stems alone.

## Download and install

Open [Build DeFormer](https://github.com/kryksyh/audacity-meta-deformer-ext/actions/workflows/build.yml)
and select a successful run on `main`. Sign in to GitHub to download the
package for your machine. Artifacts are kept for seven days.

| Build target | Hardware | Processor choices |
| --- | --- | --- |
| `windows-x86_64-cpu` | Windows x64 | CPU |
| `windows-x86_64-cu128` | Windows x64 with a CUDA 12.8 compatible NVIDIA driver | CUDA or CPU |
| `macos-arm64-mps` | Apple Silicon, macOS 14 or later | MLX, Metal Performance Shaders (MPS) or CPU |
| `linux-x86_64-cpu` | Linux x64 | CPU |

1. Use an Audacity build with the `audacity.effects` extension API and
   `extension_dispatch_v0` (tested against the interfaces at `64103280ed`).
   Drag the downloaded `.mext` file onto Audacity.

   **Windows CUDA** uses a ZIP because the libraries exceed Audacity's 2 GiB
   installer limit. Close Audacity and extract the ZIP to
   `%LOCALAPPDATA%\Audacity\Audacity4\extensions\DeFormer`. For development
   builds, replace `Audacity4` with `Audacity4Development`.
   Check that `manifest.json` is directly inside `DeFormer`, then restart.
2. Request access at [facebook/DeFormer](https://huggingface.co/facebook/DeFormer).
   Download a trusted v1 checkpoint locally. Start with `deformer_s.pt`.
   The M, paper, and adversarial paper architectures are also supported.
   Check the file against the publisher's `checksums.sha256`. Model files
   use PyTorch serialization and must come from a trusted source.
3. Select a range on one track and open **Effect → DeFormer Stem Separation**.
   Select the checkpoint, processor and stems, then apply. Cancel discards
   pending tracks. CPU inference can take minutes per four-second window.

Audacity renders the selection at 44,100 Hz. The extension duplicates mono
input to stereo, runs the model at its native rate, and writes stereo tracks
at that rate beginning at the selection start. For other project rates the
duration is rounded to the 44,100 Hz sample grid. The last window is aligned
to the end of the selection. The extension normalizes a 50% overlap using a
floored Hann window, including the two endpoints.

There is no Python runtime, subprocess, network access, or model download
in the effect. The model is **not included** in the bundle.

## Inference

On Apple Silicon, use the same checkpoint for all three processor settings.

| Processor | Operation on Apple Silicon |
| --- | --- |
| Automatic | Run the network on the GPU with MLX in FP16. If MLX is unavailable, use MPS or CPU. |
| GPU | Run the network on the GPU with LibTorch MPS in FP32. |
| CPU | Run the network on the CPU with LibTorch in FP32. |

FP16 can change output samples. Select **GPU** for the previous precision.
On Windows and Linux, **Automatic** selects CUDA if available, then CPU.
**GPU** requires a compatible accelerator. If a device operation fails or
device memory runs out, retry with **CPU**.

The Fourier transforms and overlap operations use FP32 on the CPU.
The extension processes independent rows in batches and decodes only the
requested stems. All 12 streams interact before decoding. For long selections,
each four-second window adds two seconds of audio after the first window.

## Build from source

Use CMake 3.24 or later. Use C++20 on macOS and C++17 on Windows and Linux.
Windows builds use Visual Studio 2022 with Desktop development with C++.
On macOS install the Xcode Command Line Tools. The native ABI header is
included, so building the editor is unnecessary.

From a clean checkout, use a target from the table above. This example
downloads the Linux SDK. The helper verifies each SHA-256 before extraction
into `libtorch/`. Windows and Linux use LibTorch 2.10.0. Apple Silicon uses
LibTorch 2.15.0 and the native SDK from the MLX Metal 0.32.5 wheel.

```sh
cmake -DSDK=linux-x86_64-cpu -P cmake/FetchLibTorch.cmake
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/libtorch"
cmake --build build --config Release --parallel 2
```

On Apple Silicon, use `-DSDK=macos-arm64-mps` in the first command and
add `-DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0`
to the second. On Windows, run the
following in PowerShell. Substitute `windows-x86_64-cpu` for the CPU version.

```powershell
cmake -DSDK=windows-x86_64-cu128 -P cmake/FetchLibTorch.cmake
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 "-DCMAKE_PREFIX_PATH=$PWD/libtorch"
cmake --build build --config Release --parallel 2
```

Windows links the SDK's prebuilt libraries. Building the CUDA package does
not require a GPU or the CUDA compiler. Keep separate SDK and build directories
for different targets. To reuse an existing SDK, skip the download and set
`CMAKE_PREFIX_PATH` to its root. On Apple Silicon, set `MLX_ROOT` if the MLX
headers, libraries and LICENSE are outside `libtorch/mlx/`.

The result is `build/DeFormer.mext` or, for Windows CUDA,
`build/DeFormer.zip`. The unpacked extension is in `build/bundle`.
The macOS build adjusts the staged libraries to load OpenMP
from the bundle and uses ad hoc signatures. CI builds are not notarized.

## Development tests

[GitHub Actions](.github/workflows/build.yml) builds every target on pushes,
pull requests and manual runs. Each runner checks the Audacity edit contract,
compares native CPU inference against the reference implementation, then loads
the extracted package after removing the SDK. These tests use generated weights.
Verifying GPU inference requires a compatible GPU.

Run the JavaScript tests with Node.js 20 or later. To check a freshly built
package, run the second command with the appropriate target. This extracts
the package into a new `build/extracted` directory.

```sh
node --test tests/effect.test.cjs
python -I tests/package.py build/DeFormer.mext linux-x86_64-cpu
```

For numerical tests, use Python 3.12. On macOS install PyTorch 2.15.0 and
torchaudio 2.11.1. On Windows and Linux install the CPU versions of PyTorch
and torchaudio 2.10.0. Install the pinned reference package and enable CTest
in the configured build directory.

```sh
python -m pip install 'https://codeload.github.com/facebookresearch/DeFormer/tar.gz/277ff0b0243580b3bc82817cbb7889243986b5fd#sha256=310920dbc3012c0667498635a72c7623688363a10a0364771d9149cfc06d7d2f'
cmake -S . -B build -DDEFORMER_TESTS=ON
cmake --build build --config Release --target compare
ctest --test-dir build -C Release --output-on-failure
```

The test generates deterministic small models with nonzero attention weights.
It compares the native dispatch ABI to the upstream separator for mono,
stereo, all stems, selected stems, both encoder depths and different final
window lengths. On a Mac with Metal, test both processors with these commands.

```sh
python tests/parity.py build/compare --device auto
python tests/parity.py build/compare --device gpu
```

The MLX test checks peak sample error and relative RMS error against the
FP32 reference. To additionally compare a real checkpoint, run
`python tests/parity.py build/compare --checkpoint /path/to/deformer_s.pt`
with ample RAM. Use `--device gpu` for a device comparison. The full reference
can use substantially more memory than the native implementation.

## Attribution and third-party licenses

Based on Or Tal and Yossi Adi,
[DeFormer: Latent-Based Music Source Separation Beyond Four Stems](https://facebookresearch.github.io/DeFormer/),
and the [official release](https://github.com/facebookresearch/DeFormer)
by Meta Platforms, Inc. and affiliates. The native implementation uses
streaming overlap-add, independent row batches and per-stem decoding.
Meta publishes DeFormer under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Respect the noncommercial terms and the model access conditions.

The [Audacity ABI header](https://github.com/audacity/audacity/blob/64103280ed4c381ff3596a618db30e063679e0c7/src/extensions/native/nativeextension.h)
is GPL-3.0-only. The local copy adds a Windows DLL import declaration for the
test executable. See [LICENSES](LICENSES) for the Audacity header and DeFormer
license texts. [LibTorch notices](torch-notices) accompany the bundled
runtime. The Apple Silicon package includes the [MLX](https://github.com/ml-explore/mlx)
license in `LICENSES/MLX.txt`. Check the applicable third-party redistribution terms, including
those for NVIDIA libraries, before redistributing binaries.
