"""Load an extracted build as a native library, without importing PyTorch."""

import ctypes as c
import json
from pathlib import Path
import platform
import sys
from zipfile import ZipFile


class Buffer(c.Structure):
    _fields_ = [("data", c.c_void_p), ("size", c.c_uint64)]


class Payload(c.Union):
    _fields_ = [("string", c.c_char_p), ("number", c.c_double), ("buffer", Buffer)]


class Value(c.Structure):
    _fields_ = [("type", c.c_uint32), ("value", Payload)]


def check_dispatch(library, cuda):
    module = c.CDLL(str(library.resolve()))
    if cuda:
        # A DLL present in the ZIP but discarded by link.exe would leave
        # at::hasCUDA() permanently false, including on machines with GPUs.
        get_module = c.windll.kernel32.GetModuleHandleW
        get_module.restype = c.c_void_p
        assert get_module("torch_cuda.dll"), "CUDA backend did not load"
    dispatch = module.extension_dispatch_v0
    dispatch.argtypes = [c.c_char_p, c.POINTER(Value), c.c_uint32, c.POINTER(Value)]
    dispatch.restype = c.c_int32
    args = (Value * 3)(Value(3, Payload(string=b"")), Value(2, Payload(number=1)),
                       Value(3, Payload(string=b"cpu")))
    result = Value()
    status = dispatch(b"load", args, len(args), c.byref(result))
    assert status == 1 and result.type == 3
    assert b"readable DeFormer" in result.value.string, result.value.string


def main():
    archive, target = Path(sys.argv[1]), sys.argv[2]
    system, arch, backend = target.split("-")
    assert system == {"win32": "windows", "darwin": "macos", "linux": "linux"}[sys.platform]
    machine = platform.machine().lower()
    assert arch == {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    if backend == "cu128":
        assert archive.suffix == ".zip"
    else:
        assert archive.suffix == ".mext" and archive.stat().st_size < 2**31
    suffix = {"windows": "dll", "macos": "dylib", "linux": "so"}[system]
    native = f"platform/{system}/{arch}"
    out = archive.parent / "extracted"
    out.mkdir()  # A previous run must never supply missing libraries.
    with ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        assert {"manifest.json", "effect.js", "torch/LICENSE", "torch/NOTICE"} <= names
        if system == "macos" and arch == "arm64":
            assert {"LICENSES/MLX.txt", "LICENSES/metal-cpp.txt", "torch/NOTICE-2.15"} <= names
            assert {f"{native}/libmlx.dylib", f"{native}/mlx.metallib"} <= names
        effect, = json.loads(bundle.read("manifest.json"))["contributes"]["audacity.effects"]
        assert effect["script"] == "effect.js"
        assert all("python" not in name and not name.endswith((".pt", ".py", ".pth")) for name in names)
        assert (f"{native}/torch_cuda.dll" in names) == (backend == "cu128")
        bundle.extractall(out)  # Also validates each entry's CRC.
    check_dispatch(out / native / f"deformer.{suffix}", backend == "cu128")
    print(f"{archive.name} passed native loading and dispatch checks on {target}")


if __name__ == "__main__":
    main()
