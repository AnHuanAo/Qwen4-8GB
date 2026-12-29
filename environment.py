"""Local path resolution. Never change the parent shell or user configuration."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / ".build"
EXE = BUILD / "bin/q4-256.exe"
LOCAL = ROOT / "local.json"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def directory(name, default=None):
    options = json.loads(LOCAL.read_bytes()) if LOCAL.is_file() else {}
    value = os.getenv("Q4_" + name.upper()) or options.get(name) or default
    require(value, "Set Q4_" + name.upper() + " or local.json field " + name)
    p = (ROOT / value).resolve()
    require(p.is_dir(), "Missing directory for " + name)
    return p


def find(folder, name, subdirs=("",)):
    for sub in subdirs:
        path = folder / sub / name
        if path.is_file():
            return path
    raise RuntimeError("Missing " + name)


def cuda_root():
    return directory("cuda", os.getenv("CUDA_PATH") or os.getenv("CUDA_PATH_V13_0"))


def dll_env(npu=True):
    cuda = cuda_root()
    cuda_bin = find(cuda, "cudart64_13.dll", ("bin/x64", "bin")).parent
    for lib in ("cublas64_13.dll", "cublasLt64_13.dll"):
        find(cuda_bin, lib)
    pcre = find(directory("pcre2"), "pcre2-8.dll", ("bin", "")).parent
    search = [cuda_bin, pcre]
    if npu:
        ov = directory("openvino")
        for lib in ("openvino_c.dll", "openvino.dll", "openvino_intel_npu_plugin.dll"):
            find(ov, lib)
        search.append(ov)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("WAVE29_", "EXTENSA_", "Q4_"))}
    env["PATH"] = os.pathsep.join([*(str(p) for p in search), env["PATH"]])
    return env


def private_dir(name):
    path = ROOT / name
    require(path.parent == ROOT and not path.is_symlink() and not path.is_junction(), "Unsafe work directory")
    path.mkdir(exist_ok=True)
    return path


def worker_idle():
    import psutil
    import socket
    busy = ("kvfp-", "wave29", "q4-256.exe", "kv15-twin", "qwen4-nvfp4", "extensa.exe")
    for proc in psutil.process_iter(["name"]):
        if (proc.info["name"] or "").lower().startswith(busy):
            raise RuntimeError("Another engine is running. This launcher will not stop or join it.")
    # Detect an existing gateway even during startup or recovery.
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            s.bind(("127.0.0.1", 8080))
        except OSError as exc:
            raise RuntimeError("Daily port 8080 is busy. No changes made.") from exc
