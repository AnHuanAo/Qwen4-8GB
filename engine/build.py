"""Offline build, using a pinned set of unmodified source blobs plus local changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from environment import BUILD, EXE, private_dir, require, directory, find, cuda_root, dll_env, worker_idle
from nvkv import generate

LOCK = json.loads((HERE / "sources.json").read_bytes())


def stage(name, content):
    p = BUILD / name
    require(p.resolve().is_relative_to(BUILD) and not p.is_symlink(), "Unsafe staging path")
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.is_file() or p.read_bytes() != content:
        tmp = p.with_suffix(p.suffix + ".next")
        with tmp.open("xb") as f:
            f.write(content)
        tmp.replace(p)


def sources():
    repo = directory("extensa", "../extensa")
    expected = LOCK["base"]
    if (repo / ".git").exists():
        cmd = ["git", "--no-optional-locks", "-C", str(repo), "cat-file", "--batch"]
        query = "".join(LOCK["commit"] + ":" + p + "\n" for p in expected)
        result = subprocess.run(cmd, input=query.encode(), check=True, stdout=subprocess.PIPE,
                                env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_OPTIONAL_LOCKS": "0",
                                     "GIT_TERMINAL_PROMPT": "0", "GIT_NO_REPLACE_OBJECTS": "1"})
        import io
        chunks = io.BytesIO(result.stdout)
        def read(_):
            oid, kind, size = chunks.readline().split()
            require(kind == b"blob", "Expected a pinned Git blob")
            blob = chunks.read(int(size))
            require(chunks.read(1) == b"\n", "Incomplete Git blob")
            return blob
    else:
        def read(p):
            return (repo / p).read_bytes().replace(b"\r\n", b"\n")
    for path, oid in expected.items():
        raw = read(path)
        actual = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
        require(actual == oid, "Unexpected base source: " + path)
        stage(path, raw)
    for path in LOCK["overlay"]:
        stage(path, (HERE / "overlay" / path).read_bytes().replace(b"\r\n", b"\n"))
    outputs = {}
    generate(BUILD, lambda name, text: outputs.update({name: text.encode("utf8")}))
    require({p: hashlib.sha256(b).hexdigest() for p,b in outputs.items()} == LOCK["generated"],
            "NVFP4 translation unit mismatch. Review the generator before compiling.")
    for path, raw in outputs.items():
        stage("kvfp/" + path, raw)
    print("Verified pinned base and five NVFP4 generation hashes.", flush=True)


def toolchain():
    finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    args = [finder, "-latest", "-products", "*", "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath", "-utf8"]
    vs = Path(subprocess.check_output(args).decode("utf-8-sig").strip())
    vc = find(vs, "vcvars64.bat", ["VC/Auxiliary/Build"])
    env = os.environ.copy()
    env["Q4_VC"] = str(vc)
    buf = subprocess.check_output('cmd.exe /d /u /s /c "call "%Q4_VC%" >nul && set"', env=env)
    env = {k.upper(): v for k, _, v in (s.partition("=") for s in buf.decode("utf-16le").splitlines()) if k}
    env["VSLANG"] = "1033"
    ninja = shutil.which("ninja.exe", path=env["PATH"]) or find(
        vs, "ninja.exe", ["Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja"])
    cuda = cuda_root()
    nvcc = find(cuda, "nvcc.exe", ["bin"])
    env["CUDA_PATH"] = str(cuda)
    env["PATH"] = str(nvcc.parent) + ";" + str(nvcc.parent/"x64") + ";" + env["PATH"]
    return env, ninja


def ninja_rules():
    pcre = directory("pcre2")
    for file, subs in (("pcre2-8.lib", ["lib",""]), ("pcre2.h", ["include",""])):
        stage("deps/" + file, find(pcre, file, subs).read_bytes())
    flags = "/DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS /DEXTENSA_MODEL_QWEN4_MOE=1 /DENABLE_EXPERIMENTAL_NPU_VISION=1"
    cuda = str(cuda_root()).replace("$", "$$")
    lines = [
        "ninja_required_version = 1.7",
        'cxxflags = /nologo /std:c++20 /utf-8 /O2 /arch:AVX2 /GS /guard:cf /EHsc /GR- /MD /W3 /Iinclude /I"'+cuda+'/include" /Ideps /Isrc /Isrc/models/qwen4_moe ' + flags,
        'nvflags = -std=c++20 -O3 --use_fast_math -gencode arch=compute_120a,code=sm_120a --expt-relaxed-constexpr -allow-unsupported-compiler -Xcompiler /std:c++20,/utf-8,/O2,/EHsc,/GR-,/MD,/DNOMINMAX,/DWIN32_LEAN_AND_MEAN,/D_CRT_SECURE_NO_WARNINGS -Iinclude -I"'+cuda+'/include" -I. -Ideps -Isrc/models/qwen4_moe -DEXTENSA_MODEL_QWEN4_MOE=1 -DENABLE_EXPERIMENTAL_NPU_VISION=1',
        "rule cxx",
        '  command = cl.exe $cxxflags $extra /c "$in" /Fo"$out"',
        "  description = CXX $in",
        "rule cu", '  command = nvcc.exe $nvflags -c "$in" -o "$out"',
        "  description = CUDA $in",
        "rule link",
        '  command = link.exe /nologo /OUT:"$out" $in /GUARD:CF /LIBPATH:"'+cuda+'/lib/x64" /LIBPATH:deps cudart.lib cublas.lib cublasLt.lib pcre2-8.lib ws2_32.lib kernel32.lib /MANIFEST:EMBED /MANIFESTINPUT:utf8.manifest',
        "  description = LINK $out",
    ]
    headers = [p for p in [*LOCK["base"], *LOCK["overlay"]] if p.endswith((".h",".hpp",".cuh",".def",".inc"))]
    lines.append("build all_headers: phony " + " ".join(headers + ["kvfp/ops_qsa_common.cuh"]))
    objects = []
    for path in LOCK["sources"] + ["tests/kv_nv_probe.cu"]:
        obj = "obj/" + path + ".obj"
        node = Path(path).name
        src = "kvfp/"+node if node in LOCK["generated"] else path
        if src.endswith(".cu"):
            lines.append(f"build {obj}: cu {src} | all_headers")
        else:
            # Localized /showIncludes output is not reliably parsed by Ninja.
            lines.append(f"build {obj}: cxx {src} | all_headers deps/pcre2.h")
            if node in ("cpu_nvfp4.cpp","cpu_nvfp4_kernels.cpp"):
                lines.append("  extra = /D__AVXVNNI__=1 /I. /FIvnni.h")
        objects.append(obj)
    probe = objects.pop()
    for name, objs in [("q4-256",objects), ("probe",[probe])]:
        lines.append("build bin/"+name+".exe: link "+" ".join(objs)+" | utf8.manifest deps/pcre2-8.lib")
    lines.append("default bin/q4-256.exe bin/probe.exe")
    stage("build.ninja", ("\n".join(lines)+"\n").encode())


def build(jobs, probe=False):
    worker_idle()
    private_dir(".build")
    require(shutil.disk_usage(BUILD).free > 1024**3, "Low disk space")
    env, ninja = toolchain()
    sources()
    ninja_rules()
    subprocess.run([ninja, "-j", str(jobs)], cwd=BUILD, env=env, check=True,
                   creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    digest = hashlib.sha256(EXE.read_bytes()).hexdigest()
    stage("bin/q4-256.sha256", (digest+"\n").encode())
    print("q4-256.exe SHA256", digest, flush=True)
    if probe:
        worker_idle()
        subprocess.run([EXE.with_name("probe.exe")], cwd=BUILD, env=dll_env(False), check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, choices=(1,2,3,4), default=2)
    ap.add_argument("--probe", action="store_true")
    opt = ap.parse_args()
    build(opt.jobs, opt.probe)
