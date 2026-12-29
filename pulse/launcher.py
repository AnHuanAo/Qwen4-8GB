"""Start only the dedicated Windows worker. Never attach to an existing model."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading
import time

from environment import EXE, ROOT, directory, dll_env, require, private_dir, worker_idle
from extensa_guard import memory
from stats import parse

HOST = "127.0.0.1"
MODEL = "qwen4-35b-a3b-abliterated-nvfp4"
PROFILE = json.loads((ROOT / "profiles/qwen4-8gb-256k.json").read_bytes())
DEFAULT_PORT = PROFILE["gateway"]["port"]
ENGINE = PROFILE["engine"]
CONTEXT = PROFILE["gateway"]["context_tokens"]
LIMIT = PROFILE["gateway"]["max_output_tokens"]
GIB = 1024**3


def assets():
    model = directory("model", "../Qwen4-35B-A3B-abliterated-NVFP4-w3joe")
    draft = directory("draft", "../Strata/install/qwen4-tuning/radixark-qwen4-dflash2")
    files = [model/f"model-{i:05d}-of-00011.safetensors" for i in range(1,12)]
    files += [model/"config.json", model/"model.safetensors.index.json", model/"tiktoken.model",
              draft/"config.json", draft/"model.safetensors"]
    require(all(f.is_file() and f.stat().st_size > 0 for f in files), "Missing model or DFlash2 assets")
    require(len(list(model.glob("model-*.safetensors"))) == 11, "Unexpected shard count")
    return model, draft


def check_resources():
    mem = memory()
    require(mem["ram_free_mib"] >= 16000 and mem.get("commit_free_mib", 32000) >= 30000,
            "Insufficient free RAM or commit for a separate 35B worker")
    free = int(subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=memory.free",
                                        "--format=csv,noheader,nounits"], timeout=10).strip())
    require(free >= 5500, f"Only {free} MiB VRAM free")
    require(shutil.disk_usage(ROOT).free > 5*GIB, "Need 5 GiB free for cold page fallback")
    print(f"Available RAM {mem['ram_free_mib']} MiB, VRAM {free} MiB", flush=True)


def check_binary():
    require(EXE.is_file() and EXE.with_suffix(".sha256").is_file(), "Run build.cmd first")
    sha = hashlib.sha256(EXE.read_bytes()).hexdigest()
    require(EXE.with_suffix(".sha256").read_text("ascii").strip() == sha, "Engine fingerprint mismatch")
    return sha


def worker_args(port, npu, spill, work=None):
    model, draft = assets()
    # Extensa otherwise saves an expert profile beside the model on normal exit.
    # Real runs and isolated smoke tests must never share that implicit path.
    work = work or ROOT / "runtime"
    require(work.resolve().is_relative_to(ROOT / "runtime"), "Unsafe worker state directory")
    expert = work / "experts.bin"
    for item in (expert, work / "experts.bin.tmp", work / "npu-cache"):
        require(not item.is_symlink() and not item.is_junction(), "Linked runtime target")
    require(PROFILE["model"] == MODEL and PROFILE["gateway"]["bind"] == HOST and
            PROFILE["gateway"]["concurrency"] == 1 and CONTEXT == 262144 and LIMIT == 49152 and not ENGINE["relaxed"] and
            ENGINE["kv"] == "NVFP4" and ENGINE["spec_window"] == 6, "Unsupported release profile")
    env = dll_env(npu)
    env.update(Q4_PARENT_PIPE="1", Q4_PHASE_TIMING="1", WAVE29_LIVE_METRICS="1",
               EXTENSA_KV_SPILL_DIR=spill, EXTENSA_FAST_LOAD="0",
               EXTENSA_CPU_THREADS=str(ENGINE["cpu_threads"]), EXTENSA_CPU_SPIN_MODE="short",
               EXTENSA_PIN_MAX_MIB=str(ENGINE["host_pin_max_mib"]),
               EXTENSA_PIN_HEADROOM_MIB=str(ENGINE["memory_guard_mib"]),
               EXTENSA_PULSE_MEMORY_GUARD="1", EXTENSA_DECODE_GRAPH="0",
               EXTENSA_DRAFT_VOCAB="131072", EXTENSA_PREFILL_CPU_SHARE="0", EXTENSA_PLE_CACHE_MB="64",
               EXTENSA_VRAM_KV_PAGES=str(ENGINE["hot_pages_max"]),
               EXTENSA_NPU_VISION="1" if npu else "0", EXTENSA_NPU_VISION_PREC=ENGINE["npu_precision"],
               EXTENSA_NPU_VISION_MAX_PATCHES=str(ENGINE["npu_max_patches"]), EXTENSA_NPU_VISION_FIT="1",
               EXTENSA_NPU_VISION_CACHE_DIR=(work / "npu-cache").relative_to(ROOT).as_posix())
    def arg(path):
        return os.path.relpath(path, ROOT) if path.drive.lower() == ROOT.drive.lower() else str(path)
    cmd = [str(EXE), "serve", arg(model), "--dflash", arg(draft), "--ctx", str(CONTEXT),
           "--kv-mode", "nvfp4", "--buffered-ple", "--effort", "high", "--prefix-cache-disk-mib", "0",
           "--expert-profile", expert.relative_to(ROOT).as_posix(),
           "--model-name", MODEL, "--host", HOST, "--port", str(port), "--idle-sleep", "0",
           "--vram-headroom", str(ENGINE["vram_headroom_mib"]), "--spec-window", str(ENGINE["spec_window"]),
           "--temp", "1", "--top-p", "0.95", "--top-k", "20"]
    return cmd, env


def call(port, route, obj=None, timeout=120):
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        conn.request("GET" if obj is None else "POST", route,
                     None if obj is None else json.dumps(obj).encode(), {"Content-Type":"application/json"})
        r = conn.getresponse()
        data = r.read()
        require(r.status == 200, f"HTTP {r.status} on {route}")
        return json.loads(data)
    finally:
        conn.close()


class Worker:
    def __init__(self, npu, stats, live, guard):
        self.npu = npu
        self.stats = stats
        self.live = live
        self.guard = guard
        self.proc = None
        self.scratch = None
        self.warm = threading.Event()
        self.listening = threading.Event()
        self.stopped = False
        self.reader = None
        self.port = 0

    def read(self):
        for raw in self.proc.stdout:
            if raw.startswith(b"[q4-phase-v1] "):
                if not self.warm.is_set():
                    event = parse(raw)
                    if event and event[0] == "complete" and event[3]:
                        self.warm.set()
                else:
                    self.stats.record(raw)
            elif raw.startswith(b"[pulse-live] "):
                try:
                    self.live(json.loads(raw[13:]))
                except (ValueError, TypeError):
                    pass
            elif raw.startswith(b"[extensa-srv] listening on "):
                self.listening.set()
            elif raw.startswith(b"[pulse-fault] "):
                self.guard.signal(raw.decode("ascii","replace"))
            elif raw.startswith(b"[extensa-srv] stopped cleanly"):
                self.stopped = True
            elif not self.listening.is_set() and (b"error" in raw.lower() or b"fail" in raw.lower()):
                # No user traffic before startup. Keep diagnostics out of persistent logs.
                print(raw.decode("utf8","replace").strip()[:240], flush=True)

    def start(self):
        check_resources()
        private_dir("runtime")
        self.scratch = tempfile.TemporaryDirectory(prefix="spill-", dir=ROOT/"runtime")
        folder = Path(self.scratch.name)
        with tempfile.NamedTemporaryFile(dir=folder) as probe:
            probe.write(b"KV")
            probe.seek(0)
            require(probe.read()==b"KV", "Spill directory is not writable")
        with socket.socket() as s:
            s.bind((HOST, 0))
            self.port = s.getsockname()[1]
        cmd, env = worker_args(self.port, self.npu, folder.relative_to(ROOT).as_posix(), self.guard.folder)
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        self.guard.pid = self.proc.pid
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()
        print("Loading 256K NVFP4 + DFlash2...", flush=True)
        for _ in range(300):
            require(self.proc.poll() is None, f"Worker exited during load ({self.proc.returncode})")
            if self.listening.wait(1):
                break
        require(self.listening.is_set(), "Worker startup timeout")
        reply = call(self.port, "/v1/chat/completions", dict(model=MODEL, max_tokens=12, seed=29,
                     reasoning_effort="off", messages=[dict(role="user",content="只回复数字 42。")]))
        require(reply["choices"][0]["finish_reason"] in ("length", "stop") and self.warm.wait(5),
                "Synthetic warm-up or native timing handshake failed")
        self.live({})

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()  # EOF, drained by our worker between requests
            self.proc.wait()
            if self.reader:
                self.reader.join()
            self.proc.stdout.close()
            print("Worker shutdown:", self.proc.returncode, "clean" if self.stopped else "exited", flush=True)
        if self.scratch:
            self.scratch.cleanup()
