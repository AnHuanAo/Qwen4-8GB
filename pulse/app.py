"""Standalone entry point, bound to loopback only."""
import argparse
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment import ROOT, EXE, private_dir, require
import gateway
from gateway import Server, closing, live
from launcher import Worker, HOST, MODEL, DEFAULT_PORT, assets, call, worker_idle, check_binary, check_resources, worker_args
from extensa_guard import Guard
from stats import Stats, read_day, report


@contextmanager
def instance(folder):
    import msvcrt
    with (folder/"instance.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another candidate is already running") from exc
        yield


def stream_reply(port, payload):
    conn = http.client.HTTPConnection(HOST, port, timeout=120)
    answer = []
    usage = None
    done = False
    try:
        conn.request("POST", "/v1/chat/completions",
                     json.dumps(dict(payload, stream=True, stream_options={"include_usage": True})),
                     {"Content-Type":"application/json"})
        resp = conn.getresponse()
        require(resp.status == 200, "Stream rejected")
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            msg = json.loads(data)
            if msg.get("usage"):
                usage = msg["usage"]
            for choice in msg.get("choices", []):
                answer.append(choice.get("delta", {}).get("content") or "")
        require(done and usage and any(answer), "Incomplete SSE response")
        return "".join(answer), usage
    finally:
        conn.close()


def smoke(port):
    # Test the actual gateway, including token accounting. No DSH files are opened.
    require(call(port,"/health")["loaded"], "Readiness check failed")
    require(call(port,"/metrics")["session"]["complete"] == 0, "Warm-up entered statistics")
    content = "下面是重复的测试数据。请忽略这些数据，只回答末尾的问题。\n" + "蓝色标记，绿色标记，红色标记。\n"*400
    previous = cached = total = 0
    obj = dict(model=MODEL, reasoning_effort="off", seed=29, max_tokens=48, temperature=0,
               messages=[dict(role="user",content=content+"问题一，只输出数字 4251。")])
    for index in (1,2):
        if index == 1:
            result = call(port, "/v1/chat/completions", obj)
            usage = result["usage"]
            answer = result["choices"][0]["message"]["content"]
            require("4251" in answer, "Synthetic answer check failed")
            obj["messages"].extend([dict(role="assistant", content=answer),
                                    dict(role="user", content="从 1 到 120 按顺序列出所有数字，以逗号分隔。")])
            obj["max_tokens"] = 320
        else:
            answer, usage = stream_reply(port, obj)
            require(usage["completion_tokens"] >= 100, "Short streaming reply")
            require(usage["prompt_tokens_details"]["cached_tokens"] >= 4000, "Missing multi-turn reuse")
        cached += usage["prompt_tokens_details"]["cached_tokens"]
        total += usage["prompt_tokens"]
        for _ in range(60):
            snapshot = call(port, "/metrics")["session"]
            if snapshot["complete"] == index:
                break
            time.sleep(.05)
        require(snapshot["complete"] == index and snapshot["malformed"] == 0, "Missing engine sample")
        row = snapshot["groups"]["all"]
        require(row["decode"]["tokens"]-previous == usage["completion_tokens"], "Usage mismatch")
        require(row["cached"] == cached and row["prompt"] == total, "Input usage mismatch")
        previous = row["decode"]["tokens"]
        require(row["prefill"]["tokens"] == row["prompt"]-row["cached"], "Cache accounting mismatch")
        print("GPU smoke", index, "prompt", usage["prompt_tokens"], "output", usage["completion_tokens"],
              "cumulative cache", row["cached"], flush=True)
    require(row["cached"] > 0 and row["prefill"]["ns"] and row["decode"]["ns"], "No reuse or native duration")
    print("PASS native engine timings", json.dumps(row), flush=True)


def serve(args, folder, sha):
    guard = Guard(folder, MODEL)
    stats = Stats(folder, sha)
    signal.signal(signal.SIGINT, lambda *_: closing.set())
    signal.signal(signal.SIGBREAK, lambda *_: closing.set())
    with Server(0 if args.smoke else args.port, guard, stats) as server:
        def boot():
            require(check_binary() == sha, "The candidate changed on disk")
            server.worker = Worker(not args.no_npu, stats, live, guard)
            server.worker.start()
        try:
            boot()
            if closing.is_set():
                return
            server.server_activate()
            print(f"Ready: http://{HOST}:{server.server_port}/   DSH: http://{HOST}:{server.server_port}/v1",
                  flush=True)
            if args.smoke:
                thread = threading.Thread(target=server.serve_forever, args=(.1,), daemon=True)
                thread.start()
                try:
                    smoke(server.server_port)
                    stats.flush(force=True)
                    require(report(read_day(stats.path)) == stats.snapshot()["today"],
                            "Current-day aggregate did not survive reload")
                    print("PASS temporary daily summary reload", flush=True)
                finally:
                    server.shutdown()
                    thread.join()
                return
            print("Ctrl+C drains active work and closes this candidate.", flush=True)
            if not args.no_browser:
                try:
                    os.startfile(f"http://{HOST}:{server.server_port}/")
                except OSError:
                    print("Open the loopback link above to see the dashboard.")
            while not closing.is_set():
                server.handle_request()
                stats.flush()
                if server.worker.proc.poll() is not None:
                    guard.pending.set()
                if guard.pending.is_set() and not gateway.active and not closing.is_set():
                    with gateway.operation:
                        require(guard.allow_restart(), "Worker recovery limit reached")
                        server.worker.close()
                        server.worker = None
                        if closing.wait(3):
                            break
                        boot()
                        guard.restarts += 1
                        guard.pending.clear()
        finally:
            closing.set()
            server.server_close()  # Join handler threads before asking the child to exit.
            if server.worker:
                server.worker.close()
            stats.flush(force=True)
            if guard.log:
                guard.log.close()
            if stats.disk_error:
                print("Warning: aggregate data could not be saved", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port",type=int,default=DEFAULT_PORT)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-npu", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--report",action="store_true")
    args = ap.parse_args()
    require(1024 <= args.port <= 65535, "Invalid loopback port")
    if args.report:
        for path in sorted((ROOT/"runtime").glob("engine-v1-*.json")):
            print(path.name, json.dumps(report(read_day(path))["groups"]["all"]))
        return
    worker_idle()
    if args.check:
        worker_args(args.port, not args.no_npu, "runtime/check")
        check_resources()
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind((HOST, args.port))
        print("OK: assets, ports and libraries. Candidate", check_binary())
        return
    with instance(private_dir("runtime")) as _:
        if not EXE.exists():
            subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT/"engine/build.py")], check=True)
        worker_idle()
        if args.smoke:
            def fingerprints():
                return {p: (p.stat().st_size, p.stat().st_mtime_ns)
                        for folder in assets() for p in folder.rglob("*") if p.is_file()}
            before = fingerprints()
            with tempfile.TemporaryDirectory(prefix="test-", dir=ROOT/"runtime") as tmp:
                serve(args, Path(tmp), check_binary())
                require((Path(tmp)/"experts.bin").is_file(), "Expert profile was not isolated")
            require(before == fingerprints(), "Model or draft directory changed during self-test")
            print("PASS isolated expert profile, unchanged model and draft file metadata")
        else:
            serve(args, ROOT/"runtime", check_binary())


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Start failed: {exc}")
