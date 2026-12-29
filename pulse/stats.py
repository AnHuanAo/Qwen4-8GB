"""Numeric-only engine phase telemetry. Timing input is private child stderr."""
from datetime import date
import json
from pathlib import Path
import re
import statistics
import tempfile
import threading
import time

LINE = re.compile(rb"\[q4-phase-v1\] (complete|cancelled|invalid|error)" + rb" ([0-9]{1,18})"*5)
BANDS = ("all", "lt64k", "64k_128k", "ge128k", "150000_190000", "new_ge4096")
PHASES = ("prefill", "decode")


def parse(line):
    m = LINE.fullmatch(line.rstrip(b"\r\n"))
    if not m:
        return None
    state = m[1].decode("ascii")
    prompt, cached, output, pf, dec = map(int, m.groups()[1:])
    if state == "complete" and not (0 <= cached <= prompt <= 262144 and
                                    output <= 49152 and prompt+output <= 262144):
        return None
    return state, prompt, cached, output, pf, dec


def bucket():
    def phase():
        return dict(samples=0, skipped=0, tokens=0, ns=0, peak_tps=0.0)
    return dict(replies=0, prompt=0, cached=0, prefill=phase(), decode=phase())


def empty():
    return dict(complete=0, cancelled=0, invalid=0, error=0, malformed=0,
                groups={key: bucket() for key in BANDS})


def accumulate(table, sample, rates=None):
    state, prompt, cached, out, pf, dec = sample
    table[state] += 1
    if state != "complete":
        return
    keys = ["all", "lt64k" if prompt < 65536 else "64k_128k" if prompt < 131072 else "ge128k"]
    if 150000 <= prompt <= 190000:
        keys.append("150000_190000")
    if prompt - cached >= 4096:
        keys.append("new_ge4096")
    for key in keys:
        row = table["groups"][key]
        row["replies"] += 1
        row["prompt"] += prompt
        row["cached"] += cached
        for phase, n, ns in (("prefill", prompt-cached, pf), ("decode", out, dec)):
            p = row[phase]
            if not n or not ns:
                p["skipped"] += 1
                continue
            speed = n*1e9/ns
            p["tokens"] += n
            p["ns"] += ns
            p["samples"] += 1
            p["peak_tps"] = max(p["peak_tps"], speed)
            if rates is not None:
                rates.setdefault((key, phase), []).append(speed)


def report(table, rates=None):
    doc = {**table, "groups": {}}
    for key, row in table["groups"].items():
        out = doc["groups"][key] = row.copy()
        for phase in PHASES:
            p = out[phase] = row[phase].copy()
            p["aggregate_tps"] = round(p["tokens"]*1e9/p["ns"], 2) if p["ns"] else None
            p["peak_tps"] = round(p["peak_tps"], 2) if p["samples"] else None
            if rates is not None:
                values = rates.get((key, phase))
                p["median_tps"] = round(statistics.median(values), 2) if values else None
    return doc


def read_day(path):
    if not path.exists():
        return empty()
    saved = json.loads(path.read_bytes())
    # Restore only the numeric schema. Never expose arbitrary data via /metrics.
    def restore(template, obj):
        for key, value in template.items():
            if isinstance(value, dict):
                restore(value, obj[key])
            elif key == "peak_tps" and obj[key] is None:
                template[key] = 0.0
            elif type(obj[key]) in (int, float) and 0 <= obj[key] < 1e25:
                template[key] = obj[key]
            else:
                raise ValueError("Invalid statistics counter")
        return template
    return restore(empty(), saved)


class Stats:
    def __init__(self, folder, sha):
        self.folder = folder
        self.sha = sha
        self.lock = threading.Lock()
        self.run = empty()
        self.rates = {}
        self.last = time.monotonic()
        self.pending = 0
        self.disk_error = False
        self.open_day(date.today())

    def open_day(self, day):
        self.day = day
        self.path = self.folder / f"engine-v1-{day}-{self.sha[:16]}.json" if self.folder else None
        self.today = read_day(self.path) if self.path else empty()

    def record(self, line):
        sample = parse(line)
        with self.lock:
            self.rotate()
            if sample is None:
                self.run["malformed"] += 1
                self.today["malformed"] += 1
            else:
                accumulate(self.run, sample, self.rates)
                accumulate(self.today, sample)
            self.pending += 1

    def rotate(self):
        now = date.today()
        if now != self.day:
            self.save()
            if not self.pending or self.path is None:
                self.open_day(now)

    def save(self):
        if not self.path or not self.pending:
            return
        try:
            with tempfile.NamedTemporaryFile("w", dir=self.folder, delete=False, encoding="utf8") as f:
                json.dump(report(self.today), f, separators=(",", ":"), allow_nan=False)
            Path(f.name).replace(self.path)
            self.last = time.monotonic()
            self.pending = 0
            self.disk_error = False
        except OSError:
            self.disk_error = True

    def flush(self, force=False):
        with self.lock:
            self.rotate()
            if force or self.pending >= 32 or time.monotonic()-self.last >= 60:
                self.save()

    def snapshot(self):
        with self.lock:
            self.rotate()
            return dict(schema=1, engine_sha256=self.sha, date=str(self.day),
                        session=report(self.run, self.rates), today=report(self.today),
                        save_failed=self.disk_error)
