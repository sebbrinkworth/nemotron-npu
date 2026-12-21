#!/usr/bin/env python3
"""auto_exp.py — standalone pi-autoresearch-compatible hillclimbing harness.

Implements the `.auto/` protocol used by davebcn87/pi-autoresearch without
requiring pi's own LLM loop, so swarm agents (or humans) can drive experiments
with a shell command:

  .auto/bench.sh   -> prints `METRIC name=value` (and optional `TIMING ...`)
  .auto/checks.sh  -> correctness gate (runs after a passing benchmark)
  .auto/log.jsonl  -> append-only ledger (config header + one record per attempt)
  .auto/config.json-> objectives, constraints, containment / NPU lock settings
  .auto/dashboard.html -> self-contained hillclimb dashboard

Every attempt runs under `flock <npu lock>` and (by default) a transient
systemd --user scope with cgroup memory caps. Keeps are auto-committed (pure
code, `.auto/` is git-excluded); non-keeps are saved as a patch + git ref and
the working tree is reverted to the last kept code.

Zero third-party dependencies (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VERSION = "1.0.0"
AUTO_DIR = ".auto"
ATTEMPTS_DIR = "attempts"
DEFAULT_NPU_LOCK = "/tmp/nemotron-npu.lock"

# Containment profiles for bounded NPU runs;
# ram16g leaves room for a RAM-resident 16 GB model (MemoryHigh=20G, MemoryMax=23G).
RAM_PROFILES: dict[str, dict[str, str]] = {
    "default": {"memoryHigh": "8G", "memoryMax": "10G"},
    "ram16g": {"memoryHigh": "20G", "memoryMax": "23G"},
}
RAM_PROFILE_ALIASES = {
    "default": "default",
    "npu": "default",
    "ram16g": "ram16g",
    "ram-16g": "ram16g",
    "ram-resident-16g": "ram16g",
    "16g": "ram16g",
}

METRIC_RE = re.compile(r"^METRIC\s+([A-Za-z0-9_.\u00b5]+)=(\S+)\s*$")
TIMING_RE = re.compile(r"^TIMING\s+(start|end)\s+([A-Za-z0-9_.:/-]{1,80})(?:\s+(\d+(?:\.\d+)?))?\s*$")
CONSTRAINT_RE = re.compile(r"^\s*([A-Za-z0-9_.\u00b5]+)\s*(>=|<=|==|!=|>|<)\s*(-?\d+(?:\.\d+)?)\s*$")
RESERVED_TIMING_NAMES = {"experiment", "experiment_run", "run_experiment", "checks", "agent/other"}

GIT_EXCLUDES = [":(exclude).auto", ":(exclude).auto/**"]
GIT_ID = ["-c", "user.name=auto-exp", "-c", "user.email=auto-exp@localhost"]

DEFAULT_SAMPLE_CONFIG: dict[str, Any] = {
    "name": "Inkling-2-Mini NPU autoresearch",
    "metricName": "tok_s",
    "metricUnit": "tok/s",
    "direction": "higher",
    "objectives": [],
    "selectionStrategy": "geomean",
    "minDeltaPercent": 0.0,
    "maxRegressionPercent": None,
    "secondaryMetrics": ["eff_bw_gbs", "host_cpu_cores", "cos_sim", "peak_rss_mb", "swap_bytes"],
    "constraints": ["cos_sim >= 0.999", "peak_rss_mb <= 22000", "swap_bytes == 0"],
    "maxIterations": None,
    "experimentTimeoutSeconds": 600,
    "checksTimeoutSeconds": 300,
    "maxLogOutputChars": 16000,
    "npuLock": DEFAULT_NPU_LOCK,
    "containment": {
        "enabled": True,
        "profile": "default",
        "memoryHigh": "8G",
        "memoryMax": "10G",
        "memorySwapMax": "0",
        "ioWeight": 20,
        "cpuWeight": None,
        "extraProperties": [],
    },
}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def now_ms() -> int:
    return int(time.time() * 1000)


def iso_utc(ts_ms: int | None = None) -> str:
    ts = (ts_ms if ts_ms is not None else now_ms()) / 1000.0
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def auto_dir(workdir: Path) -> Path:
    return workdir / AUTO_DIR


def ensure_auto_layout(workdir: Path) -> None:
    d = auto_dir(workdir)
    (d / ATTEMPTS_DIR).mkdir(parents=True, exist_ok=True)


def format_duration(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "—"
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        return f"{total // 60}m {total % 60}s"
    return f"{total // 3600}h {(total // 60) % 60}m {total % 60}s"


def run_cmd(
    cmd: list[str],
    cwd: Path,
    *,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
    log_file: Path | None = None,
) -> dict[str, Any]:
    """Run a command, capture combined stdout+stderr, optionally tee to a log."""
    started = time.monotonic()
    timed_out = False
    output = ""
    returncode = 0
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
            env=full_env,
        )
        output = proc.stdout or ""
        returncode = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        raw = exc.stdout or ""
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        output = raw + f"\n[auto_exp] TIMEOUT after {timeout}s\n"
        returncode = 124
    except FileNotFoundError as exc:
        output = f"[auto_exp] command not found: {exc}\n"
        returncode = 127
    duration = time.monotonic() - started
    if log_file is not None:
        try:
            with open(log_file, "a", encoding="utf-8") as fh:
                fh.write(output)
        except OSError:
            pass
    return {"returncode": returncode, "timed_out": timed_out, "output": output, "duration": duration}


def git(workdir: Path, *args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(
        ["git", "-C", str(workdir), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    if check and res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed (exit {res.returncode}): {(res.stderr or res.stdout).strip()[:300]}")
    return res


# ---------------------------------------------------------------------------
# Config + protocol parsing
# ---------------------------------------------------------------------------

def normalize_profile(name: str | None) -> str:
    key = (name or "default").strip().lower()
    return RAM_PROFILE_ALIASES.get(key, key)


def normalize_containment(raw: dict[str, Any] | None, profile_default: str = "default") -> dict[str, Any]:
    raw = raw or {}
    profile = normalize_profile(raw.get("profile", profile_default))
    if profile not in RAM_PROFILES:
        raise ValueError(f"unknown RAM profile {profile!r}; choose from {sorted(RAM_PROFILES)}")
    base = RAM_PROFILES[profile]
    containment = {
        "enabled": bool(raw.get("enabled", True)),
        "profile": profile,
        "memoryHigh": str(raw.get("memoryHigh") or base["memoryHigh"]),
        "memoryMax": str(raw.get("memoryMax") or base["memoryMax"]),
        "memorySwapMax": str(raw.get("memorySwapMax", "0")),
        "ioWeight": raw.get("ioWeight", 20),
        "cpuWeight": raw.get("cpuWeight"),
        "extraProperties": list(raw.get("extraProperties") or []),
    }
    return containment


def normalize_objective(obj: dict[str, Any], default_direction: str = "lower") -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"objective must be an object, got {obj!r}")
    name = str(obj.get("name", "")).strip()
    if not name or not re.fullmatch(r"[A-Za-z0-9_.\u00b5]+", name):
        raise ValueError(f"invalid objective name: {name!r}")
    direction = obj.get("direction", default_direction)
    if direction not in ("lower", "higher"):
        raise ValueError(f"objective {name!r}: direction must be 'lower' or 'higher'")
    out: dict[str, Any] = {
        "name": name,
        "unit": str(obj.get("unit", "")),
        "direction": direction,
    }
    weight = obj.get("weight")
    if isinstance(weight, (int, float)) and math.isfinite(weight) and weight > 0:
        out["weight"] = float(weight)
    md = obj.get("min_delta_percent", obj.get("minDeltaPercent"))
    if isinstance(md, (int, float)) and math.isfinite(md) and md > 0:
        out["min_delta_percent"] = float(md)
    return out


def parse_objectives_arg(spec: str | None) -> list[dict[str, Any]]:
    """Accept JSON array or comma-separated name:direction[:weight[:min_delta]]."""
    if not spec:
        return []
    text = spec.strip()
    if not text:
        return []
    if text.startswith("["):
        raw = json.loads(text)
        if not isinstance(raw, list):
            raise ValueError("--objectives JSON must be an array")
        return [normalize_objective(o) for o in raw]
    out = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        name = parts[0].strip()
        direction = parts[1].strip() if len(parts) > 1 and parts[1].strip() else "lower"
        obj: dict[str, Any] = {"name": name, "direction": direction}
        if len(parts) > 2 and parts[2].strip():
            obj["weight"] = float(parts[2])
        if len(parts) > 3 and parts[3].strip():
            obj["min_delta_percent"] = float(parts[3])
        out.append(normalize_objective(obj))
    return out


def parse_constraint(text: str) -> tuple[str, str, float]:
    m = CONSTRAINT_RE.match(text or "")
    if not m:
        raise ValueError(f"invalid constraint {text!r}; expected e.g. 'cos_sim >= 0.999'")
    return m.group(1), m.group(2), float(m.group(3))


def check_constraints(constraints: list[str], metrics: dict[str, float]) -> list[str]:
    violations: list[str] = []
    for text in constraints:
        name, op, threshold = parse_constraint(text)
        if name not in metrics or not math.isfinite(metrics[name]):
            violations.append(f"{text} (missing metric {name})")
            continue
        val = metrics[name]
        ok = {
            ">=": val >= threshold,
            "<=": val <= threshold,
            ">": val > threshold,
            "<": val < threshold,
            "==": val == threshold,
            "!=": val != threshold,
        }[op]
        if not ok:
            violations.append(f"{text} (got {val:g})")
    return violations


def load_config(workdir: Path) -> dict[str, Any]:
    path = auto_dir(workdir) / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"no config found at {path}; run 'auto_exp.py init' first")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    # Accept common aliases from pi-autoresearch / hand-edited configs.
    if "metricName" not in cfg and "metric_name" in cfg:
        cfg["metricName"] = cfg["metric_name"]
    if "metricUnit" not in cfg and "metric_unit" in cfg:
        cfg["metricUnit"] = cfg["metric_unit"]
    if "direction" not in cfg and "bestDirection" in cfg:
        cfg["direction"] = cfg["bestDirection"]
    if "minDeltaPercent" not in cfg and "min_delta_percent" in cfg:
        cfg["minDeltaPercent"] = cfg["min_delta_percent"]
    for key, val in DEFAULT_SAMPLE_CONFIG.items():
        cfg.setdefault(key, json.loads(json.dumps(val)))
    cfg["containment"] = normalize_containment(cfg.get("containment"))
    cfg["objectives"] = [normalize_objective(o) for o in (cfg.get("objectives") or [])]
    if cfg["direction"] not in ("lower", "higher"):
        raise ValueError("config.direction must be 'lower' or 'higher'")
    if not cfg.get("metricName") and cfg["objectives"]:
        cfg["metricName"] = cfg["objectives"][0]["name"]
    if not cfg.get("metricName"):
        raise ValueError("config.metricName is required when objectives are empty")
    for c in cfg.get("constraints") or []:
        parse_constraint(c)
    if cfg.get("maxIterations") is not None:
        cfg["maxIterations"] = int(cfg["maxIterations"])
    return cfg


def save_config(workdir: Path, cfg: dict[str, Any]) -> None:
    ensure_auto_layout(workdir)
    path = auto_dir(workdir) / "config.json"
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def parse_metrics(output: str) -> dict[str, float]:
    """Parse `METRIC name=value` lines (last duplicate wins). Non-numeric ignored."""
    metrics: dict[str, float] = {}
    for line in output.splitlines():
        m = METRIC_RE.match(line.strip())
        if not m:
            continue
        name = m.group(1)
        if name in ("__proto__", "constructor", "prototype"):
            continue
        try:
            val = float(m.group(2))
        except ValueError:
            continue
        if math.isfinite(val):
            metrics[name] = val
    return metrics


def parse_timing(output: str, span_start_ms: int, span_end_ms: int) -> list[dict[str, Any]]:
    """Parse TIMING start/end lines into pi-style spans."""
    spans: list[dict[str, Any]] = []
    open_starts: dict[str, list[int]] = {}
    last_ts = span_start_ms
    for line in output.splitlines():
        m = TIMING_RE.match(line.strip())
        if not m:
            continue
        event, name, raw_ts = m.group(1), m.group(2), m.group(3)
        if name in RESERVED_TIMING_NAMES:
            continue
        ts = int(float(raw_ts)) if raw_ts is not None else last_ts
        ts = max(span_start_ms, min(span_end_ms, ts))
        last_ts = max(last_ts, ts)
        if event == "start":
            open_starts.setdefault(name, []).append(ts)
        else:
            stack = open_starts.get(name) or []
            if not stack:
                continue
            start = stack.pop()
            if ts < start:
                ts = start
            spans.append({"name": name, "startedAt": start, "endedAt": ts, "source": "custom"})
    return spans


# ---------------------------------------------------------------------------
# Objectives / Pareto / geomean engine (ported from pi-autoresearch/pareto.ts)
# ---------------------------------------------------------------------------

def has_valid_objectives(values: dict[str, float], objectives: list[dict[str, Any]]) -> bool:
    for obj in objectives:
        v = values.get(obj["name"])
        if v is None or not math.isfinite(v):
            return False
        if obj["direction"] == "higher" and v <= 0:
            return False
        if obj["direction"] == "lower" and v < 0:
            return False
    return True


def compute_geomean_score(
    candidate: dict[str, float],
    baseline: dict[str, float],
    objectives: list[dict[str, Any]],
    max_regression_percent: float | None = None,
) -> dict[str, Any] | None:
    if not has_valid_objectives(candidate, objectives) or not has_valid_objectives(baseline, objectives):
        return None
    weight_sum = 0.0
    log_sum = 0.0
    per_gain: dict[str, float] = {}
    per_raw: dict[str, float] = {}
    violated: list[dict[str, Any]] = []
    for obj in objectives:
        name = obj["name"]
        vc = candidate[name]
        vb = baseline[name]
        if vc <= 0 or vb <= 0:
            return None
        weight = float(obj.get("weight", 1.0) or 1.0)
        ratio = vc / vb if obj["direction"] == "higher" else vb / vc
        weight_sum += weight
        log_sum += weight * math.log(ratio)
        raw_pct = ((vc - vb) / abs(vb)) * 100.0
        gain_pct = (ratio - 1.0) * 100.0
        per_raw[name] = raw_pct
        per_gain[name] = gain_pct
        if max_regression_percent is not None and max_regression_percent > 0:
            regression_pct = (1.0 - ratio) * 100.0
            if regression_pct > max_regression_percent:
                violated.append({"name": name, "regressionPct": regression_pct})
    if weight_sum <= 0:
        return None
    ratio = math.exp(log_sum / weight_sum)
    return {
        "ratio": ratio,
        "deltaPct": (ratio - 1.0) * 100.0,
        "perObjectiveGainPct": per_gain,
        "perObjectiveRawPct": per_raw,
        "violatedFloors": violated,
    }


def find_geomean_best(
    candidates: list[dict[str, Any]],
    objectives: list[dict[str, Any]],
    max_regression_percent: float | None = None,
) -> dict[str, Any] | None:
    baseline = next((c for c in candidates if has_valid_objectives(c["values"], objectives)), None)
    if not baseline:
        return None
    best = baseline
    best_score = compute_geomean_score(baseline["values"], baseline["values"], objectives, max_regression_percent)
    if not best_score:
        return None
    for c in candidates:
        score = compute_geomean_score(c["values"], baseline["values"], objectives, max_regression_percent)
        if not score or score["violatedFloors"]:
            continue
        if score["ratio"] > best_score["ratio"]:
            best = c
            best_score = score
    return {"baseline": baseline, "best": best, "score": best_score}


def compute_geomean_min_delta_percent(objectives: list[dict[str, Any]]) -> float:
    weight_sum = sum(float(o.get("weight", 1.0) or 1.0) for o in objectives)
    if weight_sum <= 0:
        return 0.0
    variance = 0.0
    for obj in objectives:
        delta_pct = obj.get("min_delta_percent")
        if not isinstance(delta_pct, (int, float)) or delta_pct <= 0:
            continue
        w = float(obj.get("weight", 1.0) or 1.0)
        term = (w / weight_sum) * math.log(1.0 + delta_pct / 100.0)
        variance += term * term
    if variance <= 0:
        return 0.0
    return (math.exp(math.sqrt(variance)) - 1.0) * 100.0


def classify_geomean_candidate(
    values: dict[str, float],
    existing_kept: list[dict[str, Any]],
    objectives: list[dict[str, Any]],
    max_regression_percent: float | None = None,
    keep_on_tie: bool = False,
) -> dict[str, Any]:
    if not has_valid_objectives(values, objectives):
        return {"status": "discard", "reason": "invalid or zero objective value", "score": None}
    best_so_far = find_geomean_best(existing_kept, objectives, max_regression_percent)
    if not best_so_far:
        self_score = compute_geomean_score(values, values, objectives, None)
        return {"status": "keep", "reason": "baseline", "score": self_score}
    score = compute_geomean_score(values, best_so_far["baseline"]["values"], objectives, max_regression_percent)
    if not score:
        return {"status": "discard", "reason": "invalid objective ratio", "score": None}
    if score["violatedFloors"]:
        desc = ", ".join(f"{f['name']} (-{f['regressionPct']:.1f}%)" for f in score["violatedFloors"])
        return {"status": "discard", "reason": f"exceeded max regression floor: {desc}", "score": score}
    improvement_pct = ((score["ratio"] / best_so_far["score"]["ratio"]) - 1.0) * 100.0
    min_delta = compute_geomean_min_delta_percent(objectives)
    if score["ratio"] > best_so_far["score"]["ratio"] and (min_delta <= 0 or improvement_pct >= min_delta):
        return {"status": "keep", "reason": f"geo-mean +{improvement_pct:.2f}%", "score": score}
    if keep_on_tie and abs(improvement_pct) < 1e-6:
        return {"status": "keep", "reason": "geo-mean tied best (keep_on_tie)", "score": score}
    if improvement_pct > 0:
        reason = f"geo-mean gain +{improvement_pct:.2f}% below effective min_delta_percent ({min_delta:.2f}%)"
    elif abs(improvement_pct) < 1e-6:
        reason = f"geo-mean tied best ({best_so_far['score']['deltaPct']:+.1f}%)"
    else:
        reason = (
            f"geo-mean {score['deltaPct']:+.1f}% did not beat best "
            f"({best_so_far['score']['deltaPct']:+.1f}%)"
        )
    return {"status": "discard", "reason": reason, "score": score}


def pareto_dominates(a: dict[str, float], b: dict[str, float], objectives: list[dict[str, Any]]) -> bool:
    strictly_better_one = False
    for obj in objectives:
        name = obj["name"]
        va, vb = a.get(name), b.get(name)
        if va is None or vb is None or not (math.isfinite(va) and math.isfinite(vb)):
            return False
        if obj["direction"] == "higher":
            if va < vb:
                return False
            if va > vb:
                strictly_better_one = True
        else:
            if va > vb:
                return False
            if va < vb:
                strictly_better_one = True
    return strictly_better_one


def is_exact_tie(a: dict[str, float], b: dict[str, float], objectives: list[dict[str, Any]]) -> bool:
    return all(a.get(o["name"]) == b.get(o["name"]) for o in objectives)


def clears_noise_margin(
    candidate: dict[str, float], existing: dict[str, float], objectives: list[dict[str, Any]]
) -> bool:
    for obj in objectives:
        name = obj["name"]
        vc, ve = candidate.get(name), existing.get(name)
        if vc is None or ve is None or not (math.isfinite(vc) and math.isfinite(ve)):
            continue
        better = vc > ve if obj["direction"] == "higher" else vc < ve
        if not better:
            continue
        min_pct = obj.get("min_delta_percent") or 0
        if min_pct <= 0 or ve == 0:
            return True
        rel_pct = (abs(vc - ve) / abs(ve)) * 100.0
        if rel_pct >= min_pct:
            return True
    return False


def classify_pareto_candidate(
    values: dict[str, float],
    frontier: list[dict[str, Any]],
    objectives: list[dict[str, Any]],
    keep_on_tie: bool = False,
) -> dict[str, Any]:
    if not has_valid_objectives(values, objectives):
        return {"status": "discard", "reason": "invalid or zero objective value", "dominatedRuns": [], "isTie": False}
    dominated_by = [e["run"] for e in frontier if pareto_dominates(e["values"], values, objectives)]
    if dominated_by:
        runs = ", ".join(f"#{n}" for n in dominated_by)
        return {
            "status": "discard",
            "reason": f"dominated by frontier run(s) {runs}",
            "dominatedRuns": [],
            "dominatedBy": dominated_by,
            "isTie": False,
        }
    if not keep_on_tie:
        tied = [e for e in frontier if is_exact_tie(e["values"], values, objectives)]
        if tied:
            runs = ", ".join(f"#{t['run']}" for t in tied)
            return {
                "status": "discard",
                "reason": f"exact tie with frontier run(s) {runs} (pass --keep-on-tie to keep)",
                "dominatedRuns": [],
                "dominatedBy": [t["run"] for t in tied],
                "isTie": True,
            }
        has_noise_margin = any((o.get("min_delta_percent") or 0) > 0 for o in objectives)
        if has_noise_margin and frontier:
            within = [e for e in frontier if not clears_noise_margin(values, e["values"], objectives)]
            if within:
                runs = ", ".join(f"#{w['run']}" for w in within)
                return {
                    "status": "discard",
                    "reason": f"within min_delta_percent noise margin of frontier run(s) {runs}",
                    "dominatedRuns": [],
                    "dominatedBy": [w["run"] for w in within],
                    "isTie": True,
                }
    dominated_runs = [e["run"] for e in frontier if pareto_dominates(values, e["values"], objectives)]
    return {
        "status": "keep",
        "reason": "pareto frontier" if frontier else "baseline frontier",
        "dominatedRuns": dominated_runs,
        "isTie": False,
    }


def compute_pareto_frontier(
    candidates: list[dict[str, Any]], objectives: list[dict[str, Any]]
) -> dict[str, Any]:
    frontier: list[dict[str, Any]] = []
    for cand in candidates:
        if not has_valid_objectives(cand["values"], objectives):
            continue
        verdict = classify_pareto_candidate(cand["values"], frontier, objectives, False)
        if verdict["status"] == "keep":
            pruned = set(verdict.get("dominatedRuns", []))
            frontier = [f for f in frontier if f["run"] not in pruned]
            frontier.append(cand)
    champions: dict[str, dict[str, Any]] = {}
    for obj in objectives:
        best = None
        for pt in frontier:
            v = pt["values"].get(obj["name"])
            if best is None:
                best = pt
            else:
                bv = best["values"].get(obj["name"])
                if v is not None and bv is not None:
                    if (obj["direction"] == "higher" and v > bv) or (obj["direction"] == "lower" and v < bv):
                        best = pt
        if best:
            champions[obj["name"]] = best
    return {"frontier": frontier, "champions": champions}


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------

def log_path(workdir: Path) -> Path:
    return auto_dir(workdir) / "log.jsonl"


def load_log_entries(workdir: Path) -> list[dict[str, Any]]:
    path = log_path(workdir)
    if not path.exists():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            entries.append(obj)
    return entries


def load_runs(workdir: Path) -> list[dict[str, Any]]:
    return [e for e in load_log_entries(workdir) if isinstance(e.get("run"), int)]


def append_log(workdir: Path, entry: dict[str, Any]) -> None:
    path = log_path(workdir)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, separators=(",", ":"), ensure_ascii=False) + "\n")


def config_entry_from(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "config",
        "timestamp": now_ms(),
        "name": cfg.get("name"),
        "metricName": cfg.get("metricName"),
        "metricUnit": cfg.get("metricUnit", ""),
        "bestDirection": cfg.get("direction", "lower"),
        "direction": cfg.get("direction", "lower"),
        "objectives": cfg.get("objectives") or [],
        "selectionStrategy": cfg.get("selectionStrategy", "geomean"),
        "minDeltaPercent": cfg.get("minDeltaPercent", 0.0),
        "maxRegressionPercent": cfg.get("maxRegressionPercent"),
        "experimentTimeGoalSeconds": cfg.get("experimentTimeoutSeconds", 300),
        "constraints": cfg.get("constraints") or [],
    }


def run_values(run: dict[str, Any], cfg: dict[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    for k, v in (run.get("metrics") or {}).items():
        if isinstance(v, (int, float)) and math.isfinite(v):
            values[k] = float(v)
    primary = run.get("metricName") or cfg.get("metricName")
    if primary and isinstance(run.get("metric"), (int, float)) and math.isfinite(run["metric"]):
        values.setdefault(primary, float(run["metric"]))
    return values


def candidate_from_run(run: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "run": run["run"],
        "commit": run.get("commit", ""),
        "description": run.get("description", ""),
        "values": run_values(run, cfg),
    }


def compute_confidence(runs: list[dict[str, Any]], cfg: dict[str, Any]) -> float | None:
    """MAD-based confidence of the best improvement vs session noise floor."""
    values = []
    for r in runs:
        if r.get("status") in ("keep", "discard", "checks_failed") and r.get("metric"):
            try:
                v = float(r["metric"])
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                values.append(v)
    if len(values) < 3:
        return None
    med = statistics.median(values)
    mad = statistics.median([abs(v - med) for v in values])
    if mad <= 0:
        return None
    kept = [float(r["metric"]) for r in runs if r.get("status") == "keep" and r.get("metric") is not None]
    if not kept:
        return None
    baseline = kept[0]
    if cfg.get("direction", "lower") == "lower":
        best = min(kept)
    else:
        best = max(kept)
    improvement = abs(best - baseline)
    return round(improvement / mad, 2)


def decide(
    values: dict[str, float],
    runs: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    keep_on_tie: bool = False,
) -> dict[str, Any]:
    """Return decision dict: status keep/discard, reason, extras."""
    kept_runs = [r for r in runs if r.get("status") == "keep"]
    objectives = cfg.get("objectives") or []
    if len(objectives) >= 2:
        kept_candidates = [candidate_from_run(r, cfg) for r in kept_runs]
        strategy = cfg.get("selectionStrategy") or "geomean"
        if strategy == "pareto":
            frontier = compute_pareto_frontier(kept_candidates, objectives)["frontier"]
            verdict = classify_pareto_candidate(values, frontier, objectives, keep_on_tie)
            return {
                "status": verdict["status"],
                "reason": verdict["reason"],
                "dominatedRuns": verdict.get("dominatedRuns", []),
                "isTie": verdict.get("isTie", False),
            }
        verdict = classify_geomean_candidate(
            values,
            kept_candidates,
            objectives,
            cfg.get("maxRegressionPercent"),
            keep_on_tie,
        )
        return {
            "status": verdict["status"],
            "reason": verdict["reason"],
            "score": verdict.get("score"),
            "dominatedRuns": [],
        }

    # Scalar mode
    name = cfg["metricName"]
    direction = cfg["direction"]
    value = values[name]
    min_delta = float(cfg.get("minDeltaPercent") or 0.0)
    best_run = None
    for r in kept_runs:
        vals = run_values(r, cfg)
        if name not in vals:
            continue
        if best_run is None:
            best_run = r
            continue
        best_val = run_values(best_run, cfg)[name]
        if (direction == "higher" and vals[name] > best_val) or (direction == "lower" and vals[name] < best_val):
            best_run = r
    if best_run is None:
        return {"status": "keep", "reason": "baseline", "dominatedRuns": []}
    best_val = run_values(best_run, cfg)[name]
    better = value > best_val if direction == "higher" else value < best_val
    delta_pct = ((value - best_val) / abs(best_val)) * 100.0 if best_val != 0 else 0.0
    if direction == "lower":
        delta_pct = -delta_pct
    if better:
        if min_delta <= 0 or delta_pct >= min_delta:
            return {"status": "keep", "reason": f"{name} {delta_pct:+.2f}% vs best #{best_run['run']}", "dominatedRuns": []}
        return {
            "status": "discard",
            "reason": f"{name} gain {delta_pct:+.2f}% below min_delta_percent ({min_delta:.2f}%)",
            "dominatedRuns": [],
        }
    if keep_on_tie and value == best_val:
        return {"status": "keep", "reason": f"{name} tied best #{best_run['run']} (keep_on_tie)", "dominatedRuns": []}
    return {
        "status": "discard",
        "reason": f"{name} {value:g} did not beat best {best_val:g} #{best_run['run']} ({delta_pct:+.2f}%)",
        "dominatedRuns": [],
    }


# ---------------------------------------------------------------------------
# Containment command construction
# ---------------------------------------------------------------------------

def build_wrapped_command(
    script_path: Path,
    cfg: dict[str, Any],
    *,
    run_no: int = 0,
    overrides: dict[str, Any] | None = None,
) -> list[str]:
    """flock <npu.lock> systemd-run --user --scope -p ... -- bash <script>."""
    overrides = overrides or {}
    containment = normalize_containment(cfg.get("containment"))
    if "containment_enabled" in overrides and overrides["containment_enabled"] is not None:
        containment["enabled"] = bool(overrides["containment_enabled"])
    if overrides.get("ram_profile"):
        prof = normalize_profile(overrides["ram_profile"])
        if prof not in RAM_PROFILES:
            raise ValueError(f"unknown RAM profile {prof!r}")
        containment["profile"] = prof
        containment["memoryHigh"] = RAM_PROFILES[prof]["memoryHigh"]
        containment["memoryMax"] = RAM_PROFILES[prof]["memoryMax"]
    if overrides.get("memory_high"):
        containment["memoryHigh"] = str(overrides["memory_high"])
    if overrides.get("memory_max"):
        containment["memoryMax"] = str(overrides["memory_max"])

    lock = overrides.get("npu_lock", cfg.get("npuLock"))
    if isinstance(lock, str) and not lock.strip():
        lock = None

    cmd: list[str] = []
    if lock:
        cmd += ["flock", str(lock)]
    if containment["enabled"]:
        cmd += ["systemd-run", "--user", "--scope", "--quiet"]
        props = [
            f"MemoryHigh={containment['memoryHigh']}",
            f"MemoryMax={containment['memoryMax']}",
            f"MemorySwapMax={containment['memorySwapMax']}",
            f"IOWeight={containment['ioWeight']}",
        ]
        if containment.get("cpuWeight") is not None:
            props.append(f"CPUWeight={containment['cpuWeight']}")
        props.extend(str(p) for p in containment.get("extraProperties") or [])
        for prop in props:
            cmd += ["-p", prop]
        cmd += ["--"]
    cmd += ["bash", str(script_path)]
    return cmd


# ---------------------------------------------------------------------------
# Git keep / discard semantics
# ---------------------------------------------------------------------------

def ensure_git_excluded(workdir: Path) -> None:
    exclude = workdir / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    text = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
    lines = [ln.strip() for ln in text.splitlines()]
    if ".auto/" not in lines and ".auto" not in lines:
        with open(exclude, "a", encoding="utf-8") as fh:
            if text and not text.endswith("\n"):
                fh.write("\n")
            fh.write("# autoresearch session files\n.auto/\n")


def ensure_git_repo(workdir: Path) -> None:
    """Init a repo scoped to workdir (never the parent) and ensure a HEAD commit."""
    if not (workdir / ".git").exists():
        res = subprocess.run(["git", "-C", str(workdir), "init", "-q"], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"git init failed: {res.stderr.strip()}")
    ensure_git_excluded(workdir)
    head = git(workdir, "rev-parse", "--verify", "HEAD")
    if head.returncode != 0:
        git(workdir, "add", "-A", "--", ".", *GIT_EXCLUDES)
        cached = git(workdir, "diff", "--cached", "--quiet")
        if cached.returncode == 0:
            git(workdir, *GIT_ID, "commit", "-q", "--allow-empty", "-m", "autoresearch: initial baseline", check=True)
        else:
            git(workdir, *GIT_ID, "commit", "-q", "-m", "autoresearch: initial baseline", check=True)


def commit_keep(workdir: Path, description: str, result_data: dict[str, Any]) -> dict[str, Any]:
    info: dict[str, Any] = {"committed": False, "sha": "", "message": ""}
    git(workdir, "add", "-A", "--", ".", *GIT_EXCLUDES)
    staged = git(workdir, "diff", "--cached", "--quiet")
    if staged.returncode == 0:
        info["message"] = "nothing to commit (code tree clean)"
    else:
        msg = f"{description}\n\nResult: {json.dumps(result_data, separators=(',', ':'), ensure_ascii=False)}"
        res = git(workdir, *GIT_ID, "commit", "-q", "-m", msg)
        if res.returncode == 0:
            info["committed"] = True
            info["message"] = "committed"
        else:
            info["message"] = f"commit failed: {(res.stderr or res.stdout).strip()[:300]}"
    sha = git(workdir, "rev-parse", "--short=7", "HEAD")
    info["sha"] = sha.stdout.strip() if sha.returncode == 0 else ""
    return info


def save_and_revert_attempt(
    workdir: Path, run_no: int, status: str, patch_path: Path
) -> dict[str, Any]:
    """Save uncommitted code as .auto/attempts/run-NNN.patch + git ref, revert tree."""
    info: dict[str, Any] = {"patch": "", "attemptRef": "", "sha": "", "reverted": False, "error": ""}
    git(workdir, "add", "-A", "--", ".", *GIT_EXCLUDES)
    staged_quiet = git(workdir, "diff", "--cached", "--quiet")
    patch_content = ""
    if staged_quiet.returncode != 0:
        diff = git(workdir, "diff", "--cached", "--binary", "--src-prefix=a/", "--dst-prefix=b/")
        patch_content = diff.stdout or ""
        tree = git(workdir, "write-tree")
        if tree.returncode == 0:
            commit = subprocess.run(
                [
                    "git", "-C", str(workdir), *GIT_ID, "commit-tree", tree.stdout.strip(),
                    "-p", "HEAD", "-m", f"autoresearch #{run_no} {status} (not kept)",
                ],
                capture_output=True, text=True,
            )
            if commit.returncode == 0 and commit.stdout.strip():
                sha = commit.stdout.strip()
                git(workdir, "update-ref", f"refs/autoresearch/attempts/{run_no}", sha)
                info["attemptRef"] = f"refs/autoresearch/attempts/{run_no}"
                info["sha"] = sha[:7]
    try:
        patch_path.parent.mkdir(parents=True, exist_ok=True)
        patch_path.write_text(patch_content, encoding="utf-8")
        info["patch"] = str(patch_path.relative_to(workdir))
    except OSError as exc:
        info["error"] = f"patch save failed: {exc}"
    # Revert index + worktree to last kept code; keep .auto and ignored build caches.
    reset = git(workdir, "reset", "-q", "--hard", "HEAD")
    if reset.returncode != 0:
        info["error"] = (info["error"] + "; " if info["error"] else "") + f"git reset failed: {reset.stderr.strip()[:200]}"
    clean = git(workdir, "clean", "-fdq", "-e", ".auto", "-e", ".auto/**")
    if clean.returncode != 0:
        info["error"] = (info["error"] + "; " if info["error"] else "") + f"git clean failed: {clean.stderr.strip()[:200]}"
    info["reverted"] = reset.returncode == 0 and clean.returncode == 0
    return info


def pareto_branch_ops(workdir: Path, run_no: int, dominated_runs: list[int]) -> dict[str, Any]:
    info: dict[str, Any] = {"branch": "", "pruned": []}
    branch = f"autoresearch/frontier/run-{run_no}"
    res = git(workdir, "branch", "-f", branch, "HEAD")
    if res.returncode == 0:
        info["branch"] = branch
    for n in dominated_runs:
        old = f"autoresearch/frontier/run-{n}"
        if git(workdir, "branch", "-D", old).returncode == 0:
            info["pruned"].append(n)
    return info


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

def render_dashboard_html(workdir: Path, cfg: dict[str, Any], runs: list[dict[str, Any]]) -> str:
    payload = {
        "config": cfg,
        "runs": runs,
        "generatedAt": iso_utc(),
    }
    data_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    data_json = data_json.replace("</", "<\\/")
    title = (cfg.get("name") or "Autoresearch") + " — dashboard"
    html = DASHBOARD_TEMPLATE.replace("__TITLE__", escape_html(title)).replace("__DATA__", data_json)
    return html


def escape_html(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_dashboard(workdir: Path, cfg: dict[str, Any], runs: list[dict[str, Any]]) -> Path:
    ensure_auto_layout(workdir)
    path = auto_dir(workdir) / "dashboard.html"
    path.write_text(render_dashboard_html(workdir, cfg, runs), encoding="utf-8")
    return path


def build_status(workdir: Path, cfg: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    objectives = cfg.get("objectives") or []
    status_counts: dict[str, int] = {"keep": 0, "discard": 0, "crash": 0, "checks_failed": 0}
    for r in runs:
        st = r.get("status", "keep")
        status_counts[st] = status_counts.get(st, 0) + 1
    kept = [r for r in runs if r.get("status") == "keep"]
    baseline = kept[0] if kept else None
    best = None
    if kept:
        primary = cfg["metricName"]
        direction = cfg["direction"]
        best = kept[0]
        best_val = run_values(best, cfg).get(primary)
        for r in kept[1:]:
            v = run_values(r, cfg).get(primary)
            if v is None or best_val is None:
                continue
            if (direction == "higher" and v > best_val) or (direction == "lower" and v < best_val):
                best, best_val = r, v
    improvement_pct = None
    if baseline and best:
        bv = run_values(baseline, cfg).get(cfg["metricName"])
        cv = run_values(best, cfg).get(cfg["metricName"])
        if bv not in (None, 0) and cv is not None:
            raw = (cv - bv) / abs(bv) * 100.0
            improvement_pct = raw if cfg["direction"] == "higher" else -raw
    frontier_info = None
    if len(objectives) >= 2:
        cands = [candidate_from_run(r, cfg) for r in kept]
        pf = compute_pareto_frontier(cands, objectives)
        frontier_info = {
            "runs": [f["run"] for f in pf["frontier"]],
            "champions": {k: v["run"] for k, v in pf["champions"].items()},
        }
    return {
        "name": cfg.get("name"),
        "workdir": str(workdir),
        "metricName": cfg.get("metricName"),
        "metricUnit": cfg.get("metricUnit", ""),
        "direction": cfg.get("direction"),
        "objectives": objectives,
        "selectionStrategy": cfg.get("selectionStrategy"),
        "constraints": cfg.get("constraints") or [],
        "containment": cfg.get("containment"),
        "npuLock": cfg.get("npuLock"),
        "totalRuns": len(runs),
        "statusCounts": status_counts,
        "baseline": {
            "run": baseline["run"],
            "metric": baseline.get("metric"),
            "commit": baseline.get("commit", ""),
            "description": baseline.get("description", ""),
        } if baseline else None,
        "best": {
            "run": best["run"],
            "metric": best.get("metric"),
            "commit": best.get("commit", ""),
            "description": best.get("description", ""),
        } if best else None,
        "improvementPct": round(improvement_pct, 3) if improvement_pct is not None else None,
        "frontier": frontier_info,
        "lastRun": runs[-1] if runs else None,
        "maxIterations": cfg.get("maxIterations"),
    }


DASHBOARD_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__</title>
<style>
  :root {
    --bg:#0d1117; --panel:#161b22; --panel2:#1c232c; --text:#c9d1d9; --muted:#8b949e;
    --line:#30363d; --good:#3fb950; --bad:#f85149; --warn:#d29922; --accent:#58a6ff; --purple:#bc8cff;
  }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
  .page { max-width:1200px; margin:0 auto; padding:24px; }
  .header { display:flex; justify-content:space-between; align-items:flex-start; gap:16px; margin-bottom:16px; flex-wrap:wrap; }
  h1 { margin:0; font-size:22px; color:#fff; }
  .meta { margin-top:5px; color:var(--muted); font-size:13px; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; border:1px solid var(--line); }
  .cards { display:grid; gap:10px; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); margin-bottom:14px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:13px 14px; }
  .card-label { color:var(--muted); font-size:10px; text-transform:uppercase; letter-spacing:.07em; }
  .card-value { margin-top:7px; font-size:22px; font-weight:700; color:#fff; word-break:break-word; }
  .card-sub { margin-top:3px; color:var(--muted); font-size:12px; }
  .good { color:var(--good); } .bad { color:var(--bad); } .warn { color:var(--warn); } .accent { color:var(--accent); }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px; margin-bottom:14px; }
  .panel h2 { margin:0 0 10px; font-size:15px; color:#fff; }
  .sub { color:var(--muted); font-size:12px; margin:-4px 0 10px; }
  .chart-wrap svg { width:100%; height:auto; display:block; }
  .legend { display:flex; gap:14px; flex-wrap:wrap; margin-top:8px; font-size:12px; color:var(--muted); }
  .dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th { text-align:left; color:var(--muted); font-weight:600; font-size:11px; text-transform:uppercase; letter-spacing:.05em;
    padding:8px 8px; border-bottom:1px solid var(--line); white-space:nowrap; }
  td { padding:8px 8px; border-bottom:1px solid #21262d; vertical-align:top; }
  tr:last-child td { border-bottom:none; }
  .mono { font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12px; }
  .desc { max-width:420px; }
  .muted { color:var(--muted); }
  a { color:var(--accent); text-decoration:none; }
  a:hover { text-decoration:underline; }
  .empty { color:var(--muted); padding:24px 0; text-align:center; }
  .pill { display:inline-block; padding:2px 7px; border-radius:6px; font-size:11px; font-weight:600; }
  .pill.keep { background:rgba(63,185,80,.15); color:var(--good); }
  .pill.discard { background:rgba(139,148,158,.15); color:var(--muted); }
  .pill.crash { background:rgba(248,81,73,.15); color:var(--bad); }
  .pill.checks_failed { background:rgba(210,153,34,.15); color:var(--warn); }
  .toolbar { display:flex; gap:8px; align-items:center; margin-bottom:10px; flex-wrap:wrap; }
  .toolbar input { background:var(--bg); border:1px solid var(--line); color:var(--text); border-radius:7px; padding:6px 9px; font-size:13px; min-width:230px; }
  .overflow { overflow-x:auto; }
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div>
      <h1 id="title"></h1>
      <div class="meta" id="meta"></div>
    </div>
    <div class="meta" id="generated"></div>
  </div>
  <div class="cards" id="cards"></div>
  <div class="panel">
    <h2 id="chartTitle">Hillclimbing curve</h2>
    <div class="sub" id="chartSub"></div>
    <div class="chart-wrap" id="chart"></div>
    <div class="legend" id="legend"></div>
  </div>
  <div class="panel" id="paretoPanel" style="display:none">
    <h2>Pareto frontier</h2>
    <div class="sub" id="paretoSub"></div>
    <div class="chart-wrap" id="paretoChart"></div>
  </div>
  <div class="panel">
    <h2>Runs</h2>
    <div class="toolbar">
      <input id="filter" placeholder="Filter runs by description, status, metric..." />
      <span class="muted" id="runCount"></span>
    </div>
    <div class="overflow"><table>
      <thead><tr>
        <th>#</th><th>Status</th><th id="metricHead">Metric</th><th>Metrics</th><th>Commit</th><th>Time</th><th>Description</th>
      </tr></thead>
      <tbody id="rows"></tbody>
    </table></div>
  </div>
</div>
<script>
const DATA = __DATA__;
const cfg = DATA.config || {};
const runs = DATA.runs || [];
const objectives = cfg.objectives || [];
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmtNum = (v, unit) => {
  if (v == null || !Number.isFinite(Number(v))) return "—";
  const n = Number(v);
  const s = Math.abs(n) >= 1000 ? n.toLocaleString(undefined,{maximumFractionDigits:1}) : (Math.abs(n) >= 1 ? n.toFixed(3).replace(/\.?0+$/,"") : n.toPrecision(4).replace(/\.?0+$/,""));
  return unit ? s + " " + unit : s;
};
const primary = cfg.metricName || (objectives[0] && objectives[0].name) || "metric";
const direction = cfg.direction || (objectives[0] && objectives[0].direction) || "lower";
const unit = cfg.metricUnit || "";
const valOf = (r, name) => {
  const m = r.metrics || {};
  if (m[name] != null) return Number(m[name]);
  if (r.metricName === name) return Number(r.metric);
  if (name === primary && r.metric != null) return Number(r.metric);
  return null;
};
const kept = runs.filter(r => r.status === "keep");
const baselineRun = kept[0] || null;
const bestRun = (() => {
  if (!kept.length) return null;
  let best = kept[0], bv = valOf(best, primary);
  for (const r of kept.slice(1)) {
    const v = valOf(r, primary);
    if (v == null || bv == null) continue;
    if ((direction === "higher" && v > bv) || (direction === "lower" && v < bv)) { best = r; bv = v; }
  }
  return best;
})();
const improvementPct = (() => {
  if (!baselineRun || !bestRun) return null;
  const bv = valOf(baselineRun, primary), cv = valOf(bestRun, primary);
  if (bv == null || cv == null || bv === 0) return null;
  const raw = (cv - bv) / Math.abs(bv) * 100;
  return direction === "higher" ? raw : -raw;
})();

document.getElementById("title").textContent = (cfg.name || "Autoresearch") + " — dashboard";
document.getElementById("meta").textContent = `${runs.length} runs · optimize ${primary} (${direction} is better)${cfg.selectionStrategy && objectives.length >= 2 ? " · strategy: " + cfg.selectionStrategy : ""}`;
document.getElementById("generated").textContent = "generated " + DATA.generatedAt;

const counts = {keep:0, discard:0, crash:0, checks_failed:0};
runs.forEach(r => counts[r.status] = (counts[r.status] || 0) + 1);
const cards = [
  ["Baseline", baselineRun ? fmtNum(valOf(baselineRun, primary), unit) : "—", baselineRun ? `run #${baselineRun.run} · ${baselineRun.commit || "no commit"}` : "awaiting first keep"],
  ["Best", bestRun ? fmtNum(valOf(bestRun, primary), unit) : "—", bestRun ? `run #${bestRun.run} · ${bestRun.commit || "no commit"}` : "—"],
  ["Improvement", improvementPct == null ? "—" : `${improvementPct >= 0 ? "+" : ""}${improvementPct.toFixed(2)}%`, improvementPct == null ? "vs baseline" : (improvementPct >= 0 ? "over baseline" : "below baseline")],
  ["Runs", String(runs.length), `${counts.keep} kept · ${counts.discard} discarded`],
  ["Failures", `${counts.checks_failed} / ${counts.crash}`, "checks_failed / crash"],
  ["Constraints", String((cfg.constraints || []).length), (cfg.constraints || []).join(" · ") || "none"],
];
document.getElementById("cards").innerHTML = cards.map(([label, value, sub]) => `
  <div class="card"><div class="card-label">${esc(label)}</div><div class="card-value">${esc(value)}</div><div class="card-sub">${esc(sub)}</div></div>`).join("");

// --- Hillclimb chart ---
const chartEl = document.getElementById("chart");
document.getElementById("chartSub").textContent = `${esc(primary)} per attempt — solid step line shows best-of-keeps; dots show every attempt (${direction} is better).`;
(function drawHillclimb() {
  if (!runs.length) { chartEl.innerHTML = '<div class="empty">No runs yet. Run <span class="mono">auto_exp.py run --description "..."</span>.</div>'; return; }
  const W = 960, H = 330, P = {l:64, r:24, t:18, b:36};
  const pts = runs.map((r, i) => ({ r, i, v: valOf(r, primary) })).filter(p => p.v != null && Number.isFinite(p.v));
  if (!pts.length) { chartEl.innerHTML = '<div class="empty">No numeric metric values logged yet.</div>'; return; }
  const vals = pts.map(p => p.v);
  let minV = Math.min(...vals), maxV = Math.max(...vals);
  if (minV === maxV) { minV -= 1; maxV += 1; }
  const pad = (maxV - minV) * 0.08;
  minV -= pad; maxV += pad;
  const x = (idx) => P.l + (runs.length <= 1 ? (W - P.l - P.r) / 2 : (idx / (runs.length - 1)) * (W - P.l - P.r));
  const y = (v) => P.t + (1 - (v - minV) / (maxV - minV)) * (H - P.t - P.b);
  let grid = "";
  const ticks = 5;
  for (let t = 0; t <= ticks; t++) {
    const v = minV + (maxV - minV) * t / ticks;
    const yy = y(v);
    grid += `<line x1="${P.l}" y1="${yy}" x2="${W - P.r}" y2="${yy}" stroke="#21262d" stroke-width="1"/>`;
    grid += `<text x="${P.l - 8}" y="${yy + 4}" text-anchor="end" fill="#8b949e" font-size="11">${esc(fmtNum(v, ""))}</text>`;
  }
  // step line of best kept so far
  let bestSoFar = null;
  const stepPoints = [];
  runs.forEach((r, i) => {
    if (r.status === "keep") {
      const v = valOf(r, primary);
      if (v == null || !Number.isFinite(v)) return;
      if (bestSoFar == null || (direction === "higher" ? v > bestSoFar : v < bestSoFar)) bestSoFar = v;
    }
    if (bestSoFar != null) stepPoints.push([i, bestSoFar]);
  });
  let step = "";
  if (stepPoints.length) {
    let d = `M ${x(stepPoints[0][0])} ${y(stepPoints[0][1])}`;
    let lastX = stepPoints[0][0], lastY = stepPoints[0][1];
    for (let k = 1; k < stepPoints.length; k++) {
      const [ix, v] = stepPoints[k];
      d += ` H ${x(ix)} V ${y(v)}`;
      lastX = ix; lastY = v;
    }
    d += ` H ${x(runs.length - 1)}`;
    step = `<path d="${d}" fill="none" stroke="#3fb950" stroke-width="2" opacity="0.85"/>`;
  }
  const colorFor = (s) => s === "keep" ? "#3fb950" : s === "discard" ? "#8b949e" : s === "checks_failed" ? "#d29922" : "#f85149";
  let dots = "";
  pts.forEach(p => {
    const r = p.r;
    const cx = x(p.i), cy = y(p.v);
    const fill = colorFor(r.status);
    const tip = `#${r.run} ${r.status} · ${primary}=${p.v}${r.commit ? " · " + r.commit : ""}\n${r.description || ""}`;
    dots += `<circle cx="${cx}" cy="${cy}" r="${r.status === "keep" ? 4.5 : 3.5}" fill="${fill}" stroke="#0d1117" stroke-width="1.5"><title>${esc(tip)}</title></circle>`;
  });
  const xLabels = runs.filter((_, i) => runs.length <= 12 || i % Math.ceil(runs.length / 12) === 0 || i === runs.length - 1)
    .map(r => `<text x="${x(runs.indexOf(r))}" y="${H - 12}" text-anchor="middle" fill="#8b949e" font-size="11">#${esc(r.run)}</text>`).join("");
  chartEl.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="hillclimbing chart">${grid}
    <line x1="${P.l}" y1="${H - P.b}" x2="${W - P.r}" y2="${H - P.b}" stroke="#30363d"/>
    <line x1="${P.l}" y1="${P.t}" x2="${P.l}" y2="${H - P.b}" stroke="#30363d"/>
    ${step}${dots}${xLabels}</svg>`;
  document.getElementById("legend").innerHTML = `
    <span><span class="dot" style="background:#3fb950"></span>keep</span>
    <span><span class="dot" style="background:#8b949e"></span>discard</span>
    <span><span class="dot" style="background:#d29922"></span>checks_failed</span>
    <span><span class="dot" style="background:#f85149"></span>crash</span>
    <span>— best-so-far step line</span>`;
})();

// --- Pareto scatter (2+ objectives) ---
(function drawPareto() {
  if (objectives.length < 2) return;
  document.getElementById("paretoPanel").style.display = "block";
  const objs = objectives.slice(0, 2);
  const pts = runs.map(r => {
    const a = valOf(r, objs[0].name), b = valOf(r, objs[1].name);
    return (a != null && b != null && Number.isFinite(a) && Number.isFinite(b)) ? { r, a, b } : null;
  }).filter(Boolean);
  const panel = document.getElementById("paretoChart");
  if (!pts.length) { panel.innerHTML = '<div class="empty">No runs with both objective values.</div>'; return; }
  const keptPts = pts.filter(p => p.r.status === "keep");
  const front = [];
  const dom = (p, q) => {
    const ga = objs[0].direction === "higher" ? p.a >= q.a : p.a <= q.a;
    const gb = objs[1].direction === "higher" ? p.b >= q.b : p.b <= q.b;
    const sa = objs[0].direction === "higher" ? p.a > q.a : p.a < q.a;
    const sb = objs[1].direction === "higher" ? p.b > q.b : p.b < q.b;
    return ga && gb && (sa || sb);
  };
  for (const p of keptPts) {
    if (!front.some(f => dom(f, p))) {
      for (let i = front.length - 1; i >= 0; i--) if (dom(p, front[i])) front.splice(i, 1);
      front.push(p);
    }
  }
  const fronts = new Set(front.map(p => p.r.run));
  document.getElementById("paretoSub").textContent = `${objs[0].name} (${objs[0].direction} is better) vs ${objs[1].name} (${objs[1].direction} is better). Highlighted = frontier (${front.map(p => "#" + p.r.run).join(", ") || "none"}).`;
  const W = 960, H = 340, P = {l:64, r:24, t:18, b:42};
  const xs = pts.map(p => p.a), ys = pts.map(p => p.b);
  let xmin = Math.min(...xs), xmax = Math.max(...xs), ymin = Math.min(...ys), ymax = Math.max(...ys);
  if (xmin === xmax) { xmin -= 1; xmax += 1; }
  if (ymin === ymax) { ymin -= 1; ymax += 1; }
  const xp = (xmax - xmin) * 0.08, yp = (ymax - ymin) * 0.08;
  xmin -= xp; xmax += xp; ymin -= yp; ymax += yp;
  const sx = (v) => P.l + ((v - xmin) / (xmax - xmin)) * (W - P.l - P.r);
  const sy = (v) => P.t + (1 - (v - ymin) / (ymax - ymin)) * (H - P.t - P.b);
  let grid = "";
  for (let t = 0; t <= 4; t++) {
    const xv = xmin + (xmax - xmin) * t / 4, yv = ymin + (ymax - ymin) * t / 4;
    grid += `<line x1="${sx(xv)}" y1="${P.t}" x2="${sx(xv)}" y2="${H - P.b}" stroke="#21262d"/>`;
    grid += `<line x1="${P.l}" y1="${sy(yv)}" x2="${W - P.r}" y2="${sy(yv)}" stroke="#21262d"/>`;
    grid += `<text x="${sx(xv)}" y="${H - 16}" text-anchor="middle" fill="#8b949e" font-size="11">${esc(fmtNum(xv, ""))}</text>`;
    grid += `<text x="${P.l - 8}" y="${sy(yv) + 4}" text-anchor="end" fill="#8b949e" font-size="11">${esc(fmtNum(yv, ""))}</text>`;
  }
  let dots = "";
  pts.sort((p, q) => p.r.run - q.r.run).forEach(p => {
    const isF = fronts.has(p.r.run);
    const fill = p.r.status === "keep" ? (isF ? "#58a6ff" : "#3fb950") : p.r.status === "checks_failed" ? "#d29922" : p.r.status === "crash" ? "#f85149" : "#6e7681";
    const tip = `#${p.r.run} ${p.r.status}${isF ? " · frontier" : ""} · ${objs[0].name}=${p.a}, ${objs[1].name}=${p.b}\n${p.r.description || ""}`;
    dots += `<circle cx="${sx(p.a)}" cy="${sy(p.b)}" r="${isF ? 6 : 4}" fill="${fill}" stroke="${isF ? "#fff" : "#0d1117"}" stroke-width="1.4"><title>${esc(tip)}</title></circle>`;
  });
  panel.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="pareto scatter">${grid}
    <line x1="${P.l}" y1="${H - P.b}" x2="${W - P.r}" y2="${H - P.b}" stroke="#30363d"/>
    <line x1="${P.l}" y1="${P.t}" x2="${P.l}" y2="${H - P.b}" stroke="#30363d"/>
    <text x="${W / 2}" y="${H - 2}" text-anchor="middle" fill="#8b949e" font-size="12">${esc(objs[0].name)}</text>
    <text x="14" y="${H / 2}" text-anchor="middle" fill="#8b949e" font-size="12" transform="rotate(-90 14 ${H / 2})">${esc(objs[1].name)}</text>
    ${dots}</svg>`;
})();

// --- Table ---
document.getElementById("metricHead").textContent = primary + (unit ? " (" + unit + ")" : "");
const metricCols = [...new Set(runs.flatMap(r => Object.keys(r.metrics || {})))].filter(k => k !== primary);
function renderRows(q = "") {
  const term = q.trim().toLowerCase();
  const list = runs.filter(r => !term || JSON.stringify(r).toLowerCase().includes(term));
  document.getElementById("runCount").textContent = `${list.length} shown`;
  if (!list.length) {
    document.getElementById("rows").innerHTML = `<tr><td colspan="7" class="empty">No matching runs.</td></tr>`;
    return;
  }
  document.getElementById("rows").innerHTML = list.slice().reverse().map(r => {
    const metricTxt = fmtNum(valOf(r, primary), unit);
    const others = Object.entries(r.metrics || {}).filter(([k]) => k !== primary)
      .map(([k, v]) => `<span class="muted">${esc(k)}=</span>${esc(fmtNum(v, ""))}`).join(" · ");
    const timing = r.timing || {};
    const tTxt = [timing.runSeconds != null ? "run " + Number(timing.runSeconds).toFixed(1) + "s" : "",
                  timing.checksSeconds ? "checks " + Number(timing.checksSeconds).toFixed(1) + "s" : ""].filter(Boolean).join(" · ");
    const patch = r.patch ? ` · <a href="${esc(r.patch)}" title="attempt patch">patch</a>` : "";
    const reason = (r.asi && (r.asi.discard_reason || r.asi.rollback_reason)) ? `<div class="muted">${esc(r.asi.discard_reason || r.asi.rollback_reason)}</div>` : "";
    return `<tr>
      <td class="mono">#${esc(r.run)}</td>
      <td><span class="pill ${esc(r.status)}">${esc(r.status)}</span></td>
      <td class="mono">${esc(metricTxt)}</td>
      <td class="mono">${others}</td>
      <td class="mono">${esc(r.commit || "—")}</td>
      <td class="mono muted">${esc(tTxt || "—")}</td>
      <td class="desc">${esc(r.description || "")}${reason}${patch}</td>
    </tr>`;
  }).join("");
}
renderRows();
document.getElementById("filter").addEventListener("input", e => renderRows(e.target.value));
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Templates for init
# ---------------------------------------------------------------------------

def prompt_template(cfg: dict[str, Any]) -> str:
    objs = cfg.get("objectives") or []
    if objs:
        metric_lines = "\n".join(
            f"- **{o['name']}** ({o.get('unit') or 'unitless'}, {o['direction']} is better)"
            for o in objs
        )
        required = ", ".join(f"`METRIC {o['name']}=<number>`" for o in objs)
        metric_section = f"## Objectives (Pareto / multi-objective)\n{metric_lines}\n"
    else:
        metric_section = (
            f"## Primary Metric\n- **{cfg['metricName']}** ({cfg.get('metricUnit') or 'unitless'}, {cfg['direction']} is better)\n"
        )
        required = f"`METRIC {cfg['metricName']}=<number>`"
    constraints = "\n".join(f"- {c}" for c in (cfg.get("constraints") or [])) or "- none configured"
    secondary = ", ".join(cfg.get("secondaryMetrics") or []) or "none"
    return f"""# Autoresearch: {cfg.get('name', 'Inkling-2-Mini NPU')}

## Objective
Optimize the bare-metal Lunar Lake NPU `Inkling-2-Mini` inference harness. Every
attempt must be a principled, general improvement (no benchmark-specific shortcuts).

{metric_section}
## Secondary Monitors
{secondary}

## How to Run
`.auto/bench.sh` — must print `{required}` (plus secondary `METRIC name=value` lines).
`.auto/checks.sh` — correctness gate; a nonzero exit blocks `keep`.
Run every experiment through: `python3 tools/auto_exp.py run --description "..."`.

## Files in Scope
List files the swarm agent is allowed to modify here (kernels, graph compiler, tiling,
quantization, runtime scheduling, host/device sync, etc.).

## Off Limits
- Do NOT touch unrelated repositories outside this working tree.
- Do NOT bypass the NPU lock or cgroup containment.
- Do NOT weaken correctness checks or constraints to make a benchmark pass.

## Constraints
{constraints}

## Protocol
- `keep`: commit pure code; metric summary is in the commit message.
- `discard` / `crash` / `checks_failed`: attempt patch saved under `.auto/attempts/`, working tree reverted.
- Read `.auto/ideas.md` before proposing the next change; log dead ends there.
- `.auto/log.jsonl` is the append-only ledger; `.auto/dashboard.html` is regenerated after every run.

## What's Been Tried
- (empty — baseline run pending)
"""


def bench_template() -> str:
    return """#!/usr/bin/env bash
# Inkling-2-Mini bare-metal Lunar Lake NPU benchmark.
# PLACEHOLDER: replace the body below with the real benchmark.
# Contract:
#   - print `METRIC name=value` for every required metric
#   - print optional `TIMING start <span> <unix_ms>` / `TIMING end <span> <unix_ms>`
#   - exit nonzero on benchmark failure
set -euo pipefail

echo "auto_exp: .auto/bench.sh is still the init placeholder — implement the Inkling-2-Mini benchmark" >&2
exit 1

# Example shape:
# t0=$(date +%s%3N)
# echo "TIMING start bench $t0"
# <run the NPU workload>
# echo "TIMING end bench $(date +%s%3N)"
# echo "METRIC tok_s=0.0"
# echo "METRIC eff_bw_gbs=0.0"
# echo "METRIC host_cpu_cores=0.0"
# echo "METRIC cos_sim=0.0"
# echo "METRIC peak_rss_mb=0.0"
# echo "METRIC swap_bytes=0"
"""


def checks_template() -> str:
    return """#!/usr/bin/env bash
# Correctness gate for Inkling-2-Mini experiments.
# Nonzero exit => experiment status `checks_failed` (never kept, tree reverted).
set -euo pipefail

# TODO: replace with the real correctness suite (logit/cos_sim golden checks,
# tokenizer round-trip, kernel self-tests, no host fallback, etc.).
true
"""


def ideas_template() -> str:
    return """# Ideas & Dead Ends

Backlog of hypotheses to try, plus dead ends worth remembering.
Prune ideas once tried; keep one-line learnings with the run number.

## Backlog
- [ ] Establish baseline (run `.auto/bench.sh`, verify constraints)

## Dead Ends
- (none yet)
"""


# ---------------------------------------------------------------------------
# Core commands
# ---------------------------------------------------------------------------

def cmd_init(args: argparse.Namespace) -> int:
    workdir = Path(args.dir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    ensure_auto_layout(workdir)
    ensure_git_repo(workdir)

    objectives = parse_objectives_arg(args.objectives)
    profile = normalize_profile(args.ram_profile)
    if profile not in RAM_PROFILES:
        raise ValueError(f"unknown --ram-profile {args.ram_profile!r}; choose {sorted(RAM_PROFILES)}")
    containment = normalize_containment({
        "enabled": not args.no_containment,
        "profile": profile,
        "memoryHigh": args.mem_high or RAM_PROFILES[profile]["memoryHigh"],
        "memoryMax": args.mem_max or RAM_PROFILES[profile]["memoryMax"],
        "memorySwapMax": "0",
        "ioWeight": 20,
    })
    cfg = json.loads(json.dumps(DEFAULT_SAMPLE_CONFIG))
    cfg["name"] = args.name
    if args.metric:
        cfg["metricName"] = args.metric
    if args.unit is not None:
        cfg["metricUnit"] = args.unit
    if args.direction:
        cfg["direction"] = args.direction
    if objectives:
        cfg["objectives"] = objectives
        cfg["metricName"] = objectives[0]["name"]
        if not args.unit:
            cfg["metricUnit"] = objectives[0].get("unit", "")
    if args.strategy:
        cfg["selectionStrategy"] = args.strategy
    if args.min_delta is not None:
        cfg["minDeltaPercent"] = args.min_delta
    if args.max_regression is not None:
        cfg["maxRegressionPercent"] = args.max_regression
    if args.constraint is not None:
        for c in args.constraint:
            parse_constraint(c)
        cfg["constraints"] = list(args.constraint)
    if args.max_iterations is not None:
        cfg["maxIterations"] = args.max_iterations
    if args.timeout is not None:
        cfg["experimentTimeoutSeconds"] = args.timeout
    if args.checks_timeout is not None:
        cfg["checksTimeoutSeconds"] = args.checks_timeout
    if args.npu_lock is not None:
        cfg["npuLock"] = args.npu_lock or None
    cfg["containment"] = containment
    if cfg["direction"] not in ("lower", "higher"):
        raise ValueError("--direction must be 'lower' or 'higher'")
    if cfg.get("selectionStrategy") not in ("geomean", "pareto"):
        raise ValueError("--strategy must be 'geomean' or 'pareto'")

    save_config(workdir, cfg)

    auto = auto_dir(workdir)
    files = {
        auto / "prompt.md": (prompt_template(cfg), False),
        auto / "bench.sh": (bench_template(), True),
        auto / "checks.sh": (checks_template(), True),
        auto / "ideas.md": (ideas_template(), False),
    }
    for path, (content, executable) in files.items():
        if path.exists() and not args.force:
            continue
        path.write_text(content, encoding="utf-8")
        if executable:
            path.chmod(0o755)

    logp = log_path(workdir)
    if args.reset_log or not logp.exists() or logp.stat().st_size == 0:
        with open(logp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(config_entry_from(cfg), separators=(",", ":")) + "\n")
    runs = load_runs(workdir)
    dash = write_dashboard(workdir, cfg, runs)
    print(f"initialized autoresearch workspace: {workdir}")
    print(f"  config:    {auto / 'config.json'}")
    print(f"  prompt:    {auto / 'prompt.md'}")
    print(f"  bench:     {auto / 'bench.sh'} (placeholder — edit before running)")
    print(f"  checks:    {auto / 'checks.sh'}")
    print(f"  log:       {logp}")
    print(f"  dashboard: {dash}")
    print(f"  containment: {'enabled' if containment['enabled'] else 'DISABLED'} "
          f"({containment['profile']}: MemoryHigh={containment['memoryHigh']} MemoryMax={containment['memoryMax']} "
          f"MemorySwapMax={containment['memorySwapMax']} IOWeight={containment['ioWeight']})")
    print(f"  npu lock:  {cfg.get('npuLock') or 'disabled'}")
    return 0


def validate_objective_metrics(metrics: dict[str, float], cfg: dict[str, Any]) -> list[str]:
    """Return error strings if required METRIC lines are missing or invalid."""
    objectives = cfg.get("objectives") or []
    required = [o["name"] for o in objectives] if objectives else [cfg["metricName"]]
    missing = [name for name in required if name not in metrics]
    invalid: list[str] = []
    if not missing:
        if objectives:
            bad = [n for n, v in metrics.items() if n in required and (
                (next(o for o in objectives if o["name"] == n)["direction"] == "higher" and v <= 0)
                or (next(o for o in objectives if o["name"] == n)["direction"] == "lower" and v < 0)
                or not math.isfinite(v)
            )]
            invalid = bad
        else:
            v = metrics[cfg["metricName"]]
            if not math.isfinite(v) or (cfg["direction"] == "higher" and v <= 0) or (cfg["direction"] == "lower" and v < 0):
                invalid = [cfg["metricName"]]
    errors = []
    if missing:
        errors.append(f"missing required METRIC line(s): {', '.join(missing)}")
    if invalid:
        errors.append(f"invalid (non-finite or wrong-sign) value for: {', '.join(invalid)}")
    return errors


def cmd_run(args: argparse.Namespace) -> int:
    workdir = Path(args.dir).resolve()
    ensure_auto_layout(workdir)
    if not (workdir / ".git").exists():
        raise RuntimeError(f"{workdir} is not an initialized autoresearch workspace; run 'auto_exp.py init --dir {workdir}'")
    cfg = load_config(workdir)
    runs = load_runs(workdir)

    max_iter = cfg.get("maxIterations")
    if isinstance(max_iter, int) and max_iter > 0 and len(runs) >= max_iter:
        print(f"maxIterations ({max_iter}) reached — not running experiment #{len(runs) + 1}", file=sys.stderr)
        return 3

    bench = auto_dir(workdir) / "bench.sh"
    checks = auto_dir(workdir) / "checks.sh"
    if not bench.exists():
        raise FileNotFoundError(f"missing benchmark script: {bench}")

    run_no = len(runs) + 1
    attempts = auto_dir(workdir) / ATTEMPTS_DIR
    attempts.mkdir(parents=True, exist_ok=True)
    attempt_log = attempts / f"run-{run_no:03d}.log"
    patch_path = attempts / f"run-{run_no:03d}.patch"
    attempt_log.write_text(
        f"# autoresearch attempt #{run_no}\n# description: {args.description}\n# started: {iso_utc()}\n\n===== .auto/bench.sh =====\n",
        encoding="utf-8",
    )

    overrides = {
        "containment_enabled": False if args.no_containment else None,
        "ram_profile": args.ram_profile,
        "memory_high": args.mem_high,
        "memory_max": args.mem_max,
        "npu_lock": args.npu_lock,
    }
    # Drop None overrides so config values are used.
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if args.npu_lock is not None and args.npu_lock == "":
        overrides["npu_lock"] = ""

    lock = overrides.get("npu_lock", cfg.get("npuLock"))
    if lock:
        Path(str(lock)).parent.mkdir(parents=True, exist_ok=True)

    env = {
        "AUTO_DIR": str(auto_dir(workdir)),
        "AUTO_RUN": str(run_no),
        "AUTO_ATTEMPTS_DIR": str(attempts),
    }

    # --- Benchmark ---
    bench_cmd = build_wrapped_command(bench, cfg, run_no=run_no, overrides=overrides)
    bench_result = run_cmd(
        bench_cmd,
        workdir,
        timeout=float(cfg.get("experimentTimeoutSeconds") or 600),
        env=env,
        log_file=attempt_log,
    )
    bench_out = bench_result["output"]
    metrics = parse_metrics(bench_out)
    bench_start_ms = now_ms() - int(bench_result["duration"] * 1000)
    bench_end_ms = now_ms()
    spans = parse_timing(bench_out, bench_start_ms, bench_end_ms)

    # Format validation: missing/invalid required METRIC is a format error,
    # logged nowhere and git untouched (pi-autoresearch protocol).
    format_errors: list[str] = []
    if bench_result["returncode"] == 0 and not bench_result["timed_out"]:
        format_errors = validate_objective_metrics(metrics, cfg)
        if format_errors:
            with open(attempt_log, "a", encoding="utf-8") as fh:
                fh.write("\n[auto_exp] FORMAT ERROR: " + "; ".join(format_errors) + "\n")
            msg = (
                f"❌ benchmark exited 0 but output is incompatible: {'; '.join(format_errors)}. "
                f"Found METRIC keys: {', '.join(metrics) or '(none)'}. "
                f"Not logged; working tree was NOT committed or reverted. Fix .auto/bench.sh and re-run."
            )
            print(msg, file=sys.stderr)
            if args.json:
                print(json.dumps({"error": "format_error", "messages": format_errors, "foundMetrics": sorted(metrics)}, separators=(",", ":")))
            return 2

    # --- Checks + constraints ---
    checks_passed = True
    checks_timed_out = False
    checks_duration = 0.0
    checks_out = ""
    checks_exit = 0
    bench_passed = bench_result["returncode"] == 0 and not bench_result["timed_out"]
    if checks.exists() and bench_passed and not format_errors:
        with open(attempt_log, "a", encoding="utf-8") as fh:
            fh.write("\n===== .auto/checks.sh =====\n")
        checks_cmd = build_wrapped_command(checks, cfg, run_no=run_no, overrides=overrides)
        checks_result = run_cmd(
            checks_cmd,
            workdir,
            timeout=float(cfg.get("checksTimeoutSeconds") or 300),
            env=env,
            log_file=attempt_log,
        )
        checks_out = checks_result["output"]
        checks_exit = checks_result["returncode"]
        checks_timed_out = checks_result["timed_out"]
        checks_duration = checks_result["duration"]
        checks_passed = checks_exit == 0 and not checks_timed_out
        c_start = now_ms() - int(checks_duration * 1000)
        c_end = now_ms()
        spans += parse_timing(checks_out, c_start, c_end)
        spans.append({"name": "checks", "startedAt": c_start, "endedAt": c_end, "source": "automatic"})

    constraint_violations = check_constraints(cfg.get("constraints") or [], metrics) if metrics else []

    # --- Decide status ---
    decision: dict[str, Any] = {"status": "keep", "reason": "", "dominatedRuns": []}
    rollback_reason = ""
    if bench_result["timed_out"]:
        decision = {"status": "crash", "reason": "benchmark timed out", "dominatedRuns": []}
        rollback_reason = f"benchmark timeout after {format_duration(bench_result['duration'])}"
    elif bench_result["returncode"] != 0:
        decision = {"status": "crash", "reason": f"benchmark exited {bench_result['returncode']}", "dominatedRuns": []}
        rollback_reason = f"benchmark exited {bench_result['returncode']} in {format_duration(bench_result['duration'])}"
    elif not checks_passed:
        decision = {"status": "checks_failed", "reason": "correctness checks failed", "dominatedRuns": []}
        rollback_reason = "checks timeout" if checks_timed_out else f"checks exited {checks_exit}"
    elif constraint_violations:
        decision = {"status": "checks_failed", "reason": "hard constraint violated", "dominatedRuns": []}
        rollback_reason = "constraint violated: " + "; ".join(constraint_violations)
    else:
        decision = decide(metrics, runs, cfg, keep_on_tie=args.keep_on_tie)

    status = decision["status"]
    if status == "discard" and decision.get("reason"):
        rollback_reason = decision["reason"]
    if status == "keep" and decision.get("reason"):
        rollback_reason = ""

    # --- Git ---
    primary = cfg["metricName"]
    result_data: dict[str, Any] = {"status": status, primary: metrics.get(primary)}
    for k, v in metrics.items():
        if k != primary:
            result_data[k] = v

    head_short = git(workdir, "rev-parse", "--short=7", "HEAD")
    prior_head = head_short.stdout.strip() if head_short.returncode == 0 else ""

    git_info: dict[str, Any] = {}
    branch_info: dict[str, Any] | None = None
    if status == "keep":
        git_info = commit_keep(workdir, args.description, result_data)
        if (cfg.get("objectives") and len(cfg["objectives"]) >= 2
                and (cfg.get("selectionStrategy") or "geomean") == "pareto"):
            branch_info = pareto_branch_ops(workdir, run_no, decision.get("dominatedRuns", []))
        commit_sha = git_info.get("sha", "")
    else:
        git_info = save_and_revert_attempt(workdir, run_no, status, patch_path)
        commit_sha = prior_head

    # --- Assemble ledger entry ---
    total_run_seconds = bench_result["duration"]
    spans.append({
        "name": "experiment",
        "startedAt": bench_start_ms,
        "endedAt": bench_end_ms,
        "source": "automatic",
    })
    timing = {
        "runSeconds": round(total_run_seconds, 3),
        "checksSeconds": round(checks_duration, 3),
        "spans": spans,
    }

    asi: dict[str, Any] = dict(args.asi or {})
    if args.hypothesis:
        asi["hypothesis"] = args.hypothesis
    if args.prev_learning:
        asi["prev_learning"] = args.prev_learning
    if status != "keep" and rollback_reason:
        asi["rollback_reason"] = rollback_reason
    if status == "discard" and decision.get("reason"):
        asi["discard_reason"] = decision["reason"]
    if constraint_violations:
        asi["constraint_violations"] = constraint_violations
    if checks_out.strip():
        asi["checks_exit"] = checks_exit
    if decision.get("score"):
        asi["score"] = decision["score"]
    if branch_info:
        asi["frontier"] = branch_info

    max_chars = int(cfg.get("maxLogOutputChars") or 16000)
    combined_output = bench_out
    if checks_out:
        combined_output += ("\n" if combined_output and not combined_output.endswith("\n") else "") + checks_out
    output_tail = combined_output[-max_chars:]

    entry: dict[str, Any] = {
        "run": run_no,
        "commit": commit_sha,
        "metric": metrics.get(primary, 0.0),
        "metricName": primary,
        "metricUnit": cfg.get("metricUnit", ""),
        "direction": cfg.get("direction", "lower"),
        "metrics": metrics,
        "status": status,
        "description": args.description,
        "timestamp": now_ms(),
        "segment": 0,
        "confidence": None,
        "asi": asi,
        "timing": timing,
        "logPath": str(attempt_log.relative_to(workdir)),
        "outputTail": output_tail,
        "outputTruncated": len(combined_output) > max_chars,
        "git": git_info,
    }
    if status != "keep":
        entry["patch"] = git_info.get("patch", "")
    if branch_info:
        entry["frontier"] = branch_info
    if decision.get("reason"):
        entry["reason"] = decision["reason"]
    if constraint_violations:
        entry["constraintViolations"] = constraint_violations

    # Confidence uses prior runs + this one.
    all_runs_for_conf = runs + [entry]
    entry["confidence"] = compute_confidence(all_runs_for_conf, cfg)

    append_log(workdir, entry)
    with open(attempt_log, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== RESULT: {status} (run #{run_no}) =====\n")
        if rollback_reason:
            fh.write(f"reason: {rollback_reason}\n")
    dashboard_path = write_dashboard(workdir, cfg, all_runs_for_conf)

    # --- Output ---
    badge = {
        "keep": "✅ KEEP",
        "discard": "– DISCARD",
        "crash": "💥 CRASH",
        "checks_failed": "⚠️ CHECKS FAILED",
    }[status]
    secondary_txt = " ".join(f"{k}={v:g}" for k, v in metrics.items() if k != primary)
    if args.json:
        out = {
            "run": run_no,
            "status": status,
            "metric": metrics.get(primary),
            "metricName": primary,
            "metrics": metrics,
            "commit": commit_sha,
            "description": args.description,
            "reason": decision.get("reason") or rollback_reason,
            "constraintViolations": constraint_violations,
            "git": git_info,
            "timing": timing,
            "logPath": entry["logPath"],
            "patch": entry.get("patch"),
            "dashboard": str(dashboard_path),
            "confidence": entry["confidence"],
        }
        if branch_info:
            out["frontier"] = branch_info
        print(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    else:
        print(f"{badge} #{run_no}: {args.description}")
        print(f"  {primary}={metrics.get(primary, 0):g} {cfg.get('metricUnit', '')}  {secondary_txt}".rstrip())
        if status == "keep":
            if git_info.get("committed"):
                print(f"  📝 Git: committed {commit_sha} — {args.description[:60]}")
            else:
                print(f"  📝 Git: {git_info.get('message', 'no change')} (HEAD {commit_sha})")
            if branch_info and branch_info.get("branch"):
                pruned = branch_info.get("pruned") or []
                print(f"  🌿 Frontier branch: {branch_info['branch']}" + (f" (pruned {pruned})" if pruned else ""))
            if decision.get("reason"):
                print(f"  Decision: {decision['reason']}")
        else:
            print(f"  Reason: {rollback_reason}")
            if git_info.get("patch"):
                print(f"  📝 Git: reverted to last kept code; patch saved: {git_info['patch']}")
            if git_info.get("attemptRef"):
                print(f"  Attempt ref: {git_info['attemptRef']} ({git_info.get('sha', '')}); restore with: git cherry-pick -n {git_info.get('sha', '')}")
            if git_info.get("error"):
                print(f"  ⚠️ Git warning: {git_info['error']}")
        if entry["confidence"] is not None:
            print(f"  Confidence: {entry['confidence']}x MAD")
        print(f"  Timing: run {format_duration(timing['runSeconds'])} · checks {format_duration(timing['checksSeconds'])}")
        print(f"  Dashboard: {dashboard_path}")
        if checks_out.strip() and not checks_passed:
            tail = "\n".join(checks_out.strip().splitlines()[-8:])
            print("  Checks log tail:\n    " + tail.replace("\n", "\n    "))
        if constraint_violations:
            print("  Constraint violations: " + "; ".join(constraint_violations))
        if bench_result["returncode"] != 0 and bench_out.strip():
            tail = "\n".join(bench_out.strip().splitlines()[-8:])
            print("  Bench log tail:\n    " + tail.replace("\n", "\n    "))

    return 0


def cmd_status(args: argparse.Namespace) -> int:
    workdir = Path(args.dir).resolve()
    cfg = load_config(workdir)
    runs = load_runs(workdir)
    status = build_status(workdir, cfg, runs)
    if args.json:
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0
    print(f"Autoresearch: {status['name']}")
    print(f"  workdir:   {workdir}")
    print(f"  objective: {status['metricName']} ({status['direction']} is better)"
          + (f" · objectives={[o['name'] for o in status['objectives']]} strategy={status['selectionStrategy']}"
             if len(status['objectives']) >= 2 else ""))
    print(f"  constraints: {'; '.join(status['constraints']) or 'none'}")
    cont = status.get("containment") or {}
    print(f"  containment: {'enabled' if cont.get('enabled') else 'disabled'} "
          f"({cont.get('profile')}: MemoryHigh={cont.get('memoryHigh')} MemoryMax={cont.get('memoryMax')} "
          f"MemorySwapMax={cont.get('memorySwapMax')} IOWeight={cont.get('ioWeight')})")
    print(f"  npu lock:  {status.get('npuLock') or 'disabled'}")
    print(f"  runs:      {status['totalRuns']} " + " ".join(f"{k}={v}" for k, v in status["statusCounts"].items()))
    if status["baseline"]:
        b = status["baseline"]
        print(f"  baseline:  #{b['run']} {b['metric']:g} ({b['commit'] or 'no commit'}) {b['description'][:60]}")
    if status["best"]:
        b = status["best"]
        imp = status.get("improvementPct")
        print(f"  best:      #{b['run']} {b['metric']:g} ({b['commit'] or 'no commit'})"
              + (f"  improvement={imp:+.2f}%" if imp is not None else ""))
    if status.get("frontier"):
        print(f"  frontier:  runs={status['frontier']['runs']} champions={status['frontier']['champions']}")
    if status["maxIterations"]:
        print(f"  maxIterations: {status['maxIterations']}")
    last = status.get("lastRun")
    if last:
        print(f"  last run:  #{last['run']} {last['status']} — {last.get('description', '')[:70]}")
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    workdir = Path(args.dir).resolve()
    cfg = load_config(workdir)
    runs = load_runs(workdir)
    path = write_dashboard(workdir, cfg, runs)
    print(str(path))
    if args.open:
        print(f"open this file in a browser: file://{path}")
    return 0


def cmd_log(args: argparse.Namespace) -> int:
    workdir = Path(args.dir).resolve()
    cfg = load_config(workdir)
    runs = load_runs(workdir)
    if args.json:
        print(json.dumps(runs, indent=2, ensure_ascii=False))
        return 0
    selected = runs[-args.limit:] if args.limit else runs
    if not selected:
        print("no runs logged yet")
        return 0
    for r in selected:
        vals = " ".join(f"{k}={v:g}" for k, v in (r.get("metrics") or {}).items())
        print(f"#{r['run']:>3} {r['status']:<13} {r.get('commit', '') or '       '} {vals}  {r.get('description', '')[:60]}")
        reason = (r.get("asi") or {}).get("discard_reason") or (r.get("asi") or {}).get("rollback_reason")
        if reason and r["status"] != "keep":
            print(f"      reason: {reason}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="auto_exp.py",
        description="Standalone pi-autoresearch-compatible hillclimbing harness",
    )
    parser.add_argument("--version", action="version", version=f"auto_exp.py {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="initialize git + .auto/ scaffold")
    p_init.add_argument("--dir", default=".", help="workspace directory (default: cwd)")
    p_init.add_argument("--name", default="Inkling-2-Mini NPU autoresearch")
    p_init.add_argument("--metric", default=None, help="primary metric name (default: tok_s)")
    p_init.add_argument("--unit", default=None, help="primary metric unit (default: tok/s)")
    p_init.add_argument("--direction", choices=["lower", "higher"], default="higher")
    p_init.add_argument("--objectives", default=None,
                        help="JSON array or name:direction[:weight[:min_delta]],... (enables multi-objective)")
    p_init.add_argument("--strategy", choices=["geomean", "pareto"], default="geomean")
    p_init.add_argument("--min-delta", type=float, default=None, help="scalar min improvement percent")
    p_init.add_argument("--max-regression", type=float, default=None, help="max per-objective regression percent")
    p_init.add_argument("--constraint", action="append", default=None,
                        help="hard constraint, repeatable, e.g. 'cos_sim >= 0.999'")
    p_init.add_argument("--max-iterations", type=int, default=None)
    p_init.add_argument("--timeout", type=float, default=None, help="benchmark timeout seconds")
    p_init.add_argument("--checks-timeout", type=float, default=None, help="checks timeout seconds")
    p_init.add_argument("--ram-profile", default="default", choices=sorted(RAM_PROFILES))
    p_init.add_argument("--mem-high", default=None, help="override cgroup MemoryHigh (e.g. 20G)")
    p_init.add_argument("--mem-max", default=None, help="override cgroup MemoryMax (e.g. 23G)")
    p_init.add_argument("--no-containment", action="store_true", help="disable systemd-run cgroup containment")
    p_init.add_argument("--npu-lock", default=None,
                        help=f"flock path (default: {DEFAULT_NPU_LOCK}); empty string disables")
    p_init.add_argument("--force", action="store_true", help="overwrite prompt/bench/checks/ideas templates")
    p_init.add_argument("--reset-log", action="store_true", help="truncate .auto/log.jsonl and rewrite config header")
    p_init.set_defaults(func=cmd_init)

    p_run = sub.add_parser("run", aliases=["experiment"], help="run bench + checks, decide keep/discard, log, git")
    p_run.add_argument("--dir", default=".", help="workspace directory (default: cwd)")
    p_run.add_argument("--description", "-d", required=True, help="short description (commit message on keep)")
    p_run.add_argument("--hypothesis", default=None)
    p_run.add_argument("--prev-learning", default=None)
    p_run.add_argument("--asi", action="append", default=None, metavar="KEY=VALUE", help="extra ASI fields")
    p_run.add_argument("--keep-on-tie", action="store_true")
    p_run.add_argument("--ram-profile", default=None, choices=sorted(RAM_PROFILES),
                       help="override containment profile for this run")
    p_run.add_argument("--mem-high", default=None)
    p_run.add_argument("--mem-max", default=None)
    p_run.add_argument("--no-containment", action="store_true")
    p_run.add_argument("--npu-lock", default=None, help="override flock path for this run ('' disables)")
    p_run.add_argument("--json", action="store_true", help="machine-readable single-line JSON result")
    p_run.set_defaults(func=cmd_run)

    p_status = sub.add_parser("status", help="show baseline/best/frontier status")
    p_status.add_argument("--dir", default=".")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    p_dash = sub.add_parser("dashboard", help="regenerate .auto/dashboard.html")
    p_dash.add_argument("--dir", default=".")
    p_dash.add_argument("--open", action="store_true")
    p_dash.set_defaults(func=cmd_dashboard)

    p_log = sub.add_parser("log", help="show logged runs")
    p_log.add_argument("--dir", default=".")
    p_log.add_argument("--limit", type=int, default=20)
    p_log.add_argument("--json", action="store_true")
    p_log.set_defaults(func=cmd_log)

    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"auto_exp: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
