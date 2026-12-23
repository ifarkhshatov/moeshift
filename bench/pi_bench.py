#!/usr/bin/env python3
"""Run `pi --mode json` on a project and measure the local MoEShift stack.

Stdlib only (macOS and Linux). Samples MoEShift processes / memory once a second
and parses the pi JSON event stream for timings and token usage. Writes one
summary JSON per run and appends it to results.jsonl for A/B comparisons.

Example:
  python3 bench/pi_bench.py --label mtp-q8 --cwd ~/projects/game \
      --model provider/model-id --prompt-file bench/task.md
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_capture(cmd, timeout=5):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.stdout
    except Exception:
        return ""


def read_mem_state():
    """Return (free_mib, swap_used_mib). macOS via vm_stat/sysctl, Linux via /proc."""
    try:
        if sys.platform == "darwin":
            page = int(run_capture(["sysctl", "-n", "hw.pagesize"]).strip() or 16384)
            vs = run_capture(["vm_stat"])
            pages = {}
            for line in vs.splitlines():
                m = re.match(r"(.+?):\s+(\d+)\.", line)
                if m:
                    pages[m.group(1).strip()] = int(m.group(2))
            free = pages.get("Pages free", 0) + pages.get("Pages speculative", 0)
            swap = 0.0
            sw = run_capture(["sysctl", "-n", "vm.swapusage"])
            m = re.search(r"used\s*=\s*([\d.]+)([MG])", sw)
            if m:
                swap = float(m.group(1)) * (1024.0 if m.group(2) == "G" else 1.0)
            return round(free * page / 1048576.0, 1), round(swap, 1)
        # Linux
        meminfo = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                meminfo[k] = int(v.split()[0])
        swap_kb = meminfo.get("SwapTotal", 0) - meminfo.get("SwapFree", 0)
        return round(meminfo.get("MemAvailable", 0) / 1024.0, 1), round(swap_kb / 1024.0, 1)
    except Exception:
        return None, None


def read_moeshift_procs():
    """Sum RSS (MiB) and CPU% of processes whose command contains 'moeshift'."""
    out = run_capture(["ps", "-axo", "pid=,rss=,pcpu=,command="], timeout=5)
    rss_kb = 0
    cpu = 0.0
    count = 0
    for line in out.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        cmd = parts[3]
        if "moeshift" not in cmd.lower():
            continue
        if "grep" in cmd or "pi_bench" in cmd:
            continue
        try:
            rss_kb += int(parts[1])
            cpu += float(parts[2])
            count += 1
        except ValueError:
            pass
    return round(rss_kb / 1024.0, 1), round(cpu, 1), count


class Sampler(threading.Thread):
    def __init__(self, start_mono, interval):
        super().__init__(daemon=True)
        self.start_mono = start_mono
        self.interval = interval
        self.stop_evt = threading.Event()
        self.samples = []

    def run(self):
        while not self.stop_evt.is_set():
            t = round(time.monotonic() - self.start_mono, 2)
            rss, cpu, n = read_moeshift_procs()
            free, swap = read_mem_state()
            self.samples.append({"t": t, "rss_mib": rss, "cpu_pct": cpu, "nproc": n,
                                 "free_mib": free, "swap_mib": swap})
            self.stop_evt.wait(self.interval)


def summarize(events, results_path, out_path, meta):
    first_content = None
    first_assistant_start = None
    assistant_calls = 0
    output_tokens = 0
    input_tokens = 0
    cache_read = 0
    cache_write = 0
    reasoning = 0
    total_tokens = 0
    tool_calls = 0
    errors = []
    turn_ms = []
    last_assistant_text = ""
    cur_msg_start = None
    for rel, ev in events:
        typ = ev.get("type")
        if typ == "message_start":
            msg = ev.get("message") or {}
            if msg.get("role") == "assistant":
                if first_assistant_start is None:
                    first_assistant_start = rel
                cur_msg_start = rel
                assistant_calls += 1
        elif typ == "message_update":
            sub = ev.get("assistantMessageEvent") or {}
            if sub.get("type") in ("text_start", "thinking_start", "toolcall_start"):
                if first_content is None:
                    first_content = rel
            if sub.get("type") == "error":
                errors.append({"t": rel, "error": str(sub.get("error"))[:300]})
        elif typ == "message_end":
            msg = ev.get("message") or {}
            if msg.get("role") == "assistant":
                if cur_msg_start is not None:
                    turn_ms.append(round((rel - cur_msg_start) * 1000.0, 1))
                u = msg.get("usage") or {}
                input_tokens += int(u.get("input") or 0)
                output_tokens += int(u.get("output") or 0)
                cache_read += int(u.get("cacheRead") or 0)
                cache_write += int(u.get("cacheWrite") or 0)
                reasoning += int(u.get("reasoning") or 0)
                total_tokens += int(u.get("totalTokens") or 0)
                for block in msg.get("content") or []:
                    if block.get("type") == "toolCall":
                        tool_calls += 1
                    elif block.get("type") == "text":
                        last_assistant_text = block.get("text", "")
    out_ms = sum(turn_ms) if turn_ms else None
    summary = {
        **meta,
        "first_assistant_start_s": first_assistant_start,
        "ttft_s": first_content,
        "assistant_calls": assistant_calls,
        "tool_calls": tool_calls,
        "input_tokens": input_tokens,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning,
        "total_tokens": total_tokens,
        "assistant_turn_ms": turn_ms,
        "assistant_turn_total_s": None if out_ms is None else round(out_ms / 1000.0, 1),
        "decode_tok_s": (round(output_tokens / (out_ms / 1000.0), 2) if out_ms else None),
        "errors": errors,
    }
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="")
    ap.add_argument("--cwd", default=".")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--model", default=None, help="pi model selector, e.g. provider/model:id")
    ap.add_argument("--thinking", default=None)
    ap.add_argument("--pi", default="pi", help="pi executable")
    ap.add_argument("--pi-arg", action="append", default=[], help="extra argument passed to pi (repeatable)")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--out-dir", default=".", help="directory for JSONL events + run summaries")
    ap.add_argument("--no-session", action="store_true", default=True)
    args = ap.parse_args()

    if args.prompt is None and args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as f:
            args.prompt = f.read()
    if not args.prompt:
        ap.error("need --prompt or --prompt-file")

    cwd = os.path.abspath(os.path.expanduser(args.cwd))
    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = args.label or "run"
    events_path = os.path.join(out_dir, f"pi-bench-{stamp}-{label}.events.jsonl")
    stderr_path = os.path.join(out_dir, f"pi-bench-{stamp}-{label}.stderr.log")
    out_path = os.path.join(out_dir, f"pi-bench-{stamp}-{label}.json")
    results_path = os.path.join(out_dir, "results.jsonl")

    cmd = [args.pi, "--mode", "json"]
    if args.no_session:
        cmd.append("--no-session")
    if args.model:
        cmd += ["--model", args.model]
    if args.thinking:
        cmd += ["--thinking", args.thinking]
    cmd += args.pi_arg
    cmd += ["--", args.prompt]

    start = time.monotonic()
    started_utc = now_iso()
    stderr_f = open(stderr_path, "wb")
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=stderr_f,
                            stdin=subprocess.DEVNULL, start_new_session=True)

    sampler = Sampler(start, args.interval)
    sampler.start()

    events = []
    timed_out = False
    with open(events_path, "w", encoding="utf-8") as evf:
        def reader():
            for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace").rstrip("\n").rstrip("\r")
                if not line:
                    continue
                rel = round(time.monotonic() - start, 3)
                evf.write(line + "\n")
                try:
                    events.append((rel, json.loads(line)))
                except json.JSONDecodeError:
                    events.append((rel, {"type": "_unparsed", "raw": line[:500]}))
        rt = threading.Thread(target=reader, daemon=True)
        rt.start()
        try:
            proc.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
            proc.wait()
        rt.join(timeout=5)

    wall_s = round(time.monotonic() - start, 2)
    sampler.stop_evt.set()
    sampler.join(timeout=2)
    stderr_f.close()

    samples = sampler.samples
    rss_vals = [s["rss_mib"] for s in samples if s.get("rss_mib")]
    swap_vals = [s["swap_mib"] for s in samples if s.get("swap_mib") is not None]
    free_vals = [s["free_mib"] for s in samples if s.get("free_mib") is not None]
    meta = {
        "label": label,
        "started_utc": started_utc,
        "cwd": cwd,
        "cmd": cmd[:-1] + ["<prompt>"],
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "wall_s": wall_s,
    }
    summary = summarize(events, results_path, out_path, meta)
    summary.update({
        "peak_moeshift_rss_mib": max(rss_vals) if rss_vals else None,
        "mean_moeshift_rss_mib": round(sum(rss_vals) / len(rss_vals), 1) if rss_vals else None,
        "peak_moeshift_cpu_pct": max((s["cpu_pct"] for s in samples), default=None),
        "peak_swap_mib": max(swap_vals) if swap_vals else None,
        "min_free_mib": min(free_vals) if free_vals else None,
        "samples": samples,
        "events_path": events_path,
        "stderr_path": stderr_path,
    })
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    with open(results_path, "a", encoding="utf-8") as f:
        compact = {k: v for k, v in summary.items() if k != "samples"}
        compact["assistant_turn_ms"] = f"{len(summary['assistant_turn_ms'])} turns"
        f.write(json.dumps(compact, ensure_ascii=False) + "\n")

    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("samples", "errors")}, ensure_ascii=False, indent=1))
    if summary["errors"]:
        print("errors:", json.dumps(summary["errors"], ensure_ascii=False))
    print("saved:", out_path)
    return 0 if proc.returncode == 0 and not timed_out else 1


if __name__ == "__main__":
    sys.exit(main())
