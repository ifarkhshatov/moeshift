# pi bench (local MoEShift A/B)

Runs the Pi coding agent on a real project through the OpenAI-compatible MoEShift
endpoint and records wall clock, time-to-first-token, token usage, per-assistant
turn timings and a 1 s time series of MoEShift RSS/CPU, free RAM and swap.

No external dependencies (Python 3 stdlib, macOS or Linux).

```sh
# which selector does Pi see for the local model?
pi --list-models | grep -i qwen

python3 bench/pi_bench.py --label baseline --cwd ~/projects/myproj \
  --model provider/model-id --prompt-file bench/task.md --out-dir ~/pi-bench
```

`--prompt-file` is the task text (the same text for every run of a comparison).
Pi runs with `--mode json --no-session`, so every run starts from the same state.
If the model needs extra pi flags, pass `--pi-arg ...` (repeatable).

Outputs in `--out-dir`:
- `pi-bench-<stamp>-<label>.json` — summary + full sampler series
- `pi-bench-<stamp>-<label>.events.jsonl` — raw pi JSON event stream
- `results.jsonl` — one compact line per run for A/B comparison

Compare two runs on the same task and project:

```sh
python3 - <<'PY'
import json
keys = ["label","exit_code","wall_s","ttft_s","assistant_calls","tool_calls","input_tokens",
        "output_tokens","reasoning_tokens","assistant_turn_total_s","decode_tok_s",
        "peak_moeshift_rss_mib","peak_swap_mib","min_free_mib"]
for line in open("~/pi-bench/results.jsonl".replace("~","/Users/YOU")):
    d = json.loads(line)
    print({k: d.get(k) for k in keys})
PY
```

Rules for a fair comparison: same project checkout (e.g. reset the git tree between
runs), same prompt, same pi model/thinking settings, no other inference clients,
same MoEShift config. Swap the MoEShift binary between runs (keep a copy of each
`build/bin/moeshift`), restart the server, then run.

The sampler sums every process whose command line contains `moeshift` (router +
worker). Pi itself is a Node process and is not included.
