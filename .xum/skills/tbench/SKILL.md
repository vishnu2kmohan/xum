---
name: tbench
description: Run Terminal-Bench 2.0 against Xum through Harbor (CI dispatch or local make target) and analyze its results and failures (BigQuery, leaderboard comparison)
---

# Terminal-Bench

The Xum adapter for [Terminal-Bench 2.0](https://tbench.ai/) runs on the [Harbor](https://harborframework.com/) harness. Its code is in `benchmarks/terminal_bench/`; each script's docstring gives its usage.

## Running

- "Run a tbench" means a CI run unless the user asks for a local one: `gh workflow run terminal-bench.yml -f model_name=<provider/model> ...` (inputs: the workflow's `workflow_dispatch` block). The scheduled models are in `nightly-terminal-bench.yml`.
- Local runs: `make benchmark-terminal` (variables: `make help`). The workflow's `Run Terminal-Bench` step shows the full environment a run gets.
- Pass new `mux run` flags through `MUX_RUN_ARGS`, not as new adapter kwargs, and keep the one global `TB_TIMEOUT`: when tasks keep timing out, raise it instead of adding per-task timeouts.
- Start a local run as a background bash with a monitor so you wake on its end instead of polling, e.g. `monitor: { filter: "FAILED|ERROR|Traceback|AgentTimeoutError|[Rr]esults saved|pass rate", max_events: 5 }`. Wait on a CI dispatch with a bounded background poll of `gh run view <run-id>`.

### Agent deadline

The agent gets the smaller of `TB_TIMEOUT` and Harbor's effective agent timeout (the current task or step timeout, with Harbor's override, cap and multiplier). The clock starts at agent admission, after installation. Preflight, startup, turns and tools share that budget.

By default Xum reserves 10% for verification, bounded to 15 seconds–2 minutes and never more than half the total. Override with `MUX_RUN_ARGS="--verification-reserve-ms <ms>"`; zero disables the reserve. During work, Bash observes for at most 30 seconds and reattachment for at most 60 seconds. An observation limit returns the tracked job while it keeps running. In the reserve, new foreground Bash can observe for up to 2 seconds, capped by the run deadline, and reattachment returns a snapshot. Harbor's verifier starts separately.

Timed runs use Xum's local or worktree runtime inside the Harbor sandbox. Harbor's agent timeout remains the hard cutoff.

### Agent output

The runner writes Xum's JSONL events to `/logs/agent/command-0/stdout.txt` in the
sandbox. This keeps large event streams from blocking Xum when Harbor's exec
reader falls behind. Exec stdout carries one `mux-run-status` JSON line with exit
codes, byte and line counts, and a `run_complete` field (`"run-complete"` if the
event was seen, `null` otherwise). The `finalized` flag records whether the runner
selected an exit code. A killed runner may leave a partial file without a status
line. Stderr still streams and is saved separately.

Set `MUX_STREAM_STDOUT=1` in the Harbor launcher environment to restore the old
`tee` path for A/B comparisons. Harbor collects the sandbox logs after the timed
agent call. If those logs are unavailable, look for the adapter's separate
`exec-stdout.txt` and `exec-stderr.txt` fallback files in `command-0`.

## Results and failure analysis

- CI uploads no run artifacts (agent output can hold provider keys: the SECURITY note in `terminal-bench.yml`), so `download_run_logs.py` and the download modes of `prepare_leaderboard_submission.py` find nothing for runs since #4002. Read a CI run through its job log (`gh run view <run-id> --log`) and a local run in its Harbor job folder (`jobs/<timestamp>/`), which `prepare_leaderboard_submission.py --artifacts-dir` also takes.
- CI writes one row per trial to BigQuery `mux-benchmarks.benchmarks.tbench_results` (rows: `scripts/upload-harbor-results.py`; list the live columns with `bq show --schema --format=prettyjson mux-benchmarks:benchmarks.tbench_results`). Runs from the repo's rename to `coder/xum` (August 2026) until December 2026 uploaded nothing: the upload steps still checked for `coder/mux`.
- To find where Xum underperforms, run `analyze_failure_rates.py` (M/O ratio against the top leaderboard agents). It clones the leaderboard into `.leaderboard_cache/`; compare a task's passing trials there with Xum's.
- Leaderboard submissions: build the folder with `prepare_leaderboard_submission.py`; its docstring has the upload steps.
