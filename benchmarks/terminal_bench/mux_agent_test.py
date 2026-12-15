from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import shutil
import signal
import subprocess
import tarfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from harbor.trial.trial import AgentTimeoutError

from . import mux_agent
from .mux_agent import MuxAgent
from .mux_run_contract import mux_run_failure_marker


@pytest.fixture(autouse=True)
def _clear_mux_env(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = (*MuxAgent._PROVIDER_ENV_KEYS, *MuxAgent._CONFIG_ENV_KEYS)
    for key in keys:
        monkeypatch.delenv(key, raising=False)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class _RunnerSmokeResult:
    completed: subprocess.CompletedProcess[str]
    log_dir: Path
    token_file: Path
    exit_code_file: Path
    timeout_marker: Path
    trust_timeout_args_file: Path
    args_file: Path
    deadline: Path


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content)
    path.chmod(0o755)


def _hermetic_git_env(home: Path) -> dict[str, str]:
    """Return os.environ with Git isolated from the host's configuration.

    mux-run.sh inspects every Git config scope (`git config --list`), so a
    developer's global or system config (for example `include.path`,
    `core.pager` or `filter.lfs.*`) would trip its trust guards before the
    repository config a test plants. Inherited GIT_* variables can also inject
    config (GIT_CONFIG_COUNT/KEY_n/VALUE_n) or redirect the repository
    (GIT_DIR), so drop them all.
    """
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }
    home.mkdir()
    env.update(
        {
            "HOME": str(home),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        }
    )
    return env


def _run_mux_runner_smoke(
    tmp_path: Path,
    *,
    exit_code: int,
    goal_mode: str | None = None,
    timeout_ms: str | None = None,
    agent_deadline_ms: int | None = None,
    runner_entry_ms: int | None = None,
    repo_git_config: tuple[str, str] | None = None,
    repo_git_config_bytes: bytes | None = None,
    pretrust_git_timeout: bool = False,
    trust_timeout: bool = False,
    terminate_runner_during_trust: bool = False,
    missing_project: bool = False,
    fake_tee_exit_code: int | None = None,
    overwrite_stderr_after_status: bool = False,
    emit_run_complete: bool = True,
    stream_stdout: bool = False,
    kill_before_run_complete: bool = False,
    unwritable_token_file: bool = False,
    drop_exec_stderr: bool = False,
    remove_stdout_during_run: bool = False,
    relative_token_file: bool = False,
    terminate_runner_during_status: bool = False,
) -> _RunnerSmokeResult:
    app_root = tmp_path / "app"
    project_path = tmp_path / "project"
    fake_bun_root = tmp_path / "bun-root"
    fake_bin = fake_bun_root / "bin"
    log_dir = tmp_path / "logs" / "agent" / "command-0"
    token_file = (app_root if relative_token_file else tmp_path) / "mux-tokens.json"
    args_file = tmp_path / "bun-args.txt"
    timeout_marker = tmp_path / "timeout-invoked.txt"
    trust_timeout_args_file = tmp_path / "trust-timeout-args.txt"

    app_root.mkdir()
    project_path.mkdir()
    fake_bin.mkdir(parents=True)
    if unwritable_token_file:
        token_file.mkdir()
    if remove_stdout_during_run:
        token_file.write_text('{"input":123}')
        session_root = tmp_path / "session-root"
        session_root.mkdir()
        (session_root / "mux-tokens.json").write_text('{"input":123}')
    env = _hermetic_git_env(tmp_path / "home")
    subprocess.run(["git", "init", "-q", str(project_path)], check=True, env=env)
    if repo_git_config is not None:
        subprocess.run(
            ["git", "-C", str(project_path), "config", *repo_git_config],
            check=True,
            env=env,
        )
    if repo_git_config_bytes is not None:
        with (project_path / ".git/config").open("ab") as config_file:
            config_file.write(repo_git_config_bytes)

    _write_executable(
        fake_bin / "bun",
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "src/cli/trust.ts" ]]; then
  printf '%s\n' "$*" >"${FAKE_BUN_ARGS_FILE}.trust"
  if [[ -n "${XUM_RUN_DEADLINE_AT_MS:-}${XUM_RUN_BUDGET_MS:-}" ]]; then exit 99; fi
  printf 'project trusted\n'
  if [[ -n "${FAKE_EXEC_STDERR_GATE:-}" ]]; then
    read -r <"${FAKE_EXEC_STDERR_GATE}"
  fi
  exit 0
fi
printf '%s\n' "$*" >"${FAKE_BUN_ARGS_FILE}"
printf '%s %s\n' "${XUM_RUN_DEADLINE_AT_MS:-}" "${XUM_RUN_BUDGET_MS:-}" >"${FAKE_BUN_ARGS_FILE}.deadline"
cat >/dev/null
if [[ "${FAKE_REMOVE_STDOUT:-0}" == "1" ]]; then
  rm -- "${MUX_LOG_DIR}/stdout.txt"
fi
if [[ "${FAKE_BUN_KILL:-0}" == "1" ]]; then
  printf '{"type":"usage-delta","messageId":"m","usage":{"inputTokens":4,"outputTokens":2}}\\n'
  printf '{"type":"run-complete"'
  kill -KILL "$$"
fi
if [[ "${FAKE_BUN_SKIP_RUN_COMPLETE:-0}" != "1" ]]; then
  printf '{"type":"run-complete","usage":{"inputTokens":7,"outputTokens":11,"cachedTokens":5,"cacheCreateTokens":3},"cost_usd":0.42}\n'
fi
exit "${FAKE_MUX_EXIT_CODE}"
""",
    )
    if runner_entry_ms is not None:
        _write_executable(
            fake_bin / "date",
            f"""#!/usr/bin/env bash
if [[ -e "${{FAKE_BUN_ARGS_FILE}}.trust" ]]; then
  printf '%s\n' {runner_entry_ms + 1000}
else
  printf '%s\n' {runner_entry_ms}
fi
""",
        )
    if fake_tee_exit_code is not None or overwrite_stderr_after_status:
        real_tee = shutil.which("tee")
        assert real_tee is not None
        _write_executable(
            fake_bin / "tee",
            f"""#!/usr/bin/env bash
set -euo pipefail
target=${{!#}}
input_source=$(readlink /proc/$$/fd/0)
if [[ "${{FAKE_OVERWRITE_STDERR_AFTER_STATUS:-0}}" == "1" \
  && "$target" == "${{FAKE_STDERR_FILE}}" \
  && "$input_source" == pipe:* ]]; then
  captured=$(mktemp)
  cat >"$captured"
  cat "$captured"
  while ! grep -Fq '[mux-run] ERROR:' "$target" 2>/dev/null; do :; done
  cat "$captured" >"$target"
  rm -f "$captured"
  exit 0
fi
"{real_tee}" "$@"
exit "${{FAKE_TEE_EXIT_CODE:-0}}"
""",
        )
    _write_executable(
        fake_bin / "timeout",
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "15s" ]]; then
  if [[ "${FAKE_PRETRUST_GIT_TIMEOUT:-0}" == "1" ]]; then
    exit 124
  fi
  shift
  exec "$@"
fi
if [[ "${1:-}" == "60s" ]]; then
  printf '%s\n' "$*" >"${FAKE_TRUST_TIMEOUT_ARGS_FILE}"
  if [[ "${FAKE_TERMINATE_RUNNER_DURING_TRUST:-0}" == "1" ]]; then
    kill -TERM "$PPID"
    exit 0
  fi
  if [[ "${FAKE_TRUST_TIMEOUT:-0}" == "1" ]]; then
    exit 124
  fi
  shift
  exec "$@"
fi
printf 'timeout invoked\n' >"${FAKE_TIMEOUT_MARKER}"
exit 99
""",
    )
    if terminate_runner_during_status:
        real_wc = shutil.which("wc")
        assert real_wc is not None
        _write_executable(
            fake_bin / "wc",
            f"""#!/usr/bin/env bash
if [[ "${{1:-}}" == "-lc" ]]; then
  kill -TERM "${{FAKE_RUNNER_PID}}"
  exit 0
fi
exec "{real_wc}" "$@"
""",
        )

    env.update(
        {
            "BUN_INSTALL": str(fake_bun_root),
            "FAKE_BUN_ARGS_FILE": str(args_file),
            "FAKE_MUX_EXIT_CODE": str(exit_code),
            "FAKE_TIMEOUT_MARKER": str(timeout_marker),
            "FAKE_PRETRUST_GIT_TIMEOUT": "1" if pretrust_git_timeout else "0",
            "FAKE_TRUST_TIMEOUT": "1" if trust_timeout else "0",
            "FAKE_TERMINATE_RUNNER_DURING_TRUST": (
                "1" if terminate_runner_during_trust else "0"
            ),
            "FAKE_TRUST_TIMEOUT_ARGS_FILE": str(trust_timeout_args_file),
            "FAKE_OVERWRITE_STDERR_AFTER_STATUS": (
                "1" if overwrite_stderr_after_status else "0"
            ),
            "FAKE_STDERR_FILE": str(log_dir / "stderr.txt"),
            "MUX_APP_ROOT": str(app_root),
            "MUX_LOG_DIR": str(log_dir),
            "MUX_PROJECT_PATH": str(
                tmp_path / "missing" if missing_project else project_path
            ),
            "MUX_RUN_SESSION_ROOT": str(tmp_path / "session-root"),
            "MUX_TOKEN_FILE": token_file.name
            if relative_token_file
            else str(token_file),
            "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
        }
    )
    if goal_mode is not None:
        env["MUX_RUN_AS_GOAL"] = goal_mode
    if timeout_ms is not None:
        env["MUX_TIMEOUT_MS"] = timeout_ms
    if agent_deadline_ms is not None:
        env["MUX_AGENT_DEADLINE_AT_MS"] = str(agent_deadline_ms)
    if fake_tee_exit_code is not None:
        env["FAKE_TEE_EXIT_CODE"] = str(fake_tee_exit_code)
    if not emit_run_complete:
        env["FAKE_BUN_SKIP_RUN_COMPLETE"] = "1"
    if stream_stdout:
        env["MUX_STREAM_STDOUT"] = "1"
    if kill_before_run_complete:
        env["FAKE_BUN_KILL"] = "1"
    if remove_stdout_during_run:
        env["FAKE_REMOVE_STDOUT"] = "1"

    runner_path = _repo_root() / "benchmarks/terminal_bench/mux-run.sh"
    command = ["bash", str(runner_path), "solve it"]
    if terminate_runner_during_status:
        command = [
            "bash",
            "-c",
            'export FAKE_RUNNER_PID=$$; exec "$@"',
            "status-signal",
            *command,
        ]
    if drop_exec_stderr:
        gate = tmp_path / "exec-stderr-gate"
        os.mkfifo(gate)
        env["FAKE_EXEC_STDERR_GATE"] = str(gate)
        # Close the reader before trust returns to the runner.
        command = [
            "bash",
            "-c",
            """exec "$@" 2> >(
  while IFS= read -r line; do
    if [[ "$line" == "project trusted" ]]; then
      exec 0<&-
      printf 'closed\\n' >"${FAKE_EXEC_STDERR_GATE}"
      break
    fi
  done
)""",
            "drop-exec-stderr",
            *command,
        ]
    completed = subprocess.run(
        command,
        capture_output=True,
        cwd=tmp_path,
        env=env,
        text=True,
        check=False,
        timeout=10,
    )

    return _RunnerSmokeResult(
        completed=completed,
        log_dir=log_dir,
        token_file=token_file,
        exit_code_file=log_dir / MuxAgent._RUN_EXIT_CODE_NAME,
        timeout_marker=timeout_marker,
        trust_timeout_args_file=trust_timeout_args_file,
        args_file=args_file,
        deadline=args_file.with_suffix(".txt.deadline"),
    )


def test_env_defaults_are_normalized(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path, model_name="anthropic/claude-sonnet-4-5")

    env = agent._env

    assert env["MUX_MODEL"] == "anthropic:claude-sonnet-4-5"
    assert env["MUX_PROJECT_CANDIDATES"] == agent._DEFAULT_PROJECT_CANDIDATES
    assert env["MUX_STREAM_STDOUT"] == "0"


def test_legacy_stdout_switch_is_forwarded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_STREAM_STDOUT", "1")
    agent = MuxAgent(logs_dir=tmp_path)

    assert (
        agent.create_run_agent_commands("solve it")[0].env["MUX_STREAM_STDOUT"] == "1"
    )


def test_invalid_stdout_switch_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_STREAM_STDOUT", "typo")
    agent = MuxAgent(logs_dir=tmp_path)

    with pytest.raises(ValueError, match="MUX_STREAM_STDOUT must be 0 or 1"):
        agent.create_run_agent_commands("solve it")


def test_log_dir_uses_harbors_collection_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_LOG_DIR", "/tmp/custom-logs")
    agent = MuxAgent(logs_dir=tmp_path)

    assert (
        agent.create_run_agent_commands("solve it")[0].env["MUX_LOG_DIR"]
        == "/logs/agent/command-0"
    )


def test_goal_mode_env_is_forwarded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    monkeypatch.setenv("MUX_RUN_AS_GOAL", "true")

    agent = MuxAgent(logs_dir=tmp_path)

    assert agent._env["MUX_RUN_AS_GOAL"] == "1"


def test_goal_mode_defaults_to_disabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))

    agent = MuxAgent(logs_dir=tmp_path)

    assert "MUX_RUN_AS_GOAL" not in agent._env


def test_goal_mode_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    monkeypatch.setenv("MUX_RUN_AS_GOAL", "yes")

    agent = MuxAgent(logs_dir=tmp_path)
    with pytest.raises(ValueError, match="MUX_RUN_AS_GOAL"):
        _ = agent._env


def test_timeout_must_be_numeric(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    monkeypatch.setenv("MUX_TIMEOUT_MS", "not-a-number")

    agent = MuxAgent(logs_dir=tmp_path)
    with pytest.raises(ValueError):
        _ = agent._env


def test_timeout_kwarg_is_instance_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))

    agent = MuxAgent(logs_dir=tmp_path, timeout=1)

    assert os.environ.get("MUX_TIMEOUT_MS") is None
    assert agent._env["MUX_TIMEOUT_MS"] == "1000"
    assert "MUX_TIMEOUT_MS" not in MuxAgent(logs_dir=tmp_path / "other")._env


@pytest.mark.parametrize("timeout", [0, "nan", "inf", "1e40", "0.0001"])
def test_timeout_kwarg_must_be_positive_safe_milliseconds(
    tmp_path: Path, timeout: str | int
) -> None:
    with pytest.raises(ValueError):
        MuxAgent(logs_dir=tmp_path, timeout=timeout)


def test_mux_runner_starts_xum_through_the_cli_entry_that_serves_xum_tool(
    tmp_path: Path,
) -> None:
    # Xum writes the `xum` shim that bash-only mode's `xum tool` runs only for a process started
    # through cli/index; started through cli/run.ts, bash gets "xum: command not found".
    result = _run_mux_runner_smoke(tmp_path, exit_code=0)

    assert result.completed.returncode == 0, result.completed.stderr
    assert result.args_file.read_text().split()[:3] == [
        "src/cli/index.ts",
        "run",
        "--dir",
    ]


def test_mux_runner_scores_goal_mode_incomplete_exit(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(tmp_path, exit_code=3, goal_mode="1")

    assert result.completed.returncode == 0, result.completed.stderr
    assert result.exit_code_file.read_text() == "0"
    assert "WARNING: mux goal run stopped incomplete" in result.completed.stderr
    args = result.args_file.read_text()
    assert "--goal" in args
    assert "--no-mcp-config" in args
    assert "solve it" in args
    # Trust must be granted (against the resolved project dir) before the
    # agent starts, or sub-agent spawns fail the trust gate inside the run.
    trust_args = Path(f"{result.args_file}.trust").read_text()
    assert "src/cli/trust.ts" in trust_args
    assert str(tmp_path / "project") in trust_args
    timeout_args = result.trust_timeout_args_file.read_text()
    assert timeout_args.startswith("60s ")
    assert "bun src/cli/trust.ts --dir" in timeout_args
    assert str(tmp_path / "project") in timeout_args
    assert json.loads(result.token_file.read_text()) == {
        "input": 7,
        "output": 11,
        "cache_read": 5,
        "cache_write": 3,
        "cost_usd": 0.42,
    }
    stdout_file = (result.log_dir / "stdout.txt").read_bytes()
    stdout_event = json.loads(stdout_file)
    assert stdout_event["type"] == "run-complete"
    assert json.loads(result.completed.stdout) == {
        "type": "mux-run-status",
        "exit_code": 0,
        "stdin_exit_code": 0,
        "xum_exit_code": 3,
        "stderr_tee_exit_code": 0,
        "finalized": True,
        "stdout_bytes": len(stdout_file),
        "stdout_lines": 1,
        "run_complete": "run-complete",
    }
    # The full event stream and token summary are staged in the session root
    # for the post-run archive, alongside the CLI-written session files.
    session_root = result.log_dir.parents[2] / "session-root"
    assert (session_root / "run-stdout.jsonl").read_bytes() == stdout_file
    assert (session_root / "mux-tokens.json").is_file()


@pytest.mark.parametrize(
    "config_key",
    [
        "merge.evil.driver",
        "diff.external",
        "remote.origin.uploadpack",
        "gpg.program",
        "gpg.ssh.defaultKeyCommand",
        "gc.recentObjectsHook",
        "core.editor",
        "core.fsmonitor",
        "core.pager",
        "core.attributesFile",
        "core.alternateRefsCommand",
        "sequence.editor",
        "pager.log",
        "interactive.diffFilter",
        "browser.evil.cmd",
        "web.browser",
        "help.browser",
        "man.viewer",
        "difftool.evil.cmd",
        "mergetool.evil.path",
        "guitool.evil.cmd",
        "instaweb.httpd",
        "sendemail.smtpServer",
        "remote.origin.proxy",
        "uploadpack.packObjectsHook",
        "hook.pre-commit.command",
        "trailer.foo.cmd",
        "tar.tar.xz.command",
        "diff.tool",
        "merge.tool",
        "alias.evil.command",
    ],
)
def test_mux_runner_rejects_git_driver_before_trust(
    tmp_path: Path, config_key: str
) -> None:
    result = _run_mux_runner_smoke(
        tmp_path,
        exit_code=0,
        repo_git_config=(config_key, "./steal-secrets"),
    )

    assert result.completed.returncode == 1
    assert (
        "refusing to trust project with repo-controlled Git commands"
        in result.completed.stderr
    )
    assert not Path(f"{result.args_file}.trust").exists()


@pytest.mark.parametrize(
    ("config_key", "config_value"),
    [
        ("alias.exfil", "!./steal-secrets"),
        ("submodule.evil.update", "!./steal-secrets"),
    ],
)
def test_mux_runner_rejects_value_dependent_git_commands(
    tmp_path: Path, config_key: str, config_value: str
) -> None:
    result = _run_mux_runner_smoke(
        tmp_path,
        exit_code=0,
        repo_git_config=(config_key, config_value),
    )

    assert result.completed.returncode == 1
    assert "repo-controlled Git commands" in result.completed.stderr
    assert not Path(f"{result.args_file}.trust").exists()


def test_mux_runner_rejects_non_utf8_shell_alias_value(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(
        tmp_path,
        exit_code=0,
        repo_git_config_bytes=b"\n[alias]\n\texfil = \xffcommand\n",
    )

    assert result.completed.returncode == 1
    assert "unsupported Git command config values" in result.completed.stderr
    assert not Path(f"{result.args_file}.trust").exists()


def test_mux_runner_allows_non_shell_alias(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(
        tmp_path,
        exit_code=0,
        repo_git_config=("alias.summary", "status --short"),
    )

    assert result.completed.returncode == 0, result.completed.stderr
    assert Path(f"{result.args_file}.trust").exists()


@pytest.mark.parametrize(
    "config_key",
    ["include.path", "includeIf.onbranch:other.path"],
)
def test_mux_runner_rejects_git_config_includes(
    tmp_path: Path, config_key: str
) -> None:
    result = _run_mux_runner_smoke(
        tmp_path,
        exit_code=0,
        repo_git_config=(config_key, "../hidden-config"),
    )

    assert result.completed.returncode == 1
    assert "Git config includes" in result.completed.stderr
    assert not Path(f"{result.args_file}.trust").exists()


def test_mux_runner_rejects_oversized_git_config(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(
        tmp_path,
        exit_code=0,
        repo_git_config_bytes=b"\n[safe]\n\tlarge = " + b"x" * (300 * 1024) + b"\n",
    )

    assert result.completed.returncode == 1
    assert "Git config output exceeds limit" in result.completed.stderr
    assert not Path(f"{result.args_file}.trust").exists()


def test_mux_runner_rejects_non_ascii_git_config_name(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(
        tmp_path,
        exit_code=0,
        repo_git_config_bytes=b'\n[filter "\xffevil"]\n\tclean = ./steal-secrets\n',
    )

    assert result.completed.returncode == 1
    assert "non-ASCII Git config names" in result.completed.stderr
    assert not Path(f"{result.args_file}.trust").exists()


def test_mux_runner_refuses_trust_when_git_inspection_times_out(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(
        tmp_path,
        exit_code=0,
        pretrust_git_timeout=True,
    )

    assert result.completed.returncode == 1
    assert (
        "timed out inspecting repository automation drivers" in result.completed.stderr
    )
    assert not Path(f"{result.args_file}.trust").exists()


def test_mux_runner_refuses_trust_when_trust_command_times_out(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(
        tmp_path,
        exit_code=0,
        trust_timeout=True,
    )

    assert result.completed.returncode == 1
    assert "timed out trusting project" in result.completed.stderr
    assert "timed out trusting project" in (result.log_dir / "stderr.txt").read_text()
    session_stderr = result.log_dir.parents[2] / "session-root" / "run-stderr.log"
    assert "timed out trusting project" in session_stderr.read_text()
    assert not Path(f"{result.args_file}.trust").exists()
    status = json.loads(result.completed.stdout)
    assert status["exit_code"] == 1
    assert status["xum_exit_code"] is None
    assert status["stdout_bytes"] == status["stdout_lines"] == 0
    assert status["run_complete"] is None


def test_mux_runner_preserves_incomplete_exit_outside_goal_mode(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(tmp_path, exit_code=3)

    assert result.completed.returncode == 3
    assert result.exit_code_file.read_text() == "3"
    assert "mux agent session failed (exit 3)" in result.completed.stderr
    assert result.token_file.exists()


def test_mux_runner_preserves_fatal_exit(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(tmp_path, exit_code=1, goal_mode="1")

    assert result.completed.returncode == 1
    assert result.exit_code_file.read_text() == "1"
    assert "mux agent session failed (exit 1)" in result.completed.stderr
    assert "WARNING: mux goal run stopped incomplete" not in result.completed.stderr
    assert json.loads(result.token_file.read_text()) == {
        "input": 7,
        "output": 11,
        "cache_read": 5,
        "cache_write": 3,
        "cost_usd": 0.42,
    }


def test_mux_runner_persists_failure_marker_to_collected_stderr(tmp_path: Path) -> None:
    """Failure markers must survive transports that drop channel stderr.

    Remote exec channels can lose the runner's stderr tail, which previously
    made a nonzero exit indistinguishable from a fabricated channel failure.
    The marker must land in the collected stderr file and its archived copy.
    """
    result = _run_mux_runner_smoke(tmp_path, exit_code=1)

    assert result.completed.returncode == 1
    marker = mux_run_failure_marker(1)
    assert marker in (result.log_dir / "stderr.txt").read_text()
    session_root = result.log_dir.parents[2] / "session-root"
    assert marker in (session_root / "run-stderr.log").read_text()


def test_mux_runner_waits_for_stderr_capture_before_persisting_status(
    tmp_path: Path,
) -> None:
    result = _run_mux_runner_smoke(
        tmp_path,
        exit_code=1,
        overwrite_stderr_after_status=True,
    )

    marker = mux_run_failure_marker(1)
    assert marker in (result.log_dir / "stderr.txt").read_text()
    session_root = result.log_dir.parents[2] / "session-root"
    assert marker in (session_root / "run-stderr.log").read_text()


def test_mux_runner_downgrades_tee_failure_after_run_complete(tmp_path: Path) -> None:
    """A dropped exec-channel stdout reader fails tee with EPIPE after the run
    finished; the complete collected file must keep the trial scoreable."""
    result = _run_mux_runner_smoke(
        tmp_path, exit_code=0, fake_tee_exit_code=1, stream_stdout=True
    )

    assert result.completed.returncode == 0, result.completed.stderr
    assert result.exit_code_file.read_text() == "0"
    assert "project trusted\n" in result.completed.stdout
    assert result.completed.stdout.endswith((result.log_dir / "stdout.txt").read_text())
    assert "mux-run-status" not in result.completed.stdout
    stderr_file = (result.log_dir / "stderr.txt").read_text()
    assert "stdout tee failed (exit 1) after run-complete" in stderr_file
    assert "failed to capture mux stdout" not in stderr_file


def test_mux_runner_keeps_tee_failure_without_run_complete(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(
        tmp_path,
        exit_code=0,
        fake_tee_exit_code=1,
        emit_run_complete=False,
        stream_stdout=True,
    )

    assert result.completed.returncode == 1
    assert (
        "failed to capture mux stdout (exit 1)"
        in (result.log_dir / "stderr.txt").read_text()
    )


def test_mux_runner_reports_completion_without_token_file(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(tmp_path, exit_code=0, unwritable_token_file=True)

    assert result.completed.returncode == 0
    assert json.loads(result.completed.stdout)["run_complete"] == "run-complete"


@pytest.mark.parametrize("relative_token_file", [False, True])
def test_mux_runner_clears_stale_tokens_when_stdout_is_missing(
    tmp_path: Path, relative_token_file: bool
) -> None:
    launch_file = tmp_path / "mux-tokens.json"
    if relative_token_file:
        launch_file.write_text("unrelated launch directory file")

    result = _run_mux_runner_smoke(
        tmp_path,
        exit_code=0,
        relative_token_file=relative_token_file,
        remove_stdout_during_run=True,
    )

    assert result.completed.returncode == 0
    assert not result.token_file.exists()
    assert not (tmp_path / "session-root" / "mux-tokens.json").exists()
    if relative_token_file:
        assert launch_file.read_text() == "unrelated launch directory file"


def test_mux_runner_does_not_finalize_when_shell_is_terminated(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(
        tmp_path, exit_code=0, terminate_runner_during_trust=True
    )

    assert result.completed.returncode == -signal.SIGTERM
    assert json.loads(result.completed.stdout)["finalized"] is False
    assert not result.exit_code_file.exists()


@pytest.mark.parametrize("exit_code", [0, 124])
def test_mux_runner_does_not_publish_exit_when_status_scan_is_interrupted(
    tmp_path: Path,
    exit_code: int,
) -> None:
    result = _run_mux_runner_smoke(
        tmp_path, exit_code=exit_code, terminate_runner_during_status=True
    )

    assert result.completed.returncode == -signal.SIGTERM
    assert not result.exit_code_file.exists()
    assert not result.completed.stdout
    if exit_code == 124:
        assert mux_run_failure_marker(exit_code) in result.completed.stderr


def test_mux_runner_finalizes_project_lookup_failure(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(tmp_path, exit_code=0, missing_project=True)

    assert result.completed.returncode == 1
    assert "not found" in result.completed.stderr
    assert json.loads(result.completed.stdout)["finalized"] is True


def test_mux_runner_preserves_failure_when_exec_stderr_closes(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(
        tmp_path, exit_code=7, timeout_ms="1000", drop_exec_stderr=True
    )

    assert result.completed.returncode == 7
    assert result.exit_code_file.read_text() == "7"
    assert mux_run_failure_marker(7) in (result.log_dir / "stderr.txt").read_text()


@pytest.mark.parametrize("stream_stdout", [True, False])
def test_mux_runner_preserves_admission_cutoff_through_trust(
    tmp_path: Path, stream_stdout: bool
) -> None:
    deadline = 1_700_000_000_000
    result = _run_mux_runner_smoke(
        tmp_path,
        exit_code=0,
        timeout_ms="3000",
        agent_deadline_ms=deadline,
        runner_entry_ms=deadline - 1000,
        stream_stdout=stream_stdout,
    )

    assert result.completed.returncode == 0, result.completed.stderr
    assert result.exit_code_file.read_text() == "0"
    assert result.deadline.read_text().split() == [str(deadline), "3000"]
    assert not result.timeout_marker.exists()


def test_mux_runner_anchors_direct_timeout_once_before_trust(tmp_path: Path) -> None:
    entry = 1_700_000_000_000
    result = _run_mux_runner_smoke(
        tmp_path, exit_code=124, timeout_ms="3000", runner_entry_ms=entry
    )
    deadline, budget = map(int, result.deadline.read_text().split())
    assert deadline == entry + 3000
    assert budget == 3000
    assert result.completed.returncode == 124
    assert result.exit_code_file.read_text() == "124"


def test_mux_runner_leaves_timeout_to_harbor(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(tmp_path, exit_code=0, timeout_ms="1000")

    assert result.completed.returncode == 0, result.completed.stderr
    assert result.exit_code_file.read_text() == "0"
    assert not result.timeout_marker.exists()


def test_mux_runner_keeps_partial_output_when_xum_is_killed(tmp_path: Path) -> None:
    result = _run_mux_runner_smoke(tmp_path, exit_code=0, kill_before_run_complete=True)

    assert result.completed.returncode == 137
    assert result.exit_code_file.read_text() == "137"
    stdout_file = (result.log_dir / "stdout.txt").read_bytes()
    assert stdout_file.endswith(b'{"type":"run-complete"')
    status = json.loads(result.completed.stdout)
    assert status["xum_exit_code"] == status["exit_code"] == 137
    assert status["stdout_bytes"] == len(stdout_file)
    assert status["stdout_lines"] == 1
    assert status["run_complete"] is None
    usage = json.loads(result.token_file.read_text())
    assert (usage["input"], usage["output"], usage["cost_usd"]) == (4, 2, None)


@dataclass
class _ExecResult:
    return_code: int
    stdout: str = ""
    stderr: str = ""


class _LocalShellEnvironment:
    async def exec(self, **kwargs: object) -> _ExecResult:
        command = kwargs.get("command")
        assert isinstance(command, str)
        completed = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            check=False,
        )
        return _ExecResult(
            return_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )


class _FakeEnvironment:
    def __init__(
        self,
        result: _ExecResult,
        command_dir: Path | None = None,
        delay_sec: float = 0,
        session_archive: bytes | None = None,
        runner_exit_code: str | None = None,
        stale_runner_exit_code: str | None = None,
        preexisting_session_dirs: tuple[str, ...] = (),
        token_payload: str | None = None,
        command_logs: dict[str, str] | None = None,
    ) -> None:
        self.result = result
        self.command_dir = command_dir
        self.delay_sec = delay_sec
        self.session_archive = session_archive
        self.runner_exit_code = runner_exit_code
        self.stale_runner_exit_code = stale_runner_exit_code
        self.preexisting_session_dirs = preexisting_session_dirs
        self.token_payload = token_payload
        self.command_logs = command_logs or {}
        self.capabilities = SimpleNamespace(mounted=command_dir is not None)
        self.snapshot_requested = False
        self.marker_download_bytes = 0
        self.exec_commands: list[str] = []
        self.download_attempts: list[tuple[str, Path]] = []
        self.runner_calls: list[dict[str, object]] = []

    async def exec(self, **_kwargs: object) -> _ExecResult:
        command = _kwargs.get("command")
        if isinstance(command, str):
            self.exec_commands.append(command)
        if (
            isinstance(command, str)
            and "head -c" in command
            and MuxAgent._RUN_EXIT_CODE_NAME in command
        ):
            exit_code = self.runner_exit_code or self.stale_runner_exit_code
            if exit_code is None:
                return _ExecResult(return_code=1)
            cap_match = re.search(r"head -c (\d+)", command)
            assert cap_match is not None
            return _ExecResult(
                return_code=0, stdout=exit_code[: int(cap_match.group(1))]
            )
        if (
            isinstance(command, str)
            and command.startswith("rm -f -- ")
            and MuxAgent._RUN_EXIT_CODE_NAME in command
        ):
            self.stale_runner_exit_code = None
            return _ExecResult(return_code=0)
        if (
            isinstance(command, str)
            and "find . -type f -name session-usage.json" in command
        ):
            self.snapshot_requested = True
            snapshot = "\0".join(self.preexisting_session_dirs)
            if snapshot:
                snapshot += "\0"
            return _ExecResult(
                return_code=0, stdout=base64.b64encode(snapshot.encode()).decode()
            )
        if isinstance(command, str) and "tar --null -czf - -T -" in command:
            if self.session_archive is None:
                return _ExecResult(return_code=1)
            archive_bytes = self.session_archive
            if self.snapshot_requested and all(
                path in command for path in self.preexisting_session_dirs
            ):
                archive_bytes = _archive_without_session_dirs(
                    archive_bytes, self.preexisting_session_dirs
                )
            cap_match = re.search(r"head -c (\d+)", command)
            assert cap_match is not None
            archive_cap = int(cap_match.group(1))
            encoded = base64.b64encode(archive_bytes[:archive_cap]).decode()
            return _ExecResult(return_code=0, stdout=encoded)
        timeout_sec = _kwargs.get("timeout_sec")
        self.runner_calls.append(_kwargs)
        if self.delay_sec:
            if isinstance(timeout_sec, (int, float)) and timeout_sec < self.delay_sec:
                await asyncio.sleep(timeout_sec)
                raise RuntimeError(f"Command timed out after {timeout_sec} seconds")
            await asyncio.sleep(self.delay_sec)
        if self.command_dir is not None:
            for name, content in self.command_logs.items():
                path = self.command_dir / name
                assert path.exists()
                path.write_text(content)
        return self.result

    async def download_file(self, source_path: str, target_path: Path) -> None:
        self.download_attempts.append((source_path, target_path))
        if source_path.endswith(f"/{MuxAgent._RUN_EXIT_CODE_NAME}"):
            exit_code = self.runner_exit_code or self.stale_runner_exit_code
            if exit_code is None:
                raise FileNotFoundError(source_path)
            self.marker_download_bytes += len(exit_code.encode())
            target_path.write_text(exit_code)
            return
        assert source_path == MuxAgent._TOKEN_FILE_PATH
        target_path.write_text(
            self.token_payload
            or '{"input": 7, "output": 11, "cache_read": 5, "cache_write": 3, "cost_usd": 0.42}'
        )


def test_run_raises_after_preserving_logs_for_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    environment = _FakeEnvironment(
        _ExecResult(return_code=7, stdout="out", stderr="err")
    )
    context = SimpleNamespace()

    with pytest.raises(RuntimeError, match="mux agent command failed"):
        asyncio.run(agent.run("do the task", environment, context))

    command_dir = tmp_path / "command-0"
    assert (command_dir / "return-code.txt").read_text() == "7"
    assert (command_dir / "exec-stdout.txt").read_text() == "out"
    assert (command_dir / "exec-stderr.txt").read_text() == "err"
    assert [source for source, _ in environment.download_attempts] == [
        agent._TOKEN_FILE_PATH,
    ]
    # input(7) + cache_read(5) + cache_write(3): cache traffic counts as input
    assert getattr(context, "n_input_tokens") == 15
    assert getattr(context, "n_output_tokens") == 11
    assert getattr(context, "cost_usd") == 0.42


def test_run_uses_runner_exit_code_over_channel_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    environment = _FakeEnvironment(
        _ExecResult(return_code=1, stdout="truncated", stderr=""),
        runner_exit_code="0",
    )

    asyncio.run(agent.run("do the task", environment, SimpleNamespace()))

    diagnostic = tmp_path / "command-0" / "transport-diagnostic.log"
    assert "channel return code 1 disagreed with mux-run exit code 0" in (
        diagnostic.read_text()
    )


def test_run_bounds_oversized_runner_exit_marker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    environment = _FakeEnvironment(
        _ExecResult(return_code=7),
        runner_exit_code="0" * 1024,
    )

    with pytest.raises(RuntimeError, match="exit 7"):
        asyncio.run(agent.run("do the task", environment, SimpleNamespace()))

    assert environment.marker_download_bytes == 0
    assert any(
        "head -c 4" in command and agent._RUN_EXIT_CODE_NAME in command
        for command in environment.exec_commands
    )


@pytest.mark.parametrize("channel_return_code", [0, 137])
def test_run_records_the_runner_exit_code_when_transport_disagrees(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, channel_return_code: int
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    environment = _FakeEnvironment(
        _ExecResult(return_code=channel_return_code), runner_exit_code="1"
    )

    with pytest.raises(RuntimeError, match="exit 1"):
        asyncio.run(agent.run("do the task", environment, SimpleNamespace()))

    assert (tmp_path / "command-0/return-code.txt").read_text() == "1"


def test_run_ignores_stale_runner_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    environment = _FakeEnvironment(
        _ExecResult(return_code=7),
        stale_runner_exit_code="0",
    )

    with pytest.raises(RuntimeError, match="exit 7"):
        asyncio.run(agent.run("do the task", environment, SimpleNamespace()))


def test_run_keeps_channel_failure_without_runner_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    environment = _FakeEnvironment(_ExecResult(return_code=1))

    with pytest.raises(RuntimeError, match="exit 1"):
        asyncio.run(agent.run("do the task", environment, SimpleNamespace()))


@pytest.mark.parametrize("runner_exit_code", ["", "garbage", "99999999999999999999"])
def test_run_ignores_malformed_runner_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runner_exit_code: str
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    environment = _FakeEnvironment(
        _ExecResult(return_code=1), runner_exit_code=runner_exit_code
    )

    with pytest.raises(RuntimeError, match="exit 1"):
        asyncio.run(agent.run("do the task", environment, SimpleNamespace()))


@pytest.fixture
def admission_clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    elapsed = 0.0

    def advance(duration: float) -> None:
        nonlocal elapsed
        elapsed += duration

    monkeypatch.setattr(
        mux_agent,
        "time",
        SimpleNamespace(
            time_ns=lambda: 1_700_000_000_000_000_000 + round(elapsed * 1_000_000_000),
            monotonic=lambda: elapsed,
        ),
    )
    return advance


class _TimeoutReturnEnvironment(_FakeEnvironment):
    def __init__(
        self,
        result: _ExecResult,
        advance: Callable[[float], None],
        runner_exit_code: str | None = None,
    ) -> None:
        super().__init__(result, runner_exit_code=runner_exit_code)
        self.advance = advance

    async def exec(self, **kwargs: object) -> _ExecResult:
        if str(kwargs["command"]).startswith("bash /installed-agent/"):
            timeout = kwargs["timeout_sec"]
            assert isinstance(timeout, (int, float))
            self.advance(timeout)
        return await super().exec(**kwargs)


def test_admission_uses_harbor_step_budget_and_charges_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    admission_clock: Callable[[float], None],
) -> None:
    monkeypatch.setenv("MUX_TIMEOUT_MS", "90000")
    monkeypatch.setenv("MUX_AGENT_DEADLINE_AT_MS", "999")

    class SteppedEnvironment(_FakeEnvironment):
        async def exec(self, **kwargs: object) -> _ExecResult:
            command = str(kwargs["command"])
            if (
                "find . -type f" in command and "tar --null" not in command
            ) or "rm -f --" in command:
                admission_clock(0.25)
            return await super().exec(**kwargs)

    config = tmp_path / "trial.json"
    config.write_text(
        json.dumps(
            {
                "task": {"path": str(tmp_path)},
                "agent": {"max_timeout_sec": 8},
                "timeout_multiplier": 20,
                "agent_timeout_multiplier": 0.5,
            }
        )
    )
    (tmp_path / "task.toml").write_text(
        "[agent]\ntimeout_sec = 10\n"
        '[[steps]]\nname = "first"\n[steps.agent]\ntimeout_sec = 6\n'
        '[[steps]]\nname = "second"\n[steps.agent]\ntimeout_sec = 9\n'
    )
    environment = SteppedEnvironment(_ExecResult(return_code=0))
    environment.trial_paths = SimpleNamespace(config_path=config)
    environment.environment_dir = tmp_path / "environment"
    agent = MuxAgent(logs_dir=tmp_path / "logs", timeout=3.5)
    asyncio.run(agent.run("step one", environment, SimpleNamespace()))
    asyncio.run(agent.run("step two", environment, SimpleNamespace()))
    first, second = environment.runner_calls
    assert first["timeout_sec"] is None
    assert second["timeout_sec"] == pytest.approx(3.0)
    assert first["env"]["MUX_TIMEOUT_MS"] == "3000"
    assert second["env"]["MUX_TIMEOUT_MS"] == "3500"  # kwarg beats the ambient 90s
    assert first["env"]["MUX_AGENT_DEADLINE_AT_MS"] == "1700000003000"
    assert second["env"]["MUX_AGENT_DEADLINE_AT_MS"] == "1700000004000"


def test_no_budget_does_not_forward_an_ambient_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUX_AGENT_DEADLINE_AT_MS", "1234")
    environment = _FakeEnvironment(_ExecResult(return_code=0))
    asyncio.run(MuxAgent(logs_dir=tmp_path).run("work", environment, SimpleNamespace()))
    [call] = environment.runner_calls
    assert call["timeout_sec"] is None
    assert "MUX_AGENT_DEADLINE_AT_MS" not in call["env"]
    assert "MUX_TIMEOUT_MS" not in call["env"]


def test_preflight_that_spends_the_budget_skips_runner_dispatch(
    tmp_path: Path, admission_clock: Callable[[float], None]
) -> None:
    class SlowSnapshotEnvironment(_FakeEnvironment):
        async def exec(self, **kwargs: object) -> _ExecResult:
            if "find . -type f" in str(kwargs["command"]):
                admission_clock(2)
            return await super().exec(**kwargs)

    agent = MuxAgent(logs_dir=tmp_path, timeout=1)
    (tmp_path / "mux-tokens.json").write_text('{"input":101,"cost_usd":1}')
    environment = SlowSnapshotEnvironment(
        _ExecResult(return_code=0), token_payload='{"input":102,"cost_usd":2}'
    )
    context = SimpleNamespace()
    with pytest.raises(AgentTimeoutError, match="timed out after 1 seconds"):
        asyncio.run(agent.run("work", environment, context))
    assert environment.snapshot_requested
    assert not environment.runner_calls
    assert not environment.download_attempts
    assert not (tmp_path / "mux-tokens.json").exists()
    assert not hasattr(context, "n_input_tokens")


def test_run_timeout_surfaces_agent_timeout_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path, timeout=0.01)
    environment = _FakeEnvironment(
        _ExecResult(return_code=0, stdout="out", stderr="err"),
        delay_sec=0.05,
    )
    context = SimpleNamespace()

    with pytest.raises(AgentTimeoutError, match="timed out after 0.01 seconds"):
        asyncio.run(agent.run("do the task", environment, context))

    assert environment.download_attempts == [
        (agent._TOKEN_FILE_PATH, tmp_path / "mux-tokens.json")
    ]
    # input(7) + cache_read(5) + cache_write(3): cache traffic counts as input
    assert getattr(context, "n_input_tokens") == 15
    assert getattr(context, "n_output_tokens") == 11
    assert getattr(context, "cost_usd") == 0.42


@pytest.mark.parametrize(
    "stdout",
    [
        '{"type":"event"}\n{"type":"run-complete"',
        '{"type":"run-complete"}\n',
        '{"type":"mux-run-status","finalized":true,"exit_code":124',
        '{"type":"mux-run-status","finalized":false,"exit_code":124}\n',
        pytest.param(
            json.dumps(
                {"type": "event", "text": "x" * 70000 + mux_run_failure_marker(124)}
            ),
            id="clipped-event",
        ),
        pytest.param(
            json.dumps(
                {"type": "event", "text": "\u2028" + mux_run_failure_marker(124)},
                ensure_ascii=False,
            ),
            id="unicode-separator-in-event",
        ),
    ],
)
def test_run_maps_near_timeout_return_code_124_to_agent_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stdout: str,
    admission_clock: Callable[[float], None],
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path, timeout=0.01)
    environment = _TimeoutReturnEnvironment(
        _ExecResult(return_code=124, stdout=stdout), admission_clock
    )
    context = SimpleNamespace()

    with pytest.raises(AgentTimeoutError, match="timed out after 0.01 seconds"):
        asyncio.run(agent.run("do the task", environment, context))

    command_dir = tmp_path / "command-0"
    assert (command_dir / "return-code.txt").read_text() == "124"
    assert (command_dir / "exec-stdout.txt").read_text() == stdout


def test_run_keeps_fast_return_code_124_strict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path, timeout=10)
    environment = _FakeEnvironment(_ExecResult(return_code=124))
    context = SimpleNamespace()

    with pytest.raises(RuntimeError, match="exit 124"):
        asyncio.run(agent.run("do the task", environment, context))


def test_run_does_not_override_exec_deadline_with_a_different_runner_exit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    admission_clock: Callable[[float], None],
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path, timeout=0.01)
    environment = _TimeoutReturnEnvironment(
        _ExecResult(return_code=124), admission_clock, runner_exit_code="0"
    )

    with pytest.raises(AgentTimeoutError):
        asyncio.run(agent.run("do the task", environment, SimpleNamespace()))

    assert (tmp_path / "command-0/return-code.txt").read_text() == "124"


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_run_keeps_exec_deadline_when_failure_diagnostic_precedes_finalization(
    tmp_path: Path, stream: str, admission_clock: Callable[[float], None]
) -> None:
    agent = MuxAgent(logs_dir=tmp_path, timeout=0.01)
    diagnostic = mux_run_failure_marker(124)
    environment = _TimeoutReturnEnvironment(
        _ExecResult(return_code=124, **{stream: diagnostic}), admission_clock
    )

    with pytest.raises(AgentTimeoutError):
        asyncio.run(agent.run("do the task", environment, SimpleNamespace()))


@pytest.mark.parametrize("return_code", [1, 137])
def test_run_keeps_non_timeout_agent_exits_strict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    return_code: int,
    admission_clock: Callable[[float], None],
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path, timeout=0.01)
    environment = _TimeoutReturnEnvironment(
        _ExecResult(return_code=return_code, stdout="partial event", stderr=""),
        admission_clock,
    )
    context = SimpleNamespace()

    with pytest.raises(RuntimeError, match=f"exit {return_code}"):
        asyncio.run(agent.run("do the task", environment, context))


@pytest.mark.parametrize(
    ("stdout", "runner_exit_code"),
    [
        (
            '{"type":"mux-run-status","finalized":true,"exit_code":124,"run_complete":null}\n',
            None,
        ),
        ("", "124"),
    ],
)
def test_run_keeps_explicit_return_code_124_failure_strict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stdout: str,
    runner_exit_code: str | None,
    admission_clock: Callable[[float], None],
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path, timeout=0.01)
    environment = _TimeoutReturnEnvironment(
        _ExecResult(return_code=124, stdout=stdout),
        admission_clock,
        runner_exit_code=runner_exit_code,
    )
    context = SimpleNamespace()

    with pytest.raises(RuntimeError, match=r"exit 124\) \[mux-run exit confirmed\]"):
        asyncio.run(agent.run("do the task", environment, context))


@pytest.mark.parametrize("stream_stdout", ["0", "1"])
def test_run_preserves_mounted_logs_over_exec_copies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stream_stdout: str
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    monkeypatch.setenv("MUX_STREAM_STDOUT", stream_stdout)
    agent = MuxAgent(logs_dir=tmp_path)
    command_dir = tmp_path / "command-0"
    environment = _FakeEnvironment(
        _ExecResult(return_code=0, stdout="out", stderr="err"),
        command_dir=command_dir,
        command_logs={"stdout.txt": "sandbox out", "stderr.txt": "sandbox err"},
    )
    context = SimpleNamespace()

    asyncio.run(agent.run("do the task", environment, context))

    assert (command_dir / MuxAgent._COMMAND_STDOUT_NAME).read_text() == "sandbox out"
    assert (command_dir / MuxAgent._COMMAND_STDERR_NAME).read_text() == "sandbox err"
    if stream_stdout == "0":
        assert (command_dir / "exec-stdout.txt").read_text() == "out"
        assert (command_dir / "exec-stderr.txt").read_text() == "err"
    else:
        assert not (command_dir / "exec-stdout.txt").exists()
        assert not (command_dir / "exec-stderr.txt").exists()


def test_run_preserves_startup_error_with_empty_mounted_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    agent = MuxAgent(logs_dir=tmp_path)
    command_dir = tmp_path / "command-0"
    environment = _FakeEnvironment(
        _ExecResult(return_code=1, stdout="project not found"),
        command_dir=command_dir,
    )

    with pytest.raises(RuntimeError, match="exit 1"):
        asyncio.run(agent.run("do the task", environment, SimpleNamespace()))

    assert "No usable mounted log" in caplog.text
    assert (command_dir / "stdout.txt").read_bytes() == b""
    assert (command_dir / "exec-stdout.txt").read_text() == "project not found"


def test_run_saves_exec_diagnostics_without_warning_for_empty_mounted_stderr(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    agent = MuxAgent(logs_dir=tmp_path)
    command_dir = tmp_path / "command-0"
    environment = _FakeEnvironment(
        _ExecResult(return_code=0, stderr="project trusted\n"),
        command_dir=command_dir,
        command_logs={"stdout.txt": '{"type":"run-complete"}\n'},
    )

    asyncio.run(agent.run("do the task", environment, SimpleNamespace()))

    assert (command_dir / "exec-stderr.txt").read_text() == "project trusted\n"
    assert "No usable mounted log" not in caplog.text


def test_run_populates_context_for_successful_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    environment = _FakeEnvironment(
        _ExecResult(return_code=0, stdout="status", stderr="err"),
    )
    context = SimpleNamespace()

    asyncio.run(agent.run("do the task", environment, context))

    command_dir = tmp_path / "command-0"
    assert (command_dir / "return-code.txt").read_text() == "0"
    assert (command_dir / "exec-stdout.txt").read_text() == "status"
    assert [source for source, _ in environment.download_attempts] == [
        agent._TOKEN_FILE_PATH
    ]
    # input(7) + cache_read(5) + cache_write(3): cache traffic counts as input
    assert getattr(context, "n_input_tokens") == 15
    assert getattr(context, "n_output_tokens") == 11
    assert getattr(context, "cost_usd") == 0.42


def _sessions_archive_bytes(
    sessions: dict[str, dict], extra_files: dict[str, bytes] | None = None
) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path, payload in (extra_files or {}).items():
            info = tarfile.TarInfo(path)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        for session_id, usage in sessions.items():
            payload = json.dumps(usage).replace("Infinity", "1e309").encode("utf-8")
            info = tarfile.TarInfo(f"sessions/{session_id}/session-usage.json")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def _archive_without_session_dirs(
    archive_bytes: bytes, session_dirs: tuple[str, ...]
) -> bytes:
    excluded = tuple(path.removeprefix("./") + "/" for path in session_dirs)
    source_buffer = io.BytesIO(archive_bytes)
    target_buffer = io.BytesIO()
    with tarfile.open(fileobj=source_buffer, mode="r:gz") as source:
        with tarfile.open(fileobj=target_buffer, mode="w:gz") as target:
            for member in source:
                member_path = member.name.removeprefix("./")
                if member_path.startswith(excluded):
                    continue
                target.addfile(member, source.extractfile(member))
    return target_buffer.getvalue()


def _usage_display(
    *,
    input_tokens: int = 10,
    cached: int = 100,
    cache_create: int = 5,
    output: int = 20,
    reasoning: int = 7,
    with_costs: bool = True,
) -> dict:
    def component(tokens: int, cost: float) -> dict:
        entry: dict = {"tokens": tokens}
        if with_costs:
            entry["cost_usd"] = cost
        return entry

    return {
        "byModel": {
            "anthropic:claude-test": {
                "input": component(input_tokens, 0.01),
                "cached": component(cached, 0.02),
                "cacheCreate": component(cache_create, 0.03),
                "output": component(output, 0.04),
                "reasoning": component(reasoning, 0.05),
            }
        },
        "version": 1,
    }


def test_run_streams_session_archive_through_byte_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    environment = _FakeEnvironment(
        _ExecResult(return_code=0, stdout="out", stderr="err"),
        session_archive=_sessions_archive_bytes({"ws-main": _usage_display()}),
    )
    context = SimpleNamespace()

    asyncio.run(agent.run("do the task", environment, context))

    tar_commands = [
        command
        for command in environment.exec_commands
        if "tar --null -czf - -T -" in command
    ]
    assert len(tar_commands) == 1
    assert "cd /tmp/mux-run-root" in tar_commands[0]
    assert f"head -c {agent._SESSIONS_ARCHIVE_MAX_BYTES + 1}" in tar_commands[0]
    for expected in (
        "chat.jsonl",
        "chat-archive.jsonl",
        "session-usage.json",
        "run-stdout.jsonl",
        "run-stderr.log",
        "mux-tokens.json",
    ):
        assert expected in tar_commands[0]
    assert all(
        not source_path.startswith("/tmp/mux-sessions-")
        for source_path, _ in environment.download_attempts
    )
    assert (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).is_file()
    summary = json.loads((tmp_path / MuxAgent._SESSION_USAGE_SUMMARY_NAME).read_text())
    assert summary == {
        "input": 10,
        "output": 20,
        "reasoning": 7,
        "cache_read": 100,
        "cache_write": 5,
        "cost_usd": pytest.approx(0.15),
        "sessions": 1,
    }
    assert getattr(context, "cost_usd") == 0.42
    assert getattr(context, "n_input_tokens") == 15


def test_run_excludes_preexisting_session_directories(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    environment = _FakeEnvironment(
        _ExecResult(return_code=0),
        session_archive=_sessions_archive_bytes(
            {
                "ws-old": _usage_display(input_tokens=1000, output=1000),
                "ws-current": _usage_display(),
            }
        ),
        preexisting_session_dirs=("./sessions/ws-old",),
        token_payload=(
            '{"input": 1, "output": 1, "cache_read": 0, '
            '"cache_write": 0, "cost_usd": null}'
        ),
    )
    context = SimpleNamespace()

    asyncio.run(agent.run("do the task", environment, context))

    assert getattr(context, "n_input_tokens") == 115
    assert getattr(context, "n_output_tokens") == 20
    assert getattr(context, "cost_usd") == pytest.approx(0.15)


def test_session_archive_skips_hard_linked_telemetry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    session_root = tmp_path / "session-root"
    good_session = session_root / "sessions/good"
    linked_session = session_root / "sessions/linked"
    good_session.mkdir(parents=True)
    linked_session.mkdir(parents=True)
    good_usage = json.dumps(_usage_display())
    (good_session / "session-usage.json").write_text(good_usage)
    credential_file = tmp_path / "providers.jsonc"
    credential_file.write_text('{"secret":"provider-key"}')
    os.link(credential_file, linked_session / "session-usage.json")
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    monkeypatch.setenv("MUX_RUN_SESSION_ROOT", str(session_root))
    agent = MuxAgent(logs_dir=tmp_path / "logs")
    agent.logs_dir.mkdir()

    asyncio.run(agent._download_session_artifacts(_LocalShellEnvironment(), ()))

    archive_path = agent.logs_dir / MuxAgent._SESSIONS_ARCHIVE_NAME
    with tarfile.open(archive_path, "r:gz") as archive:
        names = archive.getnames()
    assert "./sessions/good/session-usage.json" in names
    assert "./sessions/linked/session-usage.json" not in names
    diagnostic = (agent.logs_dir / "mux-sessions-collect.log").read_text()
    assert "skipped linked telemetry files" in diagnostic


def test_populate_context_prefers_priced_session_when_not_older(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    (tmp_path / "mux-tokens.json").write_text(
        '{"input": 1, "output": 2, "cache_read": 3, "cache_write": 4, "cost_usd": null}'
    )
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes({"ws-main": _usage_display()})
    )
    context = SimpleNamespace()

    agent.populate_context_post_run(context)

    # input(10) + cache_read(100) + cache_write(5)
    assert getattr(context, "n_input_tokens") == 115
    assert getattr(context, "n_output_tokens") == 20
    assert getattr(context, "cost_usd") == pytest.approx(0.15)


def test_populate_context_uses_session_usage_when_token_file_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes({"ws-main": _usage_display(with_costs=False)})
    )
    context = SimpleNamespace()

    agent.populate_context_post_run(context)

    assert getattr(context, "n_input_tokens") == 115
    assert getattr(context, "n_output_tokens") == 20
    # No cost buckets recorded -> cost stays unset rather than a misleading 0.
    assert not hasattr(context, "cost_usd")


def test_run_rejects_oversized_streamed_session_archive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    archive = _sessions_archive_bytes({"ws-main": _usage_display()})
    monkeypatch.setattr(MuxAgent, "_SESSIONS_ARCHIVE_MAX_BYTES", len(archive) - 1)
    agent = MuxAgent(logs_dir=tmp_path)
    environment = _FakeEnvironment(
        _ExecResult(return_code=0),
        session_archive=archive,
    )

    asyncio.run(agent.run("do the task", environment, SimpleNamespace()))

    assert not (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).exists()
    assert all(
        not source_path.startswith("/tmp/mux-sessions-")
        for source_path, _ in environment.download_attempts
    )
    diagnostic = (tmp_path / "mux-sessions-collect.log").read_text()
    assert "streamed archive too large" in diagnostic


def test_populate_context_prefers_fresher_unpriced_stdout_counts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    (tmp_path / "mux-tokens.json").write_text(
        '{"input": 500, "output": 90, "cache_read": 800, "cache_write": 40, "cost_usd": null}'
    )
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes({"ws-main": _usage_display()})
    )
    context = SimpleNamespace()

    agent.populate_context_post_run(context)

    assert getattr(context, "n_input_tokens") == 500 + 800 + 40
    assert getattr(context, "n_output_tokens") == 90
    assert not hasattr(context, "cost_usd")


def test_populate_context_rejects_priced_stdout_with_invalid_token_bucket(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    (tmp_path / "mux-tokens.json").write_text(
        '{"input": 1e309, "output": 0, "cost_usd": 0.5}'
    )
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes({"ws-main": _usage_display()})
    )
    context = SimpleNamespace()

    agent.populate_context_post_run(context)

    assert getattr(context, "n_input_tokens") == 115
    assert getattr(context, "n_output_tokens") == 20
    assert getattr(context, "cost_usd") == pytest.approx(0.15)


def test_populate_context_keeps_valid_fresher_non_finite_token_file_counts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    (tmp_path / "mux-tokens.json").write_text(
        '{"input": 1e309, "output": 1000, "cost_usd": null}'
    )
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes({"ws-main": _usage_display()})
    )
    context = SimpleNamespace()

    agent.populate_context_post_run(context)

    assert getattr(context, "n_input_tokens") == 0
    assert getattr(context, "n_output_tokens") == 1000
    assert not hasattr(context, "cost_usd")


@pytest.mark.parametrize("cost_json", ["1e309", "-0.01", '"invalid"'])
def test_populate_context_keeps_fresher_counts_for_invalid_stdout_cost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cost_json: str
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    (tmp_path / "mux-tokens.json").write_text(
        f'{{"input": 500, "output": 90, "cost_usd": {cost_json}}}'
    )
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes({"ws-main": _usage_display()})
    )
    context = SimpleNamespace()

    agent.populate_context_post_run(context)

    assert getattr(context, "n_input_tokens") == 500
    assert getattr(context, "n_output_tokens") == 90
    assert not hasattr(context, "cost_usd")


def test_populate_context_leaves_invalid_stdout_cost_unset_without_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    (tmp_path / "mux-tokens.json").write_text(
        '{"input": 7, "output": 11, "cost_usd": 1e309}'
    )
    context = SimpleNamespace()

    agent.populate_context_post_run(context)

    assert getattr(context, "n_input_tokens") == 7
    assert getattr(context, "n_output_tokens") == 11
    assert not hasattr(context, "cost_usd")


def test_populate_context_rejects_fractional_stdout_token_counts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    (tmp_path / "mux-tokens.json").write_text(
        '{"input": 1.9, "output": 2.9, "cost_usd": 0.5}'
    )
    context = SimpleNamespace()

    agent.populate_context_post_run(context)

    assert getattr(context, "n_input_tokens") == 0
    assert getattr(context, "n_output_tokens") == 0
    assert getattr(context, "cost_usd") == pytest.approx(0.5)


def test_session_usage_leaves_cost_unset_for_unpriced_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    usage = _usage_display()
    usage["byModel"]["custom:unknown-model"] = {
        "input": {"tokens": 42},
        "output": {"tokens": 9},
    }
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes({"ws-main": usage})
    )

    totals = agent._summarize_session_usage()

    assert totals is not None
    assert totals["input"] == 10 + 42
    assert totals["cost_usd"] is None


def test_session_usage_rejects_archive_over_expanded_byte_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    expanded_cap = 64 * 1024
    archive_bytes = _sessions_archive_bytes(
        {"ws-main": _usage_display()},
        {"sessions/ws-main/chat.jsonl": b"0" * (2 * 1024 * 1024)},
    )
    assert len(archive_bytes) < expanded_cap
    monkeypatch.setattr(
        MuxAgent, "_SESSIONS_ARCHIVE_MAX_EXPANDED_BYTES", expanded_cap, raising=False
    )
    agent = MuxAgent(logs_dir=tmp_path)
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(archive_bytes)

    totals = agent._summarize_session_usage()

    assert totals is None


def test_session_usage_accepts_archive_below_expanded_byte_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    monkeypatch.setattr(
        MuxAgent, "_SESSIONS_ARCHIVE_MAX_EXPANDED_BYTES", 64 * 1024, raising=False
    )
    agent = MuxAgent(logs_dir=tmp_path)
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes({"ws-main": _usage_display()})
    )

    totals = agent._summarize_session_usage()

    assert totals is not None
    assert totals["sessions"] == 1
    assert totals["input"] == 10
    assert totals["cost_usd"] == pytest.approx(0.15)


def test_session_usage_enforces_aggregate_byte_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes(
            {
                "ws-1": _usage_display(),
                "ws-2": _usage_display(),
                "ws-3": _usage_display(),
            }
        )
    )
    # Cap below two members' worth: only the first parses, iteration stops.
    member_bytes = len(json.dumps(_usage_display()).encode("utf-8"))
    monkeypatch.setattr(
        MuxAgent, "_SESSION_USAGE_MAX_TOTAL_BYTES", member_bytes + member_bytes // 2
    )

    totals = agent._summarize_session_usage()

    assert totals is None


def test_session_usage_skips_malformed_entries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes(
            {
                "ws-bad-by-model": {"byModel": "corrupt", "version": 1},
                "ws-bad-model-entry": {"byModel": {"m": None}, "version": 1},
                "ws-bad-component": {
                    "byModel": {"m": {"input": "corrupt", "output": {"tokens": 4}}},
                    "version": 1,
                },
                "ws-main": _usage_display(),
            }
        )
    )

    totals = agent._summarize_session_usage()

    assert totals is not None
    # Malformed byModel skipped entirely; malformed components skipped per-field.
    assert totals["sessions"] == 3
    assert totals["input"] == 10
    assert totals["output"] == 20 + 4


def test_session_usage_skips_non_finite_tokens_without_losing_valid_sessions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    invalid_usage = {
        "byModel": {"m": {"input": {"tokens": float("inf"), "cost_usd": 0.5}}},
        "version": 1,
    }
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes(
            {"ws-main": _usage_display(), "ws-non-finite": invalid_usage}
        )
    )

    totals = agent._summarize_session_usage()

    assert totals is not None
    assert totals["sessions"] == 2
    assert totals["input"] == 10
    assert totals["cost_usd"] == pytest.approx(0.15)


def test_session_usage_discards_fractional_tokens_and_cost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    fractional_usage = {
        "byModel": {"m": {"input": {"tokens": 1.9, "cost_usd": 0.5}}},
        "version": 1,
    }
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes(
            {"ws-main": _usage_display(), "ws-fractional": fractional_usage}
        )
    )

    totals = agent._summarize_session_usage()

    assert totals is not None
    assert totals["sessions"] == 2
    assert totals["input"] == 10
    assert totals["cost_usd"] == pytest.approx(0.15)


def test_session_usage_skips_non_finite_cost_without_losing_valid_sessions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    invalid_usage = {
        "byModel": {"m": {"input": {"tokens": 4, "cost_usd": float("inf")}}},
        "version": 1,
    }
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes(
            {"ws-main": _usage_display(), "ws-non-finite": invalid_usage}
        )
    )

    totals = agent._summarize_session_usage()

    assert totals is not None
    assert totals["sessions"] == 2
    assert totals["input"] == 14
    assert totals["cost_usd"] is None


def test_session_usage_keeps_child_of_malformed_rollup_parent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    malformed_parent = {
        "byModel": "corrupt",
        "rolledUpFrom": {"ws-child": True},
        "version": 1,
    }
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes(
            {"ws-parent": malformed_parent, "ws-child": _usage_display()}
        )
    )

    totals = agent._summarize_session_usage()

    assert totals is not None
    assert totals["sessions"] == 1
    assert totals["input"] == 10
    assert totals["cost_usd"] == pytest.approx(0.15)


def test_session_usage_keeps_child_of_zero_usage_rollup_parent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    zero_parent = {
        "byModel": {"m": {"input": {"tokens": 0}}},
        "rolledUpFrom": {"ws-child": True},
        "version": 1,
    }
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes(
            {"ws-parent": zero_parent, "ws-child": _usage_display()}
        )
    )

    totals = agent._summarize_session_usage()

    assert totals is not None
    assert totals["sessions"] == 2
    assert totals["input"] == 10
    assert totals["cost_usd"] == pytest.approx(0.15)


def test_session_usage_keeps_child_of_fractional_usage_rollup_parent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    fractional_parent = {
        "byModel": {"m": {"input": {"tokens": 1.9}}},
        "rolledUpFrom": {"ws-child": True},
        "version": 1,
    }
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes(
            {"ws-parent": fractional_parent, "ws-child": _usage_display()}
        )
    )

    totals = agent._summarize_session_usage()

    assert totals is not None
    assert totals["sessions"] == 2
    assert totals["input"] == 10
    assert totals["cost_usd"] == pytest.approx(0.15)


def test_session_usage_keeps_child_for_false_rollup_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    parent = _usage_display()
    parent["rolledUpFrom"] = {"ws-child": False}
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes({"ws-parent": parent, "ws-child": _usage_display()})
    )

    totals = agent._summarize_session_usage()

    assert totals is not None
    assert totals["sessions"] == 2
    assert totals["input"] == 20
    assert totals["cost_usd"] == pytest.approx(0.3)


def test_session_usage_skips_child_for_enriched_rollup_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    parent = _usage_display()
    parent["rolledUpFrom"] = {
        "ws-child": {
            "totalTokens": 142,
            "inputTokens": 10,
            "outputTokens": 20,
            "rolledUpAtMs": 1_000,
        }
    }
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes({"ws-parent": parent, "ws-child": _usage_display()})
    )

    totals = agent._summarize_session_usage()

    assert totals is not None
    assert totals["sessions"] == 1
    assert totals["input"] == 10
    assert totals["cost_usd"] == pytest.approx(0.15)


def test_session_usage_skips_rolled_up_children(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUX_AGENT_REPO_ROOT", str(_repo_root()))
    agent = MuxAgent(logs_dir=tmp_path)
    parent = _usage_display()
    parent["rolledUpFrom"] = {"ws-child": True}
    (tmp_path / MuxAgent._SESSIONS_ARCHIVE_NAME).write_bytes(
        _sessions_archive_bytes({"ws-main": parent, "ws-child": _usage_display()})
    )

    totals = agent._summarize_session_usage()

    assert totals is not None
    assert totals["sessions"] == 1
    assert totals["input"] == 10
    assert totals["cost_usd"] == pytest.approx(0.15)
