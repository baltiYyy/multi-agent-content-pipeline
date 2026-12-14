"""Run real CLI subprocesses offline, verify exit codes and save execution evidence."""

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="以子进程验证 CLI 出口状态")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "cli_latest")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    cases = [
        ("pass", "succeeded", 0, [], None),
        ("reject_once", "succeeded", 0, ["--scenario", "reject_once"], None),
        (
            "review_limit",
            "failed",
            1,
            ["--scenario", "always_reject", "--on-review-limit", "fail"],
            None,
        ),
        ("human_wait", "awaiting_human", 2, ["--scenario", "always_reject"], None),
        (
            "human_approve",
            "succeeded",
            0,
            ["--scenario", "always_reject", "--interactive"],
            '{"action":"approve","reviewer":"cli-test"}\n',
        ),
        (
            "human_abort",
            "cancelled",
            1,
            ["--scenario", "always_reject", "--interactive"],
            '{"action":"abort","reviewer":"cli-test"}\n',
        ),
        (
            "dynamic_review_limit",
            "succeeded",
            0,
            ["--duration", "180"],
            None,
        ),
        (
            "manual_review_limit",
            "failed",
            1,
            [
                "--duration",
                "120",
                "--max-review-attempts",
                "2",
                "--scenario",
                "always_reject",
                "--on-review-limit",
                "fail",
            ],
            None,
        ),
    ]
    evidence = []
    for name, expected_status, expected_code, options, stdin in cases:
        case_env = environment.copy()
        cwd = ROOT
        if name == "dynamic_review_limit":
            # Exercise recommendation independently of local .env overrides.
            cwd = args.output_dir
            case_env.pop("MAX_REVIEW_ATTEMPTS", None)
            case_env.update(REVIEW_BUDGET_FORMULA="{}", MAX_VIDEO_SECONDS="1800")
        output = args.output_dir / f"cli_{name}.json"
        command = [
            sys.executable,
            "-m",
            "content_pipeline",
            "run",
            "--category",
            "科技",
            "--llm-mode",
            "mock",
            "--search-mode",
            "mock",
            "--output",
            str(output),
            *options,
        ]
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=case_env,
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=45,
            check=False,
        )
        state = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
        passed = completed.returncode == expected_code and state.get("status") == expected_status
        budget = state.get("execution", {}).get("budget", {})
        if name == "dynamic_review_limit":
            passed = (
                passed
                and budget.get("recommended_review_attempts") == 6
                and budget.get("max_review_attempts") == 6
            )
        if name == "manual_review_limit":
            passed = (
                passed
                and budget.get("max_review_attempts") == 2
                and state.get("review_attempts") == 2
                and state.get("review_stop_reason") == "review_limit"
            )
        evidence.append(
            {
                "case": name,
                "command": ["python", *command[1:]],
                "expected_exit_code": expected_code,
                "exit_code": completed.returncode,
                "status": state.get("status"),
                "review_attempts": state.get("review_attempts"),
                "review_limit": budget.get("max_review_attempts"),
                "recommended_review_limit": budget.get("recommended_review_attempts"),
                "passed": passed,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            }
        )
        print(f"{name}: {'PASS' if passed else 'FAIL'} (exit={completed.returncode})")
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "mock",
        "cases": evidence,
        "passed": all(c["passed"] for c in evidence),
    }
    (args.output_dir / "cli_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
