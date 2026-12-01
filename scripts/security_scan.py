"""Run Semgrep with UTF-8 output and a failing exit status for findings or errors."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="latest", help="Report suffix (letters, digits, dots, underscores, hyphens).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional directory to persist JSON/log output.")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.label):
        parser.error("Invalid report label.")
    executable = shutil.which("semgrep")
    if not executable:
        print("Semgrep is not installed. Install it with: uv tool install semgrep")
        return 2
    with ExitStack() as stack:
        if args.output_dir is not None:
            destination = args.output_dir
            destination.mkdir(parents=True, exist_ok=True)
        else:
            destination = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="vietlabor-semgrep-")))
        report = destination / f"semgrep-{args.label}.json"
        log = destination / f"semgrep-{args.label}.log"
        # Remove only our previous report, so failed runs cannot reuse stale success.
        report.unlink(missing_ok=True)
        command = [executable, "scan", "--error", "--strict", "--metrics", "off", "--disable-version-check",
                   "--timeout", "30", "--json-output", str(report)]
        for config in ("p/python", "p/javascript", "p/security-audit", "config/security.semgrep.yml"):
            command.extend(["--config", config])
        for directory in (".venv", "data", "storage", "build", "dist", "tmp"):
            command.extend(["--exclude", directory])
        command.append(".")
        environment = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        with log.open("w", encoding="utf-8") as handle:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT, check=False)
        try:
            scan = json.loads(report.read_text(encoding="utf-8"))
            findings = scan["results"]
            errors = scan["errors"]
            count = len(scan["paths"]["scanned"])
        except (OSError, ValueError, KeyError, TypeError):
            print(f"Scan did not produce a valid report. See {log}")
            return 2
        print(f"Semgrep: {len(findings)} findings, {len(errors)} scan errors, {count} files scanned.")
        if args.output_dir is not None:
            print(f"JSON: {report}\nLog: {log}")
        for finding in findings:
            print(f"  {finding['path']}:{finding['start']['line']} {finding['check_id']}")
        if errors or result.returncode not in {0, 1}:
            return 2
        return 1 if findings or result.returncode else 0


if __name__ == "__main__":
    raise SystemExit(main())
