#!/usr/bin/env python3
"""Capture redacted environment metadata for an experiment bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def run_command(command: list[str]) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, check=False, timeout=20
        )
    except (OSError, subprocess.SubprocessError) as error:
        return 127, str(error)
    return completed.returncode, (completed.stdout + completed.stderr).strip()


def redact(text: str) -> str:
    """Remove common identity and machine path fields before serialization."""
    result = text
    home = str(Path.home())
    if home:
        result = result.replace(home, "<USER_HOME>")
        result = result.replace(home.replace("\\", "/"), "<USER_HOME>")
    result = re.sub(r"(?i)(?:user(name)?|host(name)?)\s*[:=]\s*[^\s,]+", r"\1=<REDACTED>", result)
    # Absolute paths are not useful for a cross-machine provenance record.
    result = re.sub(r"(?<![A-Za-z0-9_.-])[A-Za-z]:[\\/][^\s,;]+", "<ABS_PATH>", result)
    result = re.sub(r"(?<![A-Za-z0-9_.-])/(?:[^\s,;]+/)+[^\s,;]+", "<ABS_PATH>", result)
    return result


def package_snapshot() -> tuple[str, str]:
    code, output = run_command([sys.executable, "-m", "pip", "freeze"])
    redacted = redact(output)
    return redacted, hashlib.sha256(redacted.encode("utf-8")).hexdigest()


def torch_snapshot() -> dict[str, Any]:
    try:
        import torch  # type: ignore
    except ImportError as error:
        return {"imported": False, "error": str(error)}
    payload: dict[str, Any] = {
        "imported": True,
        "version": getattr(torch, "__version__", None),
        "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if payload["cuda_available"]:
        try:
            payload["device_count"] = torch.cuda.device_count()
            payload["devices"] = [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(torch.cuda.get_device_capability(index)),
                    "memory_mib": round(torch.cuda.get_device_properties(index).total_memory / 2**20, 2),
                }
                for index in range(torch.cuda.device_count())
            ]
        except Exception as error:  # pragma: no cover - driver-dependent
            payload["device_query_error"] = str(error)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    packages, package_hash = package_snapshot()
    nvidia_code, nvidia_output = run_command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    payload = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": "<PYTHON>",
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
        },
        "torch": torch_snapshot(),
        "nvidia_smi": {
            "returncode": nvidia_code,
            "output": redact(nvidia_output),
            "sha256": hashlib.sha256(redact(nvidia_output).encode("utf-8")).hexdigest(),
        },
        "pip_freeze": {
            "sha256": package_hash,
            "lines": packages.splitlines(),
        },
        "redaction": "usernames, hostnames, home directories, and absolute paths are redacted; review before anonymous publication",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
