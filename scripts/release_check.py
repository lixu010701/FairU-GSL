#!/usr/bin/env python3
"""Check an extracted anonymous release tree before uploading it.

The checker is intentionally independent of PyTorch.  It validates the safe
file boundary, catches credentials and machine-identifying metadata, and
checks the paper protocol manifests.  A clean result means that the tree is
safe to inspect further; it does not certify numerical reproduction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit


FORBIDDEN_DIRS = {
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".venv", "venv", ".conda", ".idea", ".vscode", "entropy", "tuning_runs",
}
FORBIDDEN_SUFFIXES = {
    ".pyc", ".pyo", ".so", ".zip", ".tar", ".gz", ".pt", ".pth", ".ckpt",
    ".bin", ".npy", ".npz", ".pkl", ".pickle", ".joblib", ".sqlite", ".log",
}
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
ABSOLUTE_PATH_RE = re.compile(
    r"(?:\b[A-Za-z]:[\\/]|\\\\[^\\/\s]+[\\/][^\s]+|"
    r"(?<![A-Za-z0-9_.-])/(?:home|Users|root|workspace|mnt|tmp|scratch|data|work|opt)(?:/|\b))"
)
SECRET_RE = re.compile(
    r"(?i)(?:ssh\s+-p\s+\d+|password\s*[:=]|passwd\s*[:=]|token\s*[:=]|api[_-]?key\s*[:=])"
)
REMOTE_RE = re.compile(r"(?i)(?:git@|https?://(?:www\.)?github\.com/|anonymous\.4open\.science)")
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def error_detail(error: Exception) -> str:
    """Return a useful diagnostic without embedding a local file path."""
    if isinstance(error, OSError):
        return f"{type(error).__name__}: {error.strerror or 'file operation failed'}"
    return f"{type(error).__name__}: {error}"


def scan_files(root: Path) -> tuple[list[Path], list[dict[str, Any]]]:
    files: list[Path] = []
    findings: list[dict[str, Any]] = []
    for current, dirs, names in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        kept_dirs = []
        for name in sorted(dirs):
            path = current_path / name
            if name in FORBIDDEN_DIRS:
                findings.append({"severity": "error", "kind": "forbidden_directory", "path": path.relative_to(root).as_posix()})
                continue
            if path.is_symlink():
                target = path.resolve()
                try:
                    target.relative_to(root)
                except ValueError:
                    findings.append({"severity": "error", "kind": "escaping_symlink", "path": path.relative_to(root).as_posix(), "target": str(target)})
                    continue
            kept_dirs.append(name)
        dirs[:] = kept_dirs
        for name in sorted(names):
            path = current_path / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                target = path.resolve()
                try:
                    target.relative_to(root)
                except ValueError:
                    findings.append({"severity": "error", "kind": "escaping_symlink", "path": relative, "target": str(target)})
                continue
            files.append(path)
            parts = path.relative_to(root).parts
            if "results" in parts and path.name != "README.md":
                findings.append({"severity": "error", "kind": "generated_results_file", "path": relative})
            if "artifacts" in parts and path.name != "README.md" and "protocol" not in parts:
                findings.append({"severity": "error", "kind": "unreviewed_artifact_file", "path": relative})
            if path.suffix.lower() in FORBIDDEN_SUFFIXES:
                findings.append({"severity": "error", "kind": "forbidden_file_type", "path": relative})
            if path.name.lower() in {".env", "id_rsa", "id_ed25519", "known_hosts"}:
                findings.append({"severity": "error", "kind": "credential_file", "path": relative})
    return files, findings


def scan_text(root: Path, files: list[Path], findings: list[dict[str, Any]]) -> None:
    text_suffixes = {".md", ".py", ".json", ".jsonl", ".txt", ".csv", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".sh", ".ps1"}
    for path in files:
        if path.suffix.lower() not in text_suffixes:
            continue
        relative = path.relative_to(root).as_posix()
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            findings.append({
                "severity": "error", "kind": "unreadable_text_file",
                "path": relative, "detail": error_detail(error),
            })
            continue
        # Avoid treating scanners themselves as findings: their regexes
        # contain the patterns being searched for by design.
        if path.name in {"release_check.py", "validate_artifact.py"}:
            continue
        if EMAIL_RE.search(content):
            findings.append({"severity": "error", "kind": "email", "path": relative})
        if ABSOLUTE_PATH_RE.search(content):
            findings.append({"severity": "error", "kind": "absolute_path", "path": relative})
        if SECRET_RE.search(content):
            findings.append({"severity": "error", "kind": "credential_pattern", "path": relative})
        # Public citations and the declared anonymous URL are expected in a
        # README.  Restrict this warning to Git-style configuration files,
        # where a remote can disclose the author's repository or identity.
        if REMOTE_RE.search(content) and path.name in {".gitconfig", "config"}:
            findings.append({"severity": "warning", "kind": "repository_metadata_or_external_url", "path": relative})


def check_markdown_links(root: Path, files: list[Path], findings: list[dict[str, Any]]) -> None:
    """Check relative Markdown links in the extracted upload tree.

    External URLs and fragment-only links are intentionally left to the host
    browser.  Relative links are resolved against the document, URL-decoded,
    and required to stay inside the release root; this catches omitted files
    in a code-only staging without attempting network access.
    """
    for path in files:
        if path.suffix.lower() != ".md":
            continue
        relative = path.relative_to(root).as_posix()
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            findings.append({
                "severity": "error", "kind": "unreadable_markdown",
                "path": relative, "detail": error_detail(error),
            })
            continue
        for raw_target in MARKDOWN_LINK_RE.findall(content):
            target = raw_target.strip()
            # Markdown permits an optional quoted title after the destination.
            # The release documents do not currently use titles, but handling
            # the common form avoids resolving the title as part of the path.
            if target.startswith("<") and ">" in target:
                target = target[1:target.index(">")]
            else:
                target = target.split(None, 1)[0]
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc or target.startswith(("//", "mailto:")):
                continue
            if not parsed.path:
                continue
            decoded_path = unquote(parsed.path)
            resolved = (path.parent / decoded_path).resolve()
            try:
                resolved.relative_to(root)
            except ValueError:
                findings.append({
                    "severity": "error",
                    "kind": "markdown_link_escapes_release",
                    "path": relative,
                    "target": raw_target,
                })
                continue
            if not resolved.exists():
                findings.append({
                    "severity": "error",
                    "kind": "broken_markdown_link",
                    "path": relative,
                    "target": raw_target,
                })


def check_protocol(root: Path, findings: list[dict[str, Any]]) -> dict[str, Any]:
    protocol = root / "protocol"
    required = (
        "README.md", "table2_manifest.json", "table2_reference.csv",
        "table3_expected.json", "table3_input_template.csv",
        "table4_manifest.json", "table4_reference.csv",
        "table5_manifest.json", "table5_reference.csv", "table2_raw_schema.json",
    )
    for name in required:
        if not (protocol / name).is_file():
            findings.append({"severity": "error", "kind": "missing_protocol_file", "path": f"protocol/{name}"})
    stats: dict[str, Any] = {}
    try:
        manifest = json.loads((protocol / "table2_manifest.json").read_text(encoding="utf-8"))
        cells = manifest.get("cells", [])
        stats["table2_cells"] = len(cells)
        stats["table2_feasible"] = sum(cell.get("status") == "feasible" for cell in cells)
        if len(cells) != 48 or stats["table2_feasible"] != 43:
            findings.append({"severity": "error", "kind": "table2_matrix_count", "observed": stats})
        expected_pairs = {
            (str(cell.get("dataset")), str(cell.get("backbone"))): str(cell.get("status"))
            for cell in cells
        }
        with (protocol / "table2_reference.csv").open(encoding="utf-8", newline="") as stream:
            reference_pairs = {
                (str(row.get("dataset")), str(row.get("backbone"))): str(row.get("status"))
                for row in csv.DictReader(stream)
            }
        if expected_pairs != reference_pairs:
            findings.append({"severity": "error", "kind": "table2_manifest_reference_mismatch"})
    except (OSError, UnicodeError, json.JSONDecodeError, AttributeError, TypeError) as error:
        findings.append({
            "severity": "error", "kind": "invalid_table2_protocol",
            "path": "protocol/table2_manifest.json", "detail": error_detail(error),
        })
    try:
        with (protocol / "table2_reference.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        stats["table2_reference_rows"] = len(rows)
        if len(rows) != 48:
            findings.append({"severity": "error", "kind": "table2_reference_count", "observed": len(rows)})
        for row in rows:
            if row.get("status") == "feasible":
                for metric in ("acc", "auc", "f1", "sp", "eo"):
                    if row.get(f"{metric}_ungsl") in (None, "") or row.get(f"{metric}_fairu") in (None, ""):
                        findings.append({"severity": "error", "kind": "table2_missing_metric", "pair": f"{row.get('dataset')}__{row.get('backbone')}", "metric": metric})
    except (OSError, UnicodeError, csv.Error) as error:
        findings.append({
            "severity": "error", "kind": "invalid_table2_reference",
            "path": "protocol/table2_reference.csv", "detail": error_detail(error),
        })

    # Derive the reference contract from the manifests instead of hard-coding
    # row counts that become stale when the manuscript's table changes.
    for table, item_key, csv_key in (
        ("table4", "methods", "method"),
        ("table5", "variants", "variant"),
    ):
        manifest_path = protocol / f"{table}_manifest.json"
        reference_path = protocol / f"{table}_reference.csv"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_rows = [
                (str(row["dataset"]), str(item))
                for row in manifest["rows"] for item in row[item_key]
            ]
            if not expected_rows:
                raise ValueError("manifest contains no reference rows")
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            findings.append({
                "severity": "error", "kind": "invalid_reference_manifest",
                "path": f"protocol/{table}_manifest.json", "detail": error_detail(error),
            })
            continue
        try:
            with reference_path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        except (OSError, UnicodeError, csv.Error) as error:
            findings.append({
                "severity": "error", "kind": "invalid_reference_csv",
                "path": f"protocol/{table}_reference.csv", "detail": error_detail(error),
            })
            continue
        observed_rows = [(str(row.get("dataset")), str(row.get(csv_key))) for row in rows]
        stats[f"{table}_reference_rows"] = len(rows)
        if observed_rows != expected_rows:
            findings.append({
                "severity": "error", "kind": "reference_manifest_mismatch",
                "path": f"protocol/{table}_reference.csv",
                "expected": len(expected_rows), "observed": len(rows),
            })
        for row_number, row in enumerate(rows, start=2):
            if row.get("status") != "reference":
                findings.append({
                    "severity": "error", "kind": "reference_status",
                    "path": f"protocol/{table}_reference.csv", "line": row_number,
                })
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="release tree to inspect")
    parser.add_argument("--report", type=Path, help="write JSON report")
    parser.add_argument("--allow-git", action="store_true", help="do not fail on a .git directory (for local diagnostics only)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"release root is not a directory: {root}")
    files, findings = scan_files(root)
    if args.allow_git:
        findings = [item for item in findings if not (item.get("kind") == "forbidden_directory" and str(item.get("path", "")).split("/")[0] == ".git")]
    scan_text(root, files, findings)
    check_markdown_links(root, files, findings)
    for required in ("README.md", "LICENSE", "protocol/README.md"):
        if not (root / required).is_file():
            findings.append({"severity": "error", "kind": "missing_required_file", "path": required})
    protocol_stats = check_protocol(root, findings)
    errors = [item for item in findings if item.get("severity") == "error"]
    report = {
        "schema_version": 1,
        "root": ".",
        "file_count": len(files),
        "protocol": protocol_stats,
        "status": "fail" if errors else "pass",
        "findings": findings,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if errors:
        print("Release check failed:")
        for item in findings:
            print("- " + json.dumps(item, sort_keys=True))
        return 1
    print(f"Release check passed: {len(files)} files; protocol manifests and reference counts are valid.")
    if any(item.get("severity") == "warning" for item in findings):
        print("Warnings:")
        for item in findings:
            if item.get("severity") == "warning":
                print("- " + json.dumps(item, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
