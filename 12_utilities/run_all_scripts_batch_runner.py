#!/usr/bin/env python3
"""
run_all_python.py
=================
Recursively discovers and sequentially executes every Python script found
under the current working directory, capturing outputs, logging results,
and collecting generated files into organised output folders.

Features:
  - Multiprocessing for fast file discovery
  - Sequential execution (one script at a time, never parallel)
  - Per-script log capture (stdout + stderr → logs/<name>.log)
  - Generated-file detection and collection → outputs/<name>/
  - execution_summary.csv with status, runtime, outputs, errors
  - Progress bar (no external dependencies)
  - Graceful handling of KeyboardInterrupt, missing deps, syntax errors

Usage:
    python run_all_python.py
"""

import csv
import logging
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Directories to ignore during discovery (relative dir names)
EXCLUDED_DIRS: Set[str] = {
    "__pycache__",
    "venv",
    ".venv",
    "env",
    ".env",
    ".git",
    "node_modules",
    "outputs",       # our own output folder
    "logs",          # our own log folder
}

# File extensions we treat as "generated output"
OUTPUT_EXTENSIONS: Tuple[str, ...] = (
    ".png", ".jpg", ".jpeg", ".svg", ".pdf",
    ".eps", ".txt", ".csv", ".dat", ".xvg",
)

# Per-script timeout in seconds (None = no timeout)
SCRIPT_TIMEOUT: Optional[int] = 300  # 5 minutes

# Directories created by this runner
OUTPUTS_DIR = "outputs"
LOGS_DIR = "logs"
SUMMARY_CSV = "execution_summary.csv"
LOG_FILE = "runner.log"

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass
class ScriptResult:
    """Outcome of executing a single Python script."""
    script_path: str
    status: str = "pending"          # success | failed | timeout | error
    returncode: Optional[int] = None
    runtime_seconds: float = 0.0
    output_files: List[str] = field(default_factory=list)
    error_message: str = ""
    log_file: str = ""


# ---------------------------------------------------------------------------
# File discovery (run in pool for speed)
# ---------------------------------------------------------------------------

def _walk_chunk(args: Tuple[str, List[str]]) -> List[str]:
    """Worker: scan a list of subdirectories for *.py files."""
    root, subdirs = args
    found = []
    for subdir in subdirs:
        for dirpath, dirnames, filenames in os.walk(subdir):
            # Prune excluded directories in-place
            dirnames[:] = [d for d in dirnames if d not in EXCLUDED_DIRS]
            for fname in filenames:
                if fname.endswith(".py"):
                    found.append(os.path.join(dirpath, fname))
    return found


def discover_python_files(root: str) -> List[str]:
    """
    Recursively find all *.py files under root, excluding noise dirs.
    Uses a multiprocessing pool to scan top-level subdirectories in parallel.
    """
    root_path = Path(root).resolve()

    # Gather top-level entries to distribute across workers
    top_entries: List[str] = []
    root_py_files: List[str] = []

    try:
        entries = list(root_path.iterdir())
    except PermissionError:
        logger.error("Cannot read root directory: %s", root)
        return []

    for entry in entries:
        if entry.name in EXCLUDED_DIRS:
            continue
        if entry.is_dir():
            top_entries.append(str(entry))
        elif entry.suffix == ".py" and entry.is_file():
            root_py_files.append(str(entry))

    if not top_entries:
        return sorted(root_py_files)

    # Divide subdirectories among workers
    num_workers = max(1, min(multiprocessing.cpu_count(), len(top_entries)))
    chunk_size = max(1, len(top_entries) // num_workers)
    chunks = [
        top_entries[i : i + chunk_size]
        for i in range(0, len(top_entries), chunk_size)
    ]
    tasks = [(root, chunk) for chunk in chunks]

    all_files = list(root_py_files)
    try:
        with multiprocessing.Pool(processes=num_workers) as pool:
            for batch in pool.map(_walk_chunk, tasks):
                all_files.extend(batch)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Multiprocessing discovery failed (%s); falling back to serial scan.", exc)
        # Serial fallback
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in EXCLUDED_DIRS]
            for fname in filenames:
                if fname.endswith(".py"):
                    all_files.append(os.path.join(dirpath, fname))

    return sorted(set(all_files))


# ---------------------------------------------------------------------------
# Modified-only filter
# ---------------------------------------------------------------------------

def filter_modified_only(py_files: List[str]) -> List[str]:
    """
    Return only scripts that have a companion .bak file, which is the
    signature left by update_plot_fonts.py to indicate the file was changed.

    E.g.  /path/to/01_hotspot_landscape.py   is included only if
          /path/to/01_hotspot_landscape.py.bak  exists alongside it.
    """
    modified = [f for f in py_files if Path(f + ".bak").exists()]
    skipped  = len(py_files) - len(modified)
    logger.info(
        "Modified-only filter: %d script(s) have a .bak → will run those; "
        "%d script(s) without .bak skipped.",
        len(modified),
        skipped,
    )
    return modified


# ---------------------------------------------------------------------------
# Snapshot helpers for output-file detection
# ---------------------------------------------------------------------------

def snapshot_files(directory: str) -> Dict[str, float]:
    """
    Return a dict of {filepath: mtime} for all files with OUTPUT_EXTENSIONS
    found recursively under directory.
    Skips our own output/log directories.
    """
    snap: Dict[str, float] = {}
    for dirpath, dirnames, filenames in os.walk(directory):
        dirnames[:] = [d for d in dirnames if d not in {OUTPUTS_DIR, LOGS_DIR, "__pycache__"}]
        for fname in filenames:
            if any(fname.lower().endswith(ext) for ext in OUTPUT_EXTENSIONS):
                fpath = os.path.join(dirpath, fname)
                try:
                    snap[fpath] = os.path.getmtime(fpath)
                except OSError:
                    pass
    return snap


def detect_new_files(before: Dict[str, float], after: Dict[str, float]) -> List[str]:
    """Return files that are new or have been modified since before snapshot."""
    new_files = []
    for fpath, mtime in after.items():
        if fpath not in before or mtime > before[fpath] + 0.01:
            new_files.append(fpath)
    return sorted(new_files)


# ---------------------------------------------------------------------------
# Output collection
# ---------------------------------------------------------------------------

def collect_outputs(script_path: str, new_files: List[str], outputs_root: str) -> List[str]:
    """
    Copy newly generated files into outputs/<script_stem>/
    Returns list of destination paths.
    """
    if not new_files:
        return []

    script_stem = Path(script_path).stem
    dest_dir = Path(outputs_root) / script_stem
    dest_dir.mkdir(parents=True, exist_ok=True)

    collected = []
    for src in new_files:
        dst = dest_dir / Path(src).name
        # Handle name collisions
        if dst.exists():
            base = dst.stem
            ext = dst.suffix
            counter = 1
            while dst.exists():
                dst = dest_dir / f"{base}_{counter}{ext}"
                counter += 1
        try:
            shutil.copy2(src, dst)
            collected.append(str(dst))
            logger.debug("  Collected: %s -> %s", src, dst)
        except OSError as exc:
            logger.warning("  Could not copy %s: %s", src, exc)
    return collected


# ---------------------------------------------------------------------------
# Progress bar (no external dependencies)
# ---------------------------------------------------------------------------

def _progress_bar(current: int, total: int, width: int = 50) -> str:
    """Return a simple ASCII progress bar string."""
    if total == 0:
        return "[" + "-" * width + "] 0/0"
    filled = int(width * current / total)
    bar = "█" * filled + "░" * (width - filled)
    pct = 100 * current // total
    return f"[{bar}] {current}/{total} ({pct}%)"


def _print_progress(current: int, total: int, script_name: str):
    """Overwrite the current line with a progress bar."""
    bar = _progress_bar(current, total)
    label = script_name[-40:].ljust(40)  # truncate long names
    line = f"\r{bar}  {label}"
    sys.stdout.write(line)
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Single-script execution
# ---------------------------------------------------------------------------

def run_script(
    script_path: str,
    logs_dir: str,
    outputs_dir: str,
    root: str,
    script_index: int,
    total: int,
) -> ScriptResult:
    """
    Execute one Python script as a subprocess.
    Captures stdout+stderr, detects output files, collects them.
    Never raises — all errors are caught and recorded.
    """
    result = ScriptResult(script_path=script_path)
    script_name = Path(script_path).stem
    log_path = Path(logs_dir) / f"{script_name}.log"
    result.log_file = str(log_path)

    # Update progress bar
    _print_progress(script_index, total, Path(script_path).name)

    # Snapshot before execution
    before_snap = snapshot_files(root)

    # Run the script
    start_time = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=SCRIPT_TIMEOUT,
            cwd=Path(script_path).parent,  # run from script's own directory
        )
        elapsed = time.monotonic() - start_time
        result.runtime_seconds = round(elapsed, 3)
        result.returncode = proc.returncode

        # Write log
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write(f"Script: {script_path}\n")
            fh.write(f"Return code: {proc.returncode}\n")
            fh.write(f"Runtime: {elapsed:.3f}s\n")
            fh.write("\n--- STDOUT ---\n")
            fh.write(proc.stdout or "(empty)\n")
            fh.write("\n--- STDERR ---\n")
            fh.write(proc.stderr or "(empty)\n")

        if proc.returncode == 0:
            result.status = "success"
        else:
            result.status = "failed"
            # Extract meaningful error from stderr (last 5 non-blank lines)
            err_lines = [l for l in (proc.stderr or "").splitlines() if l.strip()]
            result.error_message = "\n".join(err_lines[-5:]) if err_lines else f"Exit code {proc.returncode}"

    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - start_time
        result.runtime_seconds = round(elapsed, 3)
        result.status = "timeout"
        result.error_message = f"Timed out after {SCRIPT_TIMEOUT}s"
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write(f"Script: {script_path}\nTimeout after {SCRIPT_TIMEOUT}s\n")

    except FileNotFoundError:
        elapsed = time.monotonic() - start_time
        result.runtime_seconds = round(elapsed, 3)
        result.status = "error"
        result.error_message = "Python interpreter not found or script missing"
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write(result.error_message + "\n")

    except Exception as exc:  # noqa: BLE001
        elapsed = time.monotonic() - start_time
        result.runtime_seconds = round(elapsed, 3)
        result.status = "error"
        result.error_message = str(exc)
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write(f"Unexpected error: {exc}\n")

    # Detect and collect generated files
    after_snap = snapshot_files(root)
    new_files = detect_new_files(before_snap, after_snap)
    collected = collect_outputs(script_path, new_files, outputs_dir)
    result.output_files = collected

    return result


# ---------------------------------------------------------------------------
# CSV report
# ---------------------------------------------------------------------------

def write_summary_csv(results: List[ScriptResult], csv_path: str):
    """Write execution_summary.csv."""
    fieldnames = [
        "script_path",
        "status",
        "returncode",
        "runtime_seconds",
        "output_files",
        "error_message",
        "log_file",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "script_path": r.script_path,
                "status": r.status,
                "returncode": r.returncode if r.returncode is not None else "",
                "runtime_seconds": r.runtime_seconds,
                "output_files": "; ".join(r.output_files),
                "error_message": r.error_message.replace("\n", " | "),
                "log_file": r.log_file,
            })
    logger.info("Summary written to %s", csv_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    root = os.getcwd()
    logger.info("Root directory: %s", root)

    # ------------------------------------------------------------------
    # Prepare output directories
    # ------------------------------------------------------------------
    outputs_dir = os.path.join(root, OUTPUTS_DIR)
    logs_dir = os.path.join(root, LOGS_DIR)
    Path(outputs_dir).mkdir(parents=True, exist_ok=True)
    Path(logs_dir).mkdir(parents=True, exist_ok=True)
    logger.info("Outputs directory: %s", outputs_dir)
    logger.info("Logs directory   : %s", logs_dir)

    # ------------------------------------------------------------------
    # Discover Python files
    # ------------------------------------------------------------------
    logger.info("Discovering Python files (multiprocessing) …")
    py_files = discover_python_files(root)

    # Exclude this runner script itself
    this_script = os.path.abspath(__file__)
    py_files = [f for f in py_files if os.path.abspath(f) != this_script]

    logger.info("Found %d Python file(s) to execute", len(py_files))

    if not py_files:
        logger.warning("No Python files found. Exiting.")
        return

    # ------------------------------------------------------------------
    # Ask whether to run only font-modified scripts
    # ------------------------------------------------------------------
    while True:
        ans = input(
            f"\nFound {len(py_files)} script(s).\n"
            "Run only scripts modified by update_plot_fonts.py "
            "(i.e. those with a .bak file)? (y/n): "
        ).strip().lower()
        if ans in ("y", "n"):
            break
        print("  Please enter 'y' or 'n'.")

    if ans == "y":
        py_files = filter_modified_only(py_files)
        if not py_files:
            logger.warning("No modified scripts found (no .bak files). Exiting.")
            return

    print(f"\nRunning {len(py_files)} script(s) …\n")

    # ------------------------------------------------------------------
    # Sequential execution loop
    # ------------------------------------------------------------------
    results: List[ScriptResult] = []
    try:
        for idx, script_path in enumerate(py_files, 1):
            result = run_script(
                script_path=script_path,
                logs_dir=logs_dir,
                outputs_dir=outputs_dir,
                root=root,
                script_index=idx,
                total=len(py_files),
            )
            results.append(result)

            # Log status on a new line so progress bar is preserved
            status_icon = {
                "success": "✓",
                "failed": "✗",
                "timeout": "⏱",
                "error": "!",
            }.get(result.status, "?")
            logger.info(
                "[%d/%d] %s %s  (%.2fs, %d output(s))",
                idx,
                len(py_files),
                status_icon,
                Path(script_path).name,
                result.runtime_seconds,
                len(result.output_files),
            )

    except KeyboardInterrupt:
        print("\n\n[Interrupted by user — writing partial summary …]")
        logger.warning("KeyboardInterrupt received — partial results will be saved.")

    # Move to new line after progress bar
    print()

    # ------------------------------------------------------------------
    # Write CSV summary
    # ------------------------------------------------------------------
    csv_path = os.path.join(root, SUMMARY_CSV)
    write_summary_csv(results, csv_path)

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    total = len(results)
    n_success = sum(1 for r in results if r.status == "success")
    n_failed = sum(1 for r in results if r.status in ("failed", "timeout", "error"))
    n_outputs = sum(len(r.output_files) for r in results)

    print("\n" + "=" * 60)
    print("  FINAL SUMMARY")
    print("=" * 60)
    print(f"  Total scripts     : {total}")
    print(f"  Successful        : {n_success}")
    print(f"  Failed/Error      : {n_failed}")
    print(f"  Outputs collected : {n_outputs}")
    print(f"\n  Outputs in        : {outputs_dir}")
    print(f"  Logs in           : {logs_dir}")
    print(f"  Summary CSV       : {csv_path}")
    print(f"  Runner log        : {LOG_FILE}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    # Required on Windows for multiprocessing
    multiprocessing.freeze_support()
    main()