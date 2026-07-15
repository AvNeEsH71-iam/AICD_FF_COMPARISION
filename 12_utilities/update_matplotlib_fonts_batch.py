#!/usr/bin/env python3
"""
update_plot_fonts.py
====================
Recursively scans a project directory for Python plotting scripts,
detects matplotlib font/title settings, optionally removes plot titles,
and updates all font sizes to a user-specified value.

Features:
  - AST-based safe parsing
  - Backup creation (.bak files)
  - Detailed font_update_report.txt
  - Multiprocessing for fast file scanning
  - Graceful error handling (never aborts on a single file failure)
  - Logging to console and log file

Usage:
    python update_plot_fonts.py
"""

import ast
import copy
import logging
import multiprocessing
import os
import re
import shutil
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
LOG_FILE = "font_update.log"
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
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FileResult:
    """Holds the outcome of processing a single Python file."""
    path: str
    scanned: bool = False
    modified: bool = False
    skipped: bool = False
    failed: bool = False
    error: str = ""
    changes: List[str] = field(default_factory=list)
    titles_removed: List[str] = field(default_factory=list)
    titles_modified: List[str] = field(default_factory=list)
    fonts_updated: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Matplotlib detection helpers
# ---------------------------------------------------------------------------

# Functions whose 'fontsize' keyword we want to update/insert
FONT_KEYWORD_FUNCTIONS = {
    # (module_or_obj_name, method_name) — empty string = bare plt call
    "xlabel", "ylabel", "zlabel", "title", "suptitle",
    "legend", "tick_params", "clabel", "colorbar",
    "set_xlabel", "set_ylabel", "set_zlabel", "set_title",
    "annotate", "text", "figtext",
    "set_tick_params",
}

# Title-related calls we want to remove when requested
TITLE_FUNCTIONS = {"title", "set_title", "suptitle"}

# rcParams / rc keys that are font-size related
RC_FONT_KEYS = {
    "font.size",
    "axes.titlesize",
    "axes.labelsize",
    "xtick.labelsize",
    "ytick.labelsize",
    "legend.fontsize",
    "legend.title_fontsize",
    "figure.titlesize",
}


def _is_matplotlib_import(tree: ast.Module) -> bool:
    """Return True if the file imports matplotlib or pyplot in any form."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "matplotlib" in alias.name:
                    return True
        elif isinstance(node, ast.ImportFrom):
            if node.module and "matplotlib" in node.module:
                return True
    return False


# ---------------------------------------------------------------------------
# AST transformer
# ---------------------------------------------------------------------------

class FontUpdater(ast.NodeTransformer):
    """
    AST transformer that:
      1. Removes (or stubs out) title calls if requested.
      2. Updates / inserts fontsize= in known plotting calls.
      3. Updates rcParams font-size assignments.
    """

    def __init__(
        self,
        font_size: int,
        remove_titles: bool,
        result: FileResult,
    ):
        self.font_size = font_size
        self.remove_titles = remove_titles
        self.result = result
        self._nodes_to_remove: set = set()  # ids of Expr nodes to replace with Pass

    # ------------------------------------------------------------------
    # Helper: check whether a Call node targets one of our known functions
    # ------------------------------------------------------------------
    @staticmethod
    def _call_name(node: ast.Call) -> Optional[str]:
        """
        Return the bare function/method name from a Call node, or None.
        E.g.  plt.xlabel(...)  -> 'xlabel'
              ax.set_title(...) -> 'set_title'
              fig.suptitle(...) -> 'suptitle'
              xlabel(...)       -> 'xlabel'
        """
        func = node.func
        if isinstance(func, ast.Attribute):
            return func.attr
        if isinstance(func, ast.Name):
            return func.id
        return None

    # ------------------------------------------------------------------
    # Helper: update or insert fontsize keyword
    # ------------------------------------------------------------------
    def _update_fontsize_kw(self, node: ast.Call, context_label: str) -> bool:
        """
        Modify node in-place: set fontsize= to self.font_size.
        Returns True if anything changed.
        """
        changed = False
        for kw in node.keywords:
            if kw.arg == "fontsize":
                old_val = ast.unparse(kw.value) if hasattr(ast, "unparse") else "?"
                kw.value = ast.Constant(value=self.font_size)
                self.result.fonts_updated.append(
                    f"  Updated fontsize {old_val} -> {self.font_size} in {context_label}"
                )
                changed = True
                break
        if not changed:
            # Insert fontsize= keyword
            node.keywords.append(
                ast.keyword(arg="fontsize", value=ast.Constant(value=self.font_size))
            )
            self.result.fonts_updated.append(
                f"  Inserted fontsize={self.font_size} in {context_label}"
            )
            changed = True
        return changed

    # ------------------------------------------------------------------
    # Visit Expr nodes (statements like plt.title(...))
    # ------------------------------------------------------------------
    def visit_Expr(self, node: ast.Expr) -> ast.AST:
        """Handle expression statements that are function calls."""
        self.generic_visit(node)  # recurse first

        if not isinstance(node.value, ast.Call):
            return node

        call = node.value
        name = self._call_name(call)
        if name is None:
            return node

        # --- Title removal ---
        if self.remove_titles and name in TITLE_FUNCTIONS:
            raw = ast.unparse(call) if hasattr(ast, "unparse") else name + "(...)"
            self.result.titles_removed.append(f"  Removed: {raw}")
            # Replace with Pass statement
            return ast.Pass()

        # --- Font size update for eligible plotting calls ---
        if name in FONT_KEYWORD_FUNCTIONS and name not in TITLE_FUNCTIONS:
            label = ast.unparse(call)[:80] if hasattr(ast, "unparse") else name + "(...)"
            self._update_fontsize_kw(call, label)

        # Also handle titles that remain (not removed) — update their fontsize too
        if name in TITLE_FUNCTIONS and not self.remove_titles:
            label = ast.unparse(call)[:80] if hasattr(ast, "unparse") else name + "(...)"
            self._update_fontsize_kw(call, label)
            self.result.titles_modified.append(f"  Font updated in title call: {label}")

        return node

    # ------------------------------------------------------------------
    # Visit assignments: plt.rcParams[...] = ... and plt.rcParams.update(...)
    # ------------------------------------------------------------------
    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        """Handle rcParams[key] = value assignments."""
        self.generic_visit(node)

        # Pattern: something["font.size"] = X  or rcParams['axes.labelsize'] = X
        for target in node.targets:
            if isinstance(target, ast.Subscript):
                # Check key is a font-size RC key
                key_node = target.slice
                # Python 3.9+ slice is the value directly; older wraps in Index
                if isinstance(key_node, ast.Index):
                    key_node = key_node.value  # type: ignore[attr-defined]
                if isinstance(key_node, ast.Constant) and key_node.value in RC_FONT_KEYS:
                    old_val = ast.unparse(node.value) if hasattr(ast, "unparse") else "?"
                    node.value = ast.Constant(value=self.font_size)
                    label = f"rcParams['{key_node.value}'] = {self.font_size}"
                    self.result.fonts_updated.append(f"  Updated {label} (was {old_val})")

        return node

    # ------------------------------------------------------------------
    # Visit Calls (catch rcParams.update({...}) and matplotlib.rc(...))
    # ------------------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Handle rcParams.update({...}) and matplotlib.rc(...)."""
        self.generic_visit(node)

        name = self._call_name(node)

        # rcParams.update({'font.size': X, ...})
        if name == "update":
            for arg in node.args:
                if isinstance(arg, ast.Dict):
                    self._patch_rc_dict(arg)

        # matplotlib.rc('axes', labelsize=X) or rc('font', size=X)
        if name == "rc":
            # First arg is the group; remaining are kwargs
            for kw in node.keywords:
                full_key = None
                if node.args and isinstance(node.args[0], ast.Constant):
                    group = node.args[0].value
                    full_key = f"{group}.{kw.arg}"
                if full_key in RC_FONT_KEYS or kw.arg in ("size", "labelsize", "titlesize"):
                    old_val = ast.unparse(kw.value) if hasattr(ast, "unparse") else "?"
                    kw.value = ast.Constant(value=self.font_size)
                    self.result.fonts_updated.append(
                        f"  Updated rc('{full_key or kw.arg}') {old_val} -> {self.font_size}"
                    )

        return node

    def _patch_rc_dict(self, dict_node: ast.Dict):
        """Patch font-size keys inside a dict literal."""
        for k, v in zip(dict_node.keys, dict_node.values):
            if isinstance(k, ast.Constant) and k.value in RC_FONT_KEYS:
                old_val = ast.unparse(v) if hasattr(ast, "unparse") else "?"
                idx = dict_node.values.index(v)
                dict_node.values[idx] = ast.Constant(value=self.font_size)
                self.result.fonts_updated.append(
                    f"  Updated dict key '{k.value}' {old_val} -> {self.font_size}"
                )


# ---------------------------------------------------------------------------
# Regex-based fallback for files that fail AST parsing
# ---------------------------------------------------------------------------

def _regex_update_source(
    source: str,
    font_size: int,
    remove_titles: bool,
    result: FileResult,
) -> str:
    """
    Simpler regex-based pass applied when AST parsing fails (e.g. syntax errors).
    This is best-effort and less precise than AST manipulation.
    """
    lines_out = []
    for line in source.splitlines(keepends=True):
        stripped = line.lstrip()

        # Remove title calls
        if remove_titles:
            for pat in (
                r"plt\.title\s*\(",
                r"ax\w*\.set_title\s*\(",
                r"fig\w*\.suptitle\s*\(",
                r"axes\w*\.set_title\s*\(",
                r"figure\w*\.suptitle\s*\(",
            ):
                if re.search(pat, stripped):
                    result.titles_removed.append(f"  Regex-removed title line: {stripped.rstrip()}")
                    indent = line[: len(line) - len(line.lstrip())]
                    line = indent + "pass  # title removed\n"
                    break

        # Update existing fontsize= values
        new_line, n = re.subn(
            r"(fontsize\s*=\s*)(\d+(?:\.\d+)?|['\"][\w.]+['\"])",
            rf"\g<1>{font_size}",
            line,
        )
        if n:
            result.fonts_updated.append(f"  Regex-updated fontsize in: {stripped.rstrip()}")
            line = new_line

        lines_out.append(line)

    return "".join(lines_out)


# ---------------------------------------------------------------------------
# Per-file processing (runs in worker process)
# ---------------------------------------------------------------------------

def process_file(
    args: Tuple[str, int, bool],
) -> FileResult:
    """
    Process a single Python file.
    args = (filepath, font_size, remove_titles)

    Returns a FileResult describing what happened.
    """
    filepath, font_size, remove_titles = args
    result = FileResult(path=filepath, scanned=True)

    try:
        source = Path(filepath).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        result.failed = True
        result.error = f"Cannot read file: {exc}"
        return result

    # ---------------------------------------------------------------
    # Try AST-based transformation first
    # ---------------------------------------------------------------
    used_ast = False
    new_source = source

    try:
        tree = ast.parse(source, filename=filepath)

        # Quick check: does this file even use matplotlib?
        if not _is_matplotlib_import(tree):
            result.skipped = True
            result.changes.append("  Skipped: no matplotlib import detected")
            return result

        transformer = FontUpdater(
            font_size=font_size,
            remove_titles=remove_titles,
            result=result,
        )
        new_tree = transformer.visit(copy.deepcopy(tree))
        ast.fix_missing_locations(new_tree)

        # Unparse back to source (Python 3.9+)
        if hasattr(ast, "unparse"):
            new_source = ast.unparse(new_tree)
            used_ast = True
        else:
            # Fallback to regex on older Python
            new_source = _regex_update_source(source, font_size, remove_titles, result)

    except SyntaxError as exc:
        result.changes.append(f"  SyntaxError during AST parse: {exc}; falling back to regex")
        # Best-effort regex pass even on broken files
        new_source = _regex_update_source(source, font_size, remove_titles, result)

    except Exception as exc:  # noqa: BLE001
        result.failed = True
        result.error = f"Unexpected error during transformation: {exc}"
        return result

    # ---------------------------------------------------------------
    # Check whether anything actually changed
    # ---------------------------------------------------------------
    total_changes = (
        len(result.titles_removed)
        + len(result.titles_modified)
        + len(result.fonts_updated)
    )

    if total_changes == 0:
        result.skipped = True
        result.changes.append("  No font/title changes needed")
        return result

    # ---------------------------------------------------------------
    # Write backup then overwrite original
    # ---------------------------------------------------------------
    backup_path = filepath + ".bak"
    try:
        shutil.copy2(filepath, backup_path)
    except OSError as exc:
        result.failed = True
        result.error = f"Cannot create backup {backup_path}: {exc}"
        return result

    try:
        Path(filepath).write_text(new_source, encoding="utf-8")
    except OSError as exc:
        # Restore from backup
        try:
            shutil.copy2(backup_path, filepath)
        except OSError:
            pass
        result.failed = True
        result.error = f"Cannot write modified file: {exc}"
        return result

    result.modified = True
    result.changes = (
        result.titles_removed
        + result.titles_modified
        + result.fonts_updated
    )
    method_note = "AST" if used_ast else "regex"
    result.changes.insert(0, f"  [Transformed via {method_note}]")
    return result


# ---------------------------------------------------------------------------
# File discovery (run in pool for speed)
# ---------------------------------------------------------------------------

def _is_excluded_dir(dirpath: str) -> bool:
    """Return True for virtual-env / cache directories we should skip."""
    excluded = {"__pycache__", ".git", "venv", ".venv", "env", ".env", "node_modules"}
    return any(part in excluded for part in Path(dirpath).parts)


def discover_python_files(root: str) -> List[str]:
    """Return sorted list of all *.py files under root, excluding noise dirs."""
    py_files = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune excluded directories in-place so os.walk skips them
        dirnames[:] = [
            d for d in dirnames
            if d not in {"__pycache__", ".git", "venv", ".venv", "env", ".env", "node_modules"}
        ]
        for fname in filenames:
            if fname.endswith(".py"):
                full = os.path.join(dirpath, fname)
                py_files.append(full)
    return sorted(py_files)


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def write_report(results: List[FileResult], report_path: str, font_size: int, remove_titles: bool):
    """Write a human-readable font_update_report.txt."""
    scanned = [r for r in results if r.scanned]
    modified = [r for r in results if r.modified]
    skipped = [r for r in results if r.skipped]
    failed = [r for r in results if r.failed]

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("=" * 70 + "\n")
        fh.write("FONT UPDATE REPORT\n")
        fh.write("=" * 70 + "\n\n")
        fh.write(f"Target font size : {font_size}\n")
        fh.write(f"Remove titles    : {'yes' if remove_titles else 'no'}\n\n")
        fh.write(f"Files scanned    : {len(scanned)}\n")
        fh.write(f"Files modified   : {len(modified)}\n")
        fh.write(f"Files skipped    : {len(skipped)}\n")
        fh.write(f"Files failed     : {len(failed)}\n\n")

        # Modified files section
        fh.write("=" * 70 + "\n")
        fh.write("MODIFIED FILES\n")
        fh.write("=" * 70 + "\n\n")
        if modified:
            for r in modified:
                fh.write(f"FILE: {r.path}\n")
                titles_rm = [c for c in r.changes if "Removed" in c or "title removed" in c.lower()]
                titles_md = [c for c in r.changes if "title call" in c.lower()]
                fonts_up = [c for c in r.changes if "fontsize" in c.lower() or "Updated rc" in c or "dict key" in c]
                if titles_rm:
                    fh.write("  Titles removed:\n")
                    for c in titles_rm:
                        fh.write(f"    {c.strip()}\n")
                if titles_md:
                    fh.write("  Titles modified (font updated):\n")
                    for c in titles_md:
                        fh.write(f"    {c.strip()}\n")
                if fonts_up:
                    fh.write("  Fonts updated:\n")
                    for c in fonts_up:
                        fh.write(f"    {c.strip()}\n")
                fh.write("\n")
        else:
            fh.write("  (none)\n\n")

        # Skipped files section
        fh.write("=" * 70 + "\n")
        fh.write("SKIPPED FILES\n")
        fh.write("=" * 70 + "\n\n")
        if skipped:
            for r in skipped:
                reason = r.changes[0] if r.changes else "no reason recorded"
                fh.write(f"  {r.path}  —  {reason.strip()}\n")
        else:
            fh.write("  (none)\n")
        fh.write("\n")

        # Failed files section
        fh.write("=" * 70 + "\n")
        fh.write("ERRORS / FAILED FILES\n")
        fh.write("=" * 70 + "\n\n")
        if failed:
            for r in failed:
                fh.write(f"  {r.path}\n")
                fh.write(f"    Error: {r.error}\n")
        else:
            fh.write("  (none)\n")
        fh.write("\n")

    logger.info("Report written to %s", report_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    root = os.getcwd()
    logger.info("Scanning from: %s", root)

    # ------------------------------------------------------------------
    # User prompts
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  Matplotlib Font & Title Updater")
    print("=" * 60)

    # Remove titles?
    while True:
        ans = input("\nRemove plot titles? (y/n): ").strip().lower()
        if ans in ("y", "n"):
            remove_titles = ans == "y"
            break
        print("  Please enter 'y' or 'n'.")

    # Desired font size
    while True:
        raw = input("Desired font size for all remaining plot text: ").strip()
        try:
            font_size = int(raw)
            if font_size < 1 or font_size > 100:
                raise ValueError
            break
        except ValueError:
            print("  Please enter a positive integer (e.g. 12).")

    logger.info("Settings: font_size=%d, remove_titles=%s", font_size, remove_titles)

    # ------------------------------------------------------------------
    # File discovery
    # ------------------------------------------------------------------
    logger.info("Discovering Python files …")
    py_files = discover_python_files(root)
    # Exclude this script itself
    this_script = os.path.abspath(__file__)
    py_files = [f for f in py_files if os.path.abspath(f) != this_script]
    logger.info("Found %d Python file(s)", len(py_files))

    if not py_files:
        logger.warning("No Python files found. Exiting.")
        return

    # ------------------------------------------------------------------
    # Process files (multiprocessing pool)
    # ------------------------------------------------------------------
    task_args = [(fp, font_size, remove_titles) for fp in py_files]

    num_workers = max(1, min(multiprocessing.cpu_count(), len(py_files)))
    logger.info("Processing with %d worker(s) …", num_workers)

    results: List[FileResult] = []
    try:
        with multiprocessing.Pool(processes=num_workers) as pool:
            for i, result in enumerate(pool.imap_unordered(process_file, task_args), 1):
                results.append(result)
                status = (
                    "MODIFIED" if result.modified
                    else "SKIPPED" if result.skipped
                    else "FAILED" if result.failed
                    else "SCANNED"
                )
                logger.info("[%d/%d] %s — %s", i, len(py_files), status, result.path)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user. Writing partial report …")

    # ------------------------------------------------------------------
    # Write report
    # ------------------------------------------------------------------
    report_path = os.path.join(root, "font_update_report.txt")
    write_report(results, report_path, font_size, remove_titles)

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    total = len(results)
    n_modified = sum(1 for r in results if r.modified)
    n_skipped = sum(1 for r in results if r.skipped)
    n_failed = sum(1 for r in results if r.failed)

    print("\n" + "=" * 60)
    print("  FINAL SUMMARY")
    print("=" * 60)
    print(f"  Total Python files : {total}")
    print(f"  Modified           : {n_modified}")
    print(f"  Skipped            : {n_skipped}")
    print(f"  Failed             : {n_failed}")
    print(f"\n  Report saved to    : {report_path}")
    print(f"  Log saved to       : {LOG_FILE}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    # Multiprocessing guard — essential on Windows
    multiprocessing.freeze_support()
    main()
