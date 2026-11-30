"""Run the archived FTO analysis and compare a finished run with the reference."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
WORKFLOW = ROOT / "workflow"
REFERENCE = ROOT / "reference"
VERSIONS = {"numpy": "2.3.2", "scipy": "1.16.1", "matplotlib": "3.10.5"}
SUMMARIES = (
    "audit.json", "analysis_results.json", "pursuit_analysis_results.json",
    "feasibility.json", "unifi_revision_results.json",
)
RUN_FILES = (*SUMMARIES, "matched_samples.json", "核查结果.md", "可行性评估.md", "unifi_model_input.csv")
FIGURE_STEMS = (
    "UNIFI_FTO_Fig1_Flow_and_healing", "UNIFI_FTO_FigS1_Interactions",
    "UNIFI_FTO_FigS2_Baseline_inflammation",
)
REL_TOL, ABS_TOL = 1e-7, 1e-9


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_package_integrity():
    for line in (ROOT / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Packaged file is missing or has changed: {name}. Extract a fresh copy.")


def installed_versions():
    installed = {}
    for package, expected in VERSIONS.items():
        try:
            found = version(package)
        except PackageNotFoundError:
            found = "not installed"
        installed[package] = found
        if found != expected:
            raise ValueError(f"{package}: expected {expected}, found {found}. Install requirements.txt.")
    return installed


def execute(work, log, step, args=(), *, refresh=False):
    command = [sys.executable, "-B", step, *args]
    print(f"[run] {step}", flush=True)
    log.write(f"\n> {step} {' '.join(args)}\n")
    log.flush()
    env = {**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"}
    subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True,
                   timeout=(1200 if refresh else 300), env=env)


def run(output, refresh):
    installed = installed_versions()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    output = (output if output is not None else ROOT / "results" / stamp).resolve()
    if output.is_relative_to(WORKFLOW) or output.is_relative_to(REFERENCE):
        raise ValueError("Choose an output folder outside workflow/ and reference/.")
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output: {output}", flush=True)
    info = {
        "status": "running", "timestamp_utc": stamp, "python": platform.python_version(),
        "system": platform.system(), "architecture": platform.machine(), "packages": installed,
        "input_mode": "fresh GEO retrieval" if refresh else "frozen GEO snapshot",
    }
    write_json(output / "run_info.json", info)
    try:
        with TemporaryDirectory(prefix="work_", dir=output) as temporary:
            work = Path(temporary) / "workflow"
            shutil.copytree(WORKFLOW, work)
            audit_flags = ["--with-fto"]
            if refresh:
                audit_flags.append("--refresh")
            with (output / "run.log").open("w", encoding="utf-8", newline="\n") as log:
                execute(work, log, "audit_geo.py", audit_flags, refresh=refresh)
                execute(work, log, "analyze_unifi.py")
                execute(work, log, "analyze_pursuit.py")
                execute(work, log, "estimate_feasibility.py")
                execute(work, log, "analyze_unifi_revision.py",
                        ("--verification-data", "unifi_model_input.csv"))
                execute(work, log, "plot_unifi_revision.py", ("--output-dir", "figures"))
            for name in RUN_FILES:
                shutil.copy2(work / name, output / name)
            shutil.copytree(work / "figures", output / "figures")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        write_json(output / "run_info.json", {**info, "status": "failed", "error": str(error)})
        raise RuntimeError(f"Run failed. See {output / 'run.log'}") from error
    write_json(output / "run_info.json", {**info, "status": "complete"})
    print("Run complete. Run the check command when ready to compare.")


def compare(expected, actual, field, issues, metadata_changes):
    if field.endswith(".software"):
        if expected != actual:
            metadata_changes.append({"field": field, "reference": expected, "reproduced": actual})
        return
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            issues.append({"field": field, "missing": sorted(expected.keys() - actual.keys()),
                           "extra": sorted(actual.keys() - expected.keys())})
        for name in sorted(expected.keys() & actual.keys()):
            compare(expected[name], actual[name], f"{field}.{name}", issues, metadata_changes)
        return
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for i, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, f"{field}[{i}]", issues, metadata_changes)
        return
    if isinstance(expected, float) and type(actual) in (int, float):
        if math.isclose(expected, actual, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            return
    elif type(expected) is type(actual) and expected == actual:
        return
    issues.append({"field": field, "reference": expected, "reproduced": actual})


def check(folder):
    folder = folder.resolve()
    if read_json(folder / "run_info.json")["status"] != "complete":
        raise ValueError("The selected run is incomplete. See its run.log.")
    issues, metadata_changes = [], []
    for name in SUMMARIES:
        try:
            compare(read_json(REFERENCE / name), read_json(folder / name),
                    name, issues, metadata_changes)
        except (OSError, ValueError) as error:
            issues.append({"field": name, "error": str(error)})
    files = [Path(name) for name in RUN_FILES if name not in SUMMARIES]
    files.extend(Path("figures") / f"{stem}.{ext}" for stem in FIGURE_STEMS
                 for ext in ("pdf", "png", "tiff"))
    for name in files:
        path = folder / name
        if not path.is_file() or not path.stat().st_size:
            issues.append({"field": name.as_posix(), "error": "missing or empty output"})
    report = {"status": "MATCH" if not issues else "DIFFERENCES", "summaries_checked": list(SUMMARIES),
              "numeric_tolerance": {"relative": REL_TOL, "absolute": ABS_TOL},
              "software_metadata_changes": metadata_changes, "differences": issues}
    write_json(folder / "comparison.json", report)
    print(f"{report['status']}: {len(issues)} difference(s). See {folder / 'comparison.json'}")
    return int(bool(issues))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run_cmd = commands.add_parser("run", help="Recreate outputs in a new directory")
    run_cmd.add_argument("--output", type=Path)
    run_cmd.add_argument("--refresh", action="store_true", help="Download source data again from GEO")
    check_cmd = commands.add_parser("check", help="Compare a completed run with the snapshots")
    check_cmd.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        ensure_package_integrity()
        if args.action == "check":
            return check(args.folder)
        run(args.output, args.refresh)
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

