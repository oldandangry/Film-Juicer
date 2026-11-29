"""Run the module host and verify Debug logging in fresh child processes."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path


def log_lines(path: Path) -> list[str]:
    header, *records = path.read_text(encoding="utf-8").splitlines()
    if not header.startswith("INIT | diagnostics enabled level=3 time_s="):
        raise AssertionError(f"Invalid log header at {path}: {header!r}")
    return records


def debug_logging(executable: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="juicer-module-log-") as directory:
        log = Path(directory) / "publication.log"
        env = {**os.environ, "JUICER_DIAGNOSTICS": "3", "JUICER_DIAGNOSTICS_PATH": str(log)}
        subprocess.run([executable, "--log-publication"], env=env, check=True)
        if sorted(log_lines(log)) != [
            "MODULE | publication initializer",
            "MODULE | publication reader",
        ]:
            raise AssertionError("Both synchronized first-use records must reach the configured path")
        print("Debug path publication passed with both synchronized first-use records", flush=True)

        log = Path(directory) / "rotation.log"
        size = 64 * 1024 * 1024
        with log.open("wb") as stream:
            stream.truncate(size)
        env["JUICER_DIAGNOSTICS_PATH"] = str(log)
        subprocess.run([executable, "--log-rotation"], env=env, check=True)
        if (log.with_suffix(".log.1").stat().st_size != size) or log_lines(log) != [
            "MODULE | rotation first",
            "MODULE | rotation second",
        ]:
            raise AssertionError("First-open rotation must archive the full log and retain both new records")
        print("Debug first-open rotation passed with two successive distinct records", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("descriptor", type=Path)
    parser.add_argument("--debug", type=int, choices=[0, 1], required=True)
    args = parser.parse_args()
    subprocess.run([args.executable, args.descriptor], check=True)
    if args.debug:
        debug_logging(args.executable)
        print("2 Debug logging fixture groups passed", flush=True)


if __name__ == "__main__":
    main()
