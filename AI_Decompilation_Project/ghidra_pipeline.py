#!/usr/bin/env python3
"""Optional Ghidra headless pseudocode extraction; requires Ghidra and Java installed."""
import argparse
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", required=True, type=Path,
                        help="Path to Ghidra support/analyzeHeadless (or .bat on Windows)")
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--function", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ghidra_function.pseudo")
    args = parser.parse_args()
    headless, binary = args.headless.resolve(), args.binary.resolve()
    if not headless.is_file() or not binary.is_file():
        parser.error("Headless executable or binary does not exist")
    with tempfile.TemporaryDirectory() as scratch:
        log_file = Path(scratch) / "all_functions.txt"
        cmd = [str(headless), scratch, "DecompilerProject", "-import", str(binary),
               "-scriptPath", str(ROOT / "ghidra_scripts"),
               "-postScript", "ExportPseudocode.java", str(log_file), "-deleteProject"]
        subprocess.run(cmd, check=True)
        text = log_file.read_text(encoding="utf-8")
    header = "// Function: " + args.function
    sections = text.split("// Function: ")
    matching = [chunk for chunk in sections if chunk.splitlines()[0].strip() == args.function]
    if not matching:
        raise SystemExit(f"Function '{args.function}' not exported; check symbol names")
    candidate = "\n".join(matching[0].splitlines()[1:]).strip()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(candidate + "\n", encoding="utf-8")
    print(f"Saved function pseudocode: {args.output}")


if __name__ == "__main__":
    main()
