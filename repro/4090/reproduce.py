#!/usr/bin/env python3
"""Inspect the captured 4090 runs and invoke their original drivers."""
import argparse
import ast
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parent


def load_json(file):
    return json.loads((ARCHIVE / file).read_text())


def verify():
    hashes = load_json("sha256.json")
    failed = []
    for name, expected in hashes.items():
        path = ARCHIVE / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failed.append(name)
    recipe_errors = []
    for run, recipe in load_json("recipes.json").items():
        for step, argv in recipe["steps"].items():
            entry = argv[1] if argv[0] == "bash" else argv[0]
            path = ARCHIVE / "runs" / run / entry
            try:
                if argv[0] == "bash":
                    subprocess.run(["bash", "-n", str(path)], check=True)
                else:
                    ast.parse(path.read_bytes(), filename=str(path))
            except (OSError, SyntaxError, subprocess.CalledProcessError) as exc:
                recipe_errors.append(f"{run}/{step}: {exc}")
    for name in failed:
        print(f"Missing or changed artifact: {name}", file=sys.stderr)
    for error in recipe_errors:
        print(error, file=sys.stderr)
    if failed or recipe_errors:
        return 1
    print(f"Verified {len(hashes)} archive files and all catalogued launch commands.")
    return 0


def main():
    recipes = load_json("recipes.json")
    cli = argparse.ArgumentParser(description=__doc__)
    operations = cli.add_subparsers(dest="operation", required=True)
    operations.add_parser("list", help="List archived runs and their steps")
    operations.add_parser("verify", help="Check file hashes and launcher syntax")
    for name in ("plan", "run"):
        action = operations.add_parser(name)
        action.add_argument("experiment", choices=tuple(recipes))
        action.add_argument("--step", default="main")
        action.add_argument("--workspace", type=Path, default=Path("/home/linke"))
        action.add_argument("--python", type=Path, default=Path(sys.executable))
    args, extra = cli.parse_known_args()
    if extra and (args.operation != "run" or extra[0] != "--"):
        cli.error("Pass optional driver arguments after -- with run.")
    if args.operation == "verify":
        return verify()
    if args.operation == "list":
        for name, recipe in recipes.items():
            print(f'{name}: {", ".join(recipe["steps"]) or "archive and notes"}')
        return 0
    recipe = recipes[args.experiment]
    if args.step not in recipe["steps"]:
        available = ", ".join(recipe["steps"]) or "none"
        cli.error(f"Available steps for {args.experiment}: {available}. See its archived notes.")
    entry = recipe["steps"][args.step]
    working = args.workspace.resolve() / args.experiment
    command = entry if entry[0] == "bash" else [str(args.python), *entry]
    print(f"cd {shlex.quote(str(working))}", flush=True)
    print(shlex.join(command + extra[1:]), flush=True)
    if recipe["preceding_experiments"]:
        print("Preceding experiments: " + ", ".join(recipe["preceding_experiments"]), file=sys.stderr)
    if args.operation == "plan":
        return 0
    run_file = entry[1] if entry[0] == "bash" else entry[0]
    if not (working / run_file).is_file():
        cli.error(f"Driver is missing from the selected workspace: {working / run_file}")
    return subprocess.run(command + extra[1:], cwd=working).returncode


if __name__ == "__main__":
    raise SystemExit(main())
