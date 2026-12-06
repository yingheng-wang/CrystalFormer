"""List and launch CrystalFormer paper experiments registered in configs/experiments.json.

Examples:
    python reproduce.py list --group main
    python reproduce.py run --group main_s --data_dir data --dry-run
    python reproduce.py run eform_cfS_s42 eform_cfS_s7 eform_cfS_s123 --data_dir data --tf32 --compile
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT / "configs" / "experiments.json"


def load_registry() -> dict[str, list[dict]]:
    with open(REGISTRY) as f:
        return json.load(f)


def resolve_group(reg: dict[str, list[dict]], group: str) -> list[dict]:
    if group == "main":
        return reg["main_s"] + reg["main_l"]
    if group == "all":
        return [r for runs in reg.values() for r in runs]
    if group not in reg:
        raise ValueError(f"Unknown group '{group}'. Choose from: main, all, {', '.join(reg)}")
    return reg[group]


def build_command(entry: dict, data_dir: str, runs_dir: str, compile_flag: bool, tf32: bool) -> list[str]:
    out_dir = os.path.join(runs_dir, entry["name"])
    cmd = [
        sys.executable,
        str(ROOT / "train.py"),
        "--preset", entry["preset"],
        "--variant", entry["variant"],
        "--seed", str(entry["seed"]),
        "--data_dir", data_dir,
        "--out", out_dir,
    ]
    if tf32:
        cmd.append("--tf32")
    if compile_flag:
        cmd.append("--compile")
    cmd.extend(entry.get("extra_args", []))
    return cmd


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Reproduce CrystalFormer experiments.")
    sub = ap.add_subparsers(dest="action", required=True)

    p_list = sub.add_parser("list", help="List registered runs")
    p_list.add_argument("--group", default="main", help="Group: main, main_s, main_l, ablations, all")

    p_run = sub.add_parser("run", help="Run one or more registered experiments")
    p_run.add_argument("names", nargs="*", help="Run names from configs/experiments.json")
    p_run.add_argument("--group", default=None, help="Run all entries in a group (e.g. main, main_s, main_l, ablations)")
    p_run.add_argument("--data_dir", default="data")
    p_run.add_argument("--runs_dir", default="runs")
    p_run.add_argument("--compile", action="store_true")
    p_run.add_argument("--tf32", action="store_true")
    p_run.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    p_run.add_argument("--force", action="store_true", help="Re-run even if result.json already exists")

    args = ap.parse_args(argv)
    reg = load_registry()

    if args.action == "list":
        entries = resolve_group(reg, args.group)
        for e in entries:
            extra = " ".join(e.get("extra_args", []))
            print(f"{e['name']:28s}  preset={e['preset']:13s}  variant={e['variant']}  seed={e['seed']:3d}  {extra}")
        print(f"\nTotal: {len(entries)} runs")
        return

    by_name = {e["name"]: e for runs in reg.values() for e in runs}
    selected: list[dict] = []
    if args.group:
        selected.extend(resolve_group(reg, args.group))
    for name in args.names:
        if name not in by_name:
            raise KeyError(f"Unknown run '{name}'. Run `python reproduce.py list --group all` to see available names.")
        selected.append(by_name[name])
    if not selected:
        ap.error("Specify run names or --group.")

    for entry in selected:
        res_file = os.path.join(args.runs_dir, entry["name"], "result.json")
        if os.path.exists(res_file) and not args.force:
            print(f"[SKIP] {entry['name']} (found {res_file})")
            continue
        cmd = build_command(entry, args.data_dir, args.runs_dir, args.compile, args.tf32)
        print(" ".join(shlex.quote(c) for c in cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
