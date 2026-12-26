"""Starts a stage: one actor, the navigator's learners and the proposer's learner.

    arxives-train --paths configs/paths.yaml --stage configs/stages/improved.yaml

The archive servers must be running.  If a process fails, all are stopped, half-written files are
removed and the stage goes on from its newest adapters, up to ``--tries`` times.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from arxives.config import Paths, Stage
from arxives.rl import runs


def commands(stage: Stage, paths_file: str, stage_file: str, attempt: int = 0
             ) -> list[tuple[str, list[str], dict[str, str]]]:
    """-> (name, command, extra environment) of every process of a stage."""
    hardware, given = stage.hardware, ["--paths", paths_file, "--stage", stage_file]
    out = []

    def add(name, module, extra, gpu, **environment):
        command = [sys.executable, "-u", "-m", f"arxives.rl.{module}", *extra, *given]
        out.append((name, command, dict(CUDA_VISIBLE_DEVICES=str(gpu), **environment)))

    for i, gpu in enumerate(hardware.solver):
        add(f"solver{i}", "learner", [runs.SOLVER], gpu, RANK=str(i),
            WORLD_SIZE=str(len(hardware.solver)), MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(hardware.port + attempt))
    add("proposer", "learner", [runs.PROPOSER], hardware.proposer)
    add("actor", "actor", [], hardware.actor)
    return out


def prepare(stage: Stage, folder: Path, root: Path) -> None:
    """Makes the folders and takes over the state of an earlier run, if there is none yet."""
    for role in runs.ROLES:
        (folder / role).mkdir(parents=True, exist_ok=True)
    if stage.start.state:
        for name in ("able.json", "mixed.json", "limit.json"):
            source, target = root / stage.start.state / name, folder / name
            if source.exists() and not target.exists():
                shutil.copy(source, target)
    runs.clean(folder)


def stop_all(processes: list[subprocess.Popen], patience: float = 30) -> None:
    """Stops the processes that this launcher started, with everything they started."""
    for sign in (signal.SIGTERM, signal.SIGKILL):
        for process in processes:
            try:
                os.killpg(process.pid, sign)  # each has a group of its own
            except ProcessLookupError:
                pass
        until = time.time() + patience
        while time.time() < until and any(p.poll() is None for p in processes):
            time.sleep(0.5)


def run_once(stage: Stage, folder: Path, args, attempt: int) -> bool:
    """-> did every process end well?"""
    logs, processes = folder / "logs", []
    logs.mkdir(exist_ok=True)
    try:
        for name, command, extra in commands(stage, args.paths, args.stage, attempt):
            with open(logs / f"{name}.{attempt}.log", "w") as output:
                environment = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", **extra}
                processes.append(subprocess.Popen(command, env=environment, stdout=output,
                                                  stderr=subprocess.STDOUT,
                                                  start_new_session=True))
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None, 0) for p in processes):
                return False
            time.sleep(2)
        return all(p.returncode == 0 for p in processes)
    finally:
        stop_all(processes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--tries", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="only show the commands")
    args = parser.parse_args()
    paths, stage = Paths.load(args.paths), Stage.load(args.stage)
    if args.dry_run:
        for name, command, extra in commands(stage, args.paths, args.stage):
            print(f"{name}: {' '.join(f'{k}={v}' for k, v in extra.items())} "
                  f"{' '.join(command)}")
        return
    root = Path(paths.runs)
    folder = root / stage.run
    done = runs.finished(folder)
    if done and done["reason"] == "converged":
        print("this run has already converged:", done)
        return
    for attempt in range(args.tries):
        prepare(stage, folder, root)
        if run_once(stage, folder, args, attempt) and runs.finished(folder):
            print("stage over:", runs.finished(folder))
            return
        print(f"a process stopped (try {attempt + 1}); see {folder / 'logs'}", flush=True)
        time.sleep(20)
    sys.exit("the stage did not finish")


if __name__ == "__main__":
    main()
