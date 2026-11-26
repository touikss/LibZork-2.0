"""Generates a dataset of large games with a time limit per seed (used for the combined-subquest datasets)."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

WORLD = dict(world_size=8, nb_objects=20, quest_min_length=10, quest_max_length=15)


def one_game(seed, path, breadth, goal):
    """Run in a child process (--one): generates a single game."""
    from generate_games import generate_custom_game
    generate_custom_game(seed, path, False, WORLD["world_size"], WORLD["nb_objects"], WORLD["quest_min_length"],
                         WORLD["quest_max_length"], breadth, goal, "house")


def start(seed, folder, name, args):
    path = folder / f"{name}-{seed}"
    command = [sys.executable, __file__, "--one", str(seed), str(path), str(args.breadth), args.goal]
    return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def kill(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def remove_partial(folder, name, seed):
    for file in folder.glob(f"{name}-{seed}.*"):
        file.unlink()


def generate_split(split, count, first_seed, reserve, name, args):
    """Tries seeds from first_seed until `count` games exist. Returns the seeds that failed or timed out."""
    folder = Path("data") / name / split
    folder.mkdir(parents=True, exist_ok=True)
    seeds = iter(range(first_seed, first_seed + reserve))
    running, done, failed, durations = {}, 0, [], []
    exhausted, begin = False, time.time()
    while done < count and (running or not exhausted):
        while not exhausted and len(running) < args.workers:
            seed = next(seeds, None)
            if seed is None:
                exhausted = True
                break
            running[seed] = (start(seed, folder, name, args), time.time())
        for seed, (process, started) in list(running.items()):
            if done >= count:
                break
            code = process.poll()
            if code is None and time.time() - started < args.timeout:
                continue
            if code is None:
                kill(process)
            del running[seed]
            if code == 0 and (folder / f"{name}-{seed}.z8").exists():
                done += 1
                durations.append(time.time() - started)
                if done % 25 == 0 or done == count:
                    print(f"[{split}] {done}/{count} games, {len(failed)} seeds skipped, "
                          f"{time.time() - begin:.0f}s", flush=True)
            else:
                failed.append(seed)
                remove_partial(folder, name, seed)
        time.sleep(0.2)
    for seed, (process, _) in running.items():
        kill(process)
        remove_partial(folder, name, seed)
    if done < count:
        raise SystemExit(f"[{split}] only {done}/{count} games within {reserve} seeds")
    print(f"[{split}] done: {done} games, {len(failed)} seeds skipped, {time.time() - begin:.0f}s, "
          f"mean {sum(durations) / len(durations):.0f}s per generated game", flush=True)
    return failed


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        one_game(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5])
        raise SystemExit

    parser = argparse.ArgumentParser(description="Generate the train / val / test games of a large dataset, "
                                                 "skipping the seeds whose generation takes too long.")
    parser.add_argument("name", help="dataset name: games go to data/<name>/")
    parser.add_argument("--goal", required=True, choices=["brief", "detailed"],
                        help="objective shown to the player: every step of the quest, or only its last action")
    parser.add_argument("--breadth", type=int, default=2, help="quest breadth (2 = combined subquests, 1 = linear)")
    parser.add_argument("--first-seed", type=int, required=True,
                        help="first candidate seed of the train split (then the val split follows it)")
    parser.add_argument("--test-first-seed", type=int, required=True,
                        help="first candidate seed of the test split. Give the same value to several datasets to "
                             "test them on the same worlds (e.g. large-q2-brief and large-q2-detailed)")
    parser.add_argument("--train", type=int, default=300, help="number of training games")
    parser.add_argument("--val", type=int, default=50, help="number of validation games")
    parser.add_argument("--test", type=int, default=100, help="number of test games")
    parser.add_argument("--timeout", type=float, default=45, help="seconds after which a seed is abandoned")
    parser.add_argument("--workers", type=int, default=6, help="seeds generated at the same time")
    args = parser.parse_args()

    from generate_games import overlaps, used_seed_ranges, write_summary

    if (Path("data") / args.name).exists():
        raise SystemExit(f"data/{args.name} already exists: nothing is replaced.")

    train_range = (args.first_seed, args.first_seed + 4 * args.train - 1)
    val_range = (train_range[1] + 1, train_range[1] + 4 * args.val)
    test_range = (args.test_first_seed, args.test_first_seed + 4 * args.test - 1)
    for low, high, dataset, split in used_seed_ranges(exclude=args.name):
        for own, label in ((train_range, "train"), (val_range, "val")):
            if overlaps(*own, low, high):
                raise SystemExit(f"{label} seeds {own} overlap {dataset}/{split} ({low}-{high})")
        if split != "test" and overlaps(*test_range, low, high):
            raise SystemExit(f"test seeds {test_range} overlap {dataset}/{split} ({low}-{high})")
    if overlaps(*test_range, *train_range) or overlaps(*test_range, *val_range):
        raise SystemExit("test seeds overlap the train or val seeds of this dataset")

    failed = {
        "test": generate_split("test", args.test, test_range[0], 4 * args.test, args.name, args),
        "val": generate_split("val", args.val, val_range[0], 4 * args.val, args.name, args),
        "train": generate_split("train", args.train, train_range[0], 4 * args.train, args.name, args),
    }
    parameters = {"mode": "custom", "name": args.name, "train": args.train, "val": args.val, "test": args.test,
                  "first_seed": args.first_seed, "test_first_seed": args.test_first_seed, **WORLD,
                  "quest_breadth": args.breadth, "goal": args.goal, "vocabulary": "house", "timeout": args.timeout}
    write_summary(args.name, generation={"date": datetime.now().isoformat(timespec="seconds"),
                                         "textworld_version": version("textworld"), "parameters": parameters,
                                         "failed_seeds": failed})
