import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from datasets import Dataset

from core import clean_feedback, initial_history, play, truncate_history
from policies import ExpertPolicy

DATA_FOLDER = Path("data")
SPLITS = ["train", "val", "test"]


def game_metadata(game_file):
    """Metadata written by TextWorld next to the game (same name, .json): seeds, uuid, ..."""
    with open(Path(game_file).with_suffix(".json")) as f:
        return json.load(f)["metadata"]


def collect_game(game_file, max_steps=50):
    metadata = game_metadata(game_file)
    trajectory = play(game_file, ExpertPolicy(), max_steps)
    return { **trajectory, "uuid": metadata["uuid"], "seeds": metadata["seeds"] }


def collect_split(games_folder, output_file, max_steps=50, workers=None):
    """Play every game of `games_folder` with the expert and write one trajectory per line."""
    game_files = sorted(Path(games_folder).glob("*.z8"))
    split = Path(games_folder).name
    if not game_files:
        print(f"[{split}] no game found in {games_folder}, skipped", flush=True)
        return

    won = 0
    with ProcessPoolExecutor(max_workers=workers) as pool, open(output_file, "w") as f:
        results = pool.map(partial(collect_game, max_steps=max_steps), game_files)
        for done, trajectory in enumerate(results, 1):
            f.write(json.dumps(trajectory, ensure_ascii=False) + "\n")
            won += trajectory["won"]
            if not trajectory["won"]:
                print(f"WARNING: expert did not win {trajectory['game_id']}", flush=True)
            if done % 50 == 0 or done == len(game_files):
                print(f"[{split}] {done}/{len(game_files)} games played", flush=True)

    print(f"[{split}] expert won {won}/{len(game_files)} games -> {output_file}", flush=True)


def load_trajectories(jsonl_file):
    with open(jsonl_file) as f:
        return [json.loads(line) for line in f]


def build_history(trajectory):
    """Rebuild the full message history of a game, exactly as `loop` showed it to the policy."""
    steps = trajectory["steps"]
    history = initial_history(trajectory["objective"], steps[0]["description"], steps[0]["inventory"])

    for step, next_step in zip(steps, steps[1:]):
        history.append({ "role": "assistant", "content": step["action"] })
        history.append({ "role": "user", "content": f"Feedback: {clean_feedback(next_step['feedback'])}" })

    history.append({ "role": "assistant", "content": steps[-1]["action"] })
    return history


def format_trajectory(trajectory, max_turns=None):
    """One training example per step: prompt = history before the action, completion = the action."""
    history = build_history(trajectory)
    examples = []

    for i in range(2, len(history), 2):
        examples.append({
            "prompt": truncate_history(history[:i], max_turns),
            "completion": [history[i]],
            "game_id": trajectory["game_id"],
        })
    return examples


def make_dataset(jsonl_file, max_turns=None, only_won=True):
    examples = []
    for trajectory in load_trajectories(jsonl_file):
        if only_won and not trajectory["won"]:
            continue
        examples.extend(format_trajectory(trajectory, max_turns))
    return Dataset.from_list(examples)


def parse_args():
    parser = argparse.ArgumentParser(description="Play the games of a dataset with the expert and save the trajectories.")
    parser.add_argument("name", help="dataset name: games are read from data/<name>/<split>/")
    parser.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS, help="splits to collect (default: all)")
    parser.add_argument("--max-steps", type=int, default=50, help="maximum number of moves per game")
    parser.add_argument("--workers", type=int, default=None, help="number of parallel processes (default: all cores)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    folder = DATA_FOLDER / args.name
    if not folder.is_dir():
        raise SystemExit(f"{folder} does not exist: generate the games first.")

    for split in args.splits:
        collect_split(folder / split, folder / f"{split}.jsonl", args.max_steps, args.workers)
