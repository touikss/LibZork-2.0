import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from datasets import Dataset

from core import clean_feedback, initial_history, play, truncate_history
from generate_games import write_summary
from policies import ExpertPolicy

DATA_FOLDER = Path("data")
SPLITS = ["train", "val", "test"]


def game_metadata(game_file):
    """Metadata written by TextWorld next to the game (same name, .json): seeds, uuid, ..."""
    with open(Path(game_file).with_suffix(".json")) as f:
        return json.load(f)["metadata"]


def collect_game(game_file, max_steps=50):
    metadata = game_metadata(game_file)
    try:
        trajectory = play(game_file, ExpertPolicy(), max_steps)
    except ValueError:
        trajectory = { "game_id": Path(game_file).stem, "won": False }
    return { **trajectory, "uuid": metadata.get("uuid"), "seeds": metadata.get("seeds") }


def set_aside(games_folder, game_id):
    """Move the files of a game (.z8, .json, .ni) to data/<name>/unwinnable/<split>/."""
    games_folder = Path(games_folder)
    destination = games_folder.parent / "unwinnable" / games_folder.name
    destination.mkdir(parents=True, exist_ok=True)
    for f in games_folder.glob(f"{game_id}.*"):
        f.replace(destination / f.name)


def collect_split(games_folder, output_file, max_steps=50, workers=None):
    """Play every game of `games_folder` with the expert and write one trajectory per line."""
    game_files = sorted(Path(games_folder).glob("*.z8"))
    split = Path(games_folder).name
    if not game_files:
        print(f"[{split}] no game found in {games_folder}, skipped", flush=True)
        return []

    unwinnable = []
    with ProcessPoolExecutor(max_workers=workers) as pool, open(output_file, "w") as f:
        results = pool.map(partial(collect_game, max_steps=max_steps), game_files)
        for done, trajectory in enumerate(results, 1):
            if trajectory["won"]:
                f.write(json.dumps(trajectory, ensure_ascii=False) + "\n")
            else:
                unwinnable.append(trajectory["game_id"])
            if done % 50 == 0 or done == len(game_files):
                print(f"[{split}] {done}/{len(game_files)} games played", flush=True)

    for game_id in unwinnable:
        set_aside(games_folder, game_id)

    print(f"[{split}] {len(game_files) - len(unwinnable)} trajectories -> {output_file}", flush=True)
    if unwinnable:
        destination = Path(games_folder).parent / "unwinnable" / split
        print(f"[{split}] {len(unwinnable)} games the expert cannot win moved to {destination}: {unwinnable}", flush=True)
    return unwinnable


def load_trajectories(jsonl_file):
    with open(jsonl_file) as f:
        return [json.loads(line) for line in f]


def build_history(trajectory):
    """Rebuild the full message history of a game, exactly as the game loop showed it to the policy."""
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


def format_game(trajectory, tokenizer):
    """One training example per game: the whole conversation, already tokenized, with the loss on every action."""
    def tokenize(messages, add_generation_prompt=False):
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, tokenize=True, return_dict=True
        )["input_ids"]

    history = build_history(trajectory)
    input_ids = tokenize(history)
    labels = [-100] * len(input_ids)

    for i in range(2, len(history), 2):
        prompt_ids = tokenize(history[:i], add_generation_prompt=True)
        answer_ids = tokenize(history[:i + 1])
        start, end = len(prompt_ids), len(answer_ids)
        if input_ids[:start] != prompt_ids or input_ids[:end] != answer_ids:
            raise ValueError(
                f"{trajectory['game_id']}: the tokens of a partial history are not a prefix of the full game, "
                "the per-game format cannot be used with this tokenizer / chat template."
            )
        labels[start:end] = input_ids[start:end]

    return { "input_ids": input_ids, "labels": labels }


def make_dataset(jsonl_file, max_turns=None, only_won=True, max_games=None, tokenizer=None):
    """Examples of `jsonl_file`: one per step, or one per game with `tokenizer` (see `format_game`)."""
    trajectories = load_trajectories(jsonl_file)
    if only_won:
        trajectories = [trajectory for trajectory in trajectories if trajectory["won"]]
    trajectories = trajectories[:max_games]

    if tokenizer is not None:
        if max_turns is not None:
            raise ValueError("max_turns cannot be used with one example per game.")
        return Dataset.from_list([format_game(trajectory, tokenizer) for trajectory in trajectories])

    examples = []
    for trajectory in trajectories:
        examples.extend(format_trajectory(trajectory, max_turns))
    return Dataset.from_list(examples)


def parse_args():
    parser = argparse.ArgumentParser(description="Play the games of a dataset with the expert and save the trajectories.")
    parser.add_argument("name", help="dataset name: games are read from data/<name>/<split>/")
    parser.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS, help="splits to collect (default: all)")
    parser.add_argument("--max-steps", type=int, default=50, help="maximum number of moves per game")
    parser.add_argument("--workers", type=int, default=None, help="number of parallel processes (default: all cores)")
    parser.add_argument("--overwrite", action="store_true", help="allow replacing existing trajectory files")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    folder = DATA_FOLDER / args.name
    if not folder.is_dir():
        raise SystemExit(f"{folder} does not exist: generate the games first.")

    existing = [str(folder / f"{split}.jsonl") for split in args.splits if (folder / f"{split}.jsonl").exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"{', '.join(existing)} already exist: pass --overwrite to collect them again.")

    unwinnable = []
    for split in args.splits:
        unwinnable += collect_split(folder / split, folder / f"{split}.jsonl", args.max_steps, args.workers)

    if unwinnable and (folder / "summary.json").exists():
        write_summary(args.name)
