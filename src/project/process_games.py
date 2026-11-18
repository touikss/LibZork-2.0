import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from datasets import Dataset

from core import clean_feedback, initial_history, play, truncate_history
from policies import ExpertPolicy

DATASET_FOLDER = Path("data/simple")
SPLITS = ["train", "val", "test"]


def game_metadata(game_file):
    """Metadata written by TextWorld next to the game (same name, .json): seeds, uuid, ..."""
    with open(Path(game_file).with_suffix(".json")) as f:
        return json.load(f)["metadata"]


def collect_game(game_file):
    metadata = game_metadata(game_file)
    trajectory = play(game_file, ExpertPolicy())
    return { **trajectory, "uuid": metadata["uuid"], "seeds": metadata["seeds"] }


def collect_split(games_folder, output_file):
    """Play every game of `games_folder` with the expert and write one trajectory per line."""
    game_files = sorted(Path(games_folder).glob("*.z8"))

    with ProcessPoolExecutor() as pool, open(output_file, "w") as f:
        for done, trajectory in enumerate(pool.map(collect_game, game_files), 1):
            f.write(json.dumps(trajectory, ensure_ascii=False) + "\n")
            if not trajectory["won"]:
                print(f"WARNING: expert did not win {trajectory['game_id']}", flush=True)
            if done % 50 == 0 or done == len(game_files):
                print(f"[{Path(games_folder).name}] {done}/{len(game_files)} games played", flush=True)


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


if __name__ == "__main__":
    for split in SPLITS:
        collect_split(DATASET_FOLDER / split, DATASET_FOLDER / f"{split}.jsonl")
