"""Export the games of the expert and of the evaluated runs for the viewer (viewer_app.py), one file per dataset/split."""
import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

from core import clean_feedback, initial_history
from evaluate import DATA_FOLDER, compute_metrics, is_invalid

RESULT_ROOTS = [Path("results"), Path("checkpoints/night/results"), Path("checkpoints/pilots/results")]
DEFAULT_RUNS = ["random", "base", "bc-all-6ep", "bc-all-6ep+dagger-progress-2it"]
LABELS = { "expert": "Expert", "random": "Random", "base": "Base model", "bc-all-6ep": "BC",
           "bc-all-6ep+dagger-progress-2it": "DAgger" }


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def find_run(dataset, split, run):
    """(trajectories file, metrics file or None) of `run`, in the first result root that has it, else None."""
    for root in RESULT_ROOTS:
        trajectories = root / dataset / f"{run}_{split}.jsonl"
        if trajectories.exists():
            metrics = trajectories.with_suffix(".metrics.json")
            return trajectories, metrics if metrics.exists() else None
    return None


def clean_text(text):
    return re.sub(r"\n{3,}", "\n\n", clean_feedback(text or ""))


def compact_turns(trajectory):
    """One turn per move: the command, its kind (on the expert's plan, off it, invalid), the game's response."""
    steps = trajectory["steps"]
    turns, previous_score = [], 0
    for i, step in enumerate(steps):
        on_path = step["action"].lower() in { c.lower() for c in step["policy_commands"] }
        if i + 1 < len(steps):
            response = steps[i + 1]["feedback"]
        else:
            response = "" if trajectory.get("aborted") else trajectory["final_feedback"]
        turns.append({
            "action": step["action"],
            "kind": "invalid" if is_invalid(step) else "plan" if on_path else "valid",
            "point": step["score"] > previous_score,
            "expert": "" if on_path or not step["policy_commands"] else step["policy_commands"][0],
            "response": clean_text(response),
        })
        previous_score = step["score"]
    return turns


def failure_tags(trajectory):
    if trajectory["won"]:
        return []
    if trajectory.get("aborted"):
        tags = ["aborted"]
    elif trajectory["lost"]:
        tags = ["lost"]
    else:
        tags = ["max_steps"]

    actions = [step["action"] for step in trajectory["steps"]]
    if actions and max(Counter(actions[-6:]).values()) >= 3:
        tags.append("loop")
    if actions and sum(map(is_invalid, trajectory["steps"])) / len(actions) > 0.5:
        tags.append("invalid")
    return tags


def distances(trajectory):
    """Commands left in the expert's plan before each move, then after the last one (None when unknown)."""
    left = [len(step["policy_commands"]) for step in trajectory["steps"]]
    if trajectory["won"]:
        final = 0
    elif trajectory["lost"] or trajectory.get("aborted"):
        final = None
    else:
        final = trajectory.get("final_policy_length")
    return left + [final]


def compact_run(trajectory):
    return {
        "won": trajectory["won"],
        "lost": trajectory["lost"],
        "moves": trajectory["moves"],
        "tags": failure_tags(trajectory),
        "distance": distances(trajectory),
        "turns": compact_turns(trajectory),
    }


def game_start(trajectory):
    """What the model sees at the start of the game: the first user message, and its three fields."""
    step = trajectory["steps"][0]
    return {
        "intro": initial_history(trajectory["objective"], step["description"], step["inventory"])[1]["content"],
        "objective": trajectory["objective"].strip(),
        "description": step["description"].strip(),
        "inventory": step["inventory"].strip(),
    }


def build_export(dataset, split, runs):
    """Policies (with their metrics) and the games, aligned by game_id in the order of the expert's file."""
    expert_file = DATA_FOLDER / dataset / f"{split}.jsonl"
    expert = read_jsonl(expert_file)
    policies = [{ "name": "expert", "label": LABELS["expert"], "source": str(expert_file), "max_steps": None,
                  "metrics": compute_metrics(expert) }]
    trajectories = { "expert": { t["game_id"]: t for t in expert } }
    order = [t["game_id"] for t in expert]

    for run in runs:
        policy = { "name": run, "label": LABELS.get(run, run), "source": None, "max_steps": None, "metrics": None }
        policies.append(policy)
        found = find_run(dataset, split, run)
        if found is None:
            continue
        jsonl, metrics_file = found
        games = read_jsonl(jsonl)
        policy["source"] = str(jsonl)
        if metrics_file is not None:
            saved = json.loads(metrics_file.read_text())
            policy["metrics"] = saved["metrics"]
            policy["max_steps"] = saved["settings"].get("max_steps")
        else:
            policy["metrics"] = compute_metrics(games)
        trajectories[run] = { t["game_id"]: t for t in games }
        order += [t["game_id"] for t in games if t["game_id"] not in order]

    games = []
    for game_id in order:
        played = { name: by_id[game_id] for name, by_id in trajectories.items() if game_id in by_id }
        games.append({
            "id": game_id,
            **game_start(next(iter(played.values()))),
            "runs": { name: compact_run(t) for name, t in played.items() },
        })
    return { "dataset": dataset, "split": split, "policies": policies, "games": games }


def parse_args():
    parser = argparse.ArgumentParser(description="Export the games of the expert and of evaluated runs for the viewer.")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="default: every dataset of data/ with at least one evaluated run")
    parser.add_argument("--splits", nargs="+", default=["test", "val"], choices=["train", "val", "test"])
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="run names, as in results/<dataset>/")
    parser.add_argument("--output", type=Path, default=Path("viewer"), help="folder of the exported files")
    parser.add_argument("--overwrite", action="store_true", help="allow replacing existing files")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    datasets = args.datasets or sorted(d.name for d in DATA_FOLDER.iterdir() if d.is_dir())

    exports = []
    for dataset in datasets:
        for split in args.splits:
            if not (DATA_FOLDER / dataset / f"{split}.jsonl").exists():
                if args.datasets:
                    print(f"-- {dataset}/{split}: no expert trajectories in {DATA_FOLDER / dataset}, skipped")
                continue
            if not any(find_run(dataset, split, run) for run in args.runs):
                if args.datasets:
                    print(f"-- {dataset}/{split}: no evaluated run, skipped")
                continue
            exports.append((dataset, split, args.output / f"{dataset}_{split}.json.gz"))
    if not exports:
        raise SystemExit("No dataset with expert trajectories and an evaluated run.")

    existing = [str(path) for _, _, path in exports if path.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"{', '.join(existing)} already exist: pass --overwrite to replace them.")

    args.output.mkdir(parents=True, exist_ok=True)
    for dataset, split, path in exports:
        data = build_export(dataset, split, args.runs)
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        path.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))  # mtime=0: same data, same file
        played = ", ".join(p["name"] for p in data["policies"] if p["source"])
        print(f"{path}: {len(data['games'])} games ({played}), {path.stat().st_size / 1e6:.1f} MB")
