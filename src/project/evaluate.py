import argparse
import json
from pathlib import Path

from core import play
from policies import ExpertPolicy, RandomPolicy, load_llm_policy
from train import model_name

GAMES_FOLDER = Path("data/simple")
RESULTS_FOLDER = Path("results/simple")
ADAPTER_PATH = "checkpoints/final"

def compute_metrics(trajectories):
    steps = [step for t in trajectories for step in t["steps"]]
    won = [t for t in trajectories if t["won"]]
    return {
        "games": len(trajectories),
        "completion_rate": len(won) / len(trajectories),
        "mean_moves": sum(t["moves"] for t in trajectories) / len(trajectories),
        "mean_moves_when_won": sum(t["moves"] for t in won) / len(won) if won else None,
        "invalid_action_rate": sum(s["action"] not in s["admissible_commands"] for s in steps) / len(steps),
    }


def evaluate(game_files, policy, output_file=None):
    """Play every game with `policy`, save the trajectories (one per line) and return the metrics."""
    trajectories = []
    for i, game_file in enumerate(game_files, 1):
        trajectory = play(game_file, policy)
        trajectories.append(trajectory)
        result = "won" if trajectory["won"] else "not won"
        print(f"{i}/{len(game_files)} {trajectory['game_id']}: {result} in {trajectory['moves']} moves", flush=True)

    if output_file is not None:
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            for trajectory in trajectories:
                f.write(json.dumps(trajectory, ensure_ascii=False) + "\n")

    return compute_metrics(trajectories)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("policy", choices=["random", "base", "finetuned", "expert"])
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=None, help="only play the first N games")
    args = parser.parse_args()

    if args.policy == "random":
        policy = RandomPolicy()
    elif args.policy == "expert":
        policy = ExpertPolicy()
    elif args.policy == "base":
        policy = load_llm_policy(model_name)
    else:
        policy = load_llm_policy(model_name, ADAPTER_PATH)

    game_files = sorted((GAMES_FOLDER / args.split).glob("*.z8"))[:args.limit]
    metrics = evaluate(game_files, policy, RESULTS_FOLDER / f"{args.policy}_{args.split}.jsonl")
    print(json.dumps(metrics, indent=2))
