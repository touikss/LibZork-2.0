import argparse
import json
from pathlib import Path

from core import play_games
from policies import ExpertPolicy, RandomPolicy, load_llm_policy

DATA_FOLDER = Path("data")
RESULTS_FOLDER = Path("results")
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def is_invalid(step):
    """Action not in the admissible commands (case-insensitive, slightly overestimated)."""
    return step["action"].lower() not in {c.lower() for c in step["admissible_commands"]}


def rate(flags):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


def compute_metrics(trajectories):
    won = [t for t in trajectories if t["won"]]
    invalid = [[is_invalid(step) for step in t["steps"]] for t in trajectories]
    return {
        "games": len(trajectories),
        "completion_rate": len(won) / len(trajectories),
        "mean_moves": sum(t["moves"] for t in trajectories) / len(trajectories),
        "mean_moves_when_won": sum(t["moves"] for t in won) / len(won) if won else None,
        "invalid_action_rate": rate(flag for game in invalid for flag in game),
        "invalid_action_rate_when_won": rate(
            flag for t, game in zip(trajectories, invalid) if t["won"] for flag in game
        ),
        "invalid_after_invalid_rate": rate(
            flag for game in invalid for previous, flag in zip(game, game[1:]) if previous
        ),
    }


def evaluate(game_files, policy, output_file=None, max_steps=50, batch_size=1):
    """Play every game with `policy`, save the trajectories in order and return the metrics."""
    trajectories = [None] * len(game_files)
    for done, (index, trajectory) in enumerate(play_games(game_files, policy, max_steps, batch_size), 1):
        trajectories[index] = trajectory
        result = "won" if trajectory["won"] else "not won"
        print(f"{done}/{len(game_files)} {trajectory['game_id']}: {result} in {trajectory['moves']} moves", flush=True)

    if output_file is not None:
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            for trajectory in trajectories:
                f.write(json.dumps(trajectory, ensure_ascii=False) + "\n")

    return compute_metrics(trajectories)


def adapter_base_model(adapter_path):
    """Name of the base model an adapter was trained on, read from its config."""
    with open(Path(adapter_path) / "adapter_config.json") as f:
        return json.load(f)["base_model_name_or_path"]


def parse_args():
    parser = argparse.ArgumentParser(description="Play the games of a dataset with a policy and compute the metrics.")
    parser.add_argument("dataset", help="dataset name: games are read from data/<dataset>/<split>/")
    parser.add_argument("policy", choices=["random", "expert", "base", "finetuned"],
                        help="base = model without adapter, finetuned = model + LoRA adapter (needs --adapter)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=None, help="only play the first N games")
    parser.add_argument("--max-steps", type=int, default=50, help="maximum number of moves per game")
    parser.add_argument("--run-name", default=None,
                        help="name of the result files in results/<dataset>/ (default: the policy)")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed of the random policy, and of the sampling of the LLM with --temperature > 0")
    parser.add_argument("--overwrite", action="store_true", help="allow replacing existing result files")

    llm = parser.add_argument_group("LLM policies (base, finetuned)")
    llm.add_argument("--model", default=None,
                     help=f"base model (default: the adapter's base model, or {DEFAULT_MODEL})")
    llm.add_argument("--adapter", default=None, help="folder of the LoRA adapter, e.g. checkpoints/final")
    llm.add_argument("--max-batch-tokens", type=int, default=16384,
                     help="maximum padded tokens per generate call; games with long histories are generated in "
                          "smaller groups (lower it if the GPU runs out of memory)")
    llm.add_argument("--batch-size", type=int, default=8,
                     help="number of games played at the same time (lower it if the GPU runs out of memory)")
    llm.add_argument("--max-turns", type=int, default=None,
                     help="K: number of past turns kept in the prompt (default: all), same value as at training")
    llm.add_argument("--temperature", type=float, default=0.0,
                     help="0 (default): greedy, always the most likely command. > 0: the commands are sampled, "
                          "which can get the model out of a loop: in a deterministic game, a greedy policy that "
                          "comes back to a same situation tends to replay the same commands")

    args = parser.parse_args()
    if args.temperature < 0:
        parser.error("--temperature must be >= 0")
    if args.temperature > 0 and args.policy not in ("base", "finetuned"):
        parser.error("--temperature is only used by the LLM policies (base, finetuned)")
    if args.policy == "finetuned" and args.adapter is None:
        parser.error("the finetuned policy needs --adapter")
    if args.policy != "finetuned" and args.adapter is not None:
        parser.error("--adapter is only used by the finetuned policy")
    return args


if __name__ == "__main__":
    args = parse_args()

    games_folder = DATA_FOLDER / args.dataset / args.split
    game_files = sorted(games_folder.glob("*.z8"))[:args.limit]
    if not game_files:
        raise SystemExit(f"No game found in {games_folder}.")

    run = args.run_name or args.policy
    suffix = f"_limit{args.limit}" if args.limit is not None else ""
    output = RESULTS_FOLDER / args.dataset / f"{run}_{args.split}{suffix}"
    trajectories_file = Path(f"{output}.jsonl")
    metrics_file = Path(f"{output}.metrics.json")

    existing = [str(f) for f in (trajectories_file, metrics_file) if f.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"{', '.join(existing)} already exist: choose another --run-name or pass --overwrite.")

    if args.policy == "random":
        policy = RandomPolicy(args.seed)
    elif args.policy == "expert":
        policy = ExpertPolicy()
    else:
        if args.model is None:
            args.model = adapter_base_model(args.adapter) if args.adapter else DEFAULT_MODEL
        policy = load_llm_policy(args.model, args.adapter, args.max_turns, args.max_batch_tokens, args.temperature)
        if args.temperature > 0:
            import torch
            torch.manual_seed(args.seed)

    batch_size = args.batch_size if args.policy in ("base", "finetuned") else 1
    metrics = evaluate(game_files, policy, trajectories_file, args.max_steps, batch_size)

    metrics_file.write_text(json.dumps({"settings": vars(args), "metrics": metrics}, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"Results written to {trajectories_file} and {metrics_file}")
