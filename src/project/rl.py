"""Policy gradient on whole games (GRPO-style), starting from a fine-tuned adapter.

Each iteration plays `--games` training games `--group-size` times, with sampling. Reward: 1 if won, minus
penalties per move and per invalid command, plus `--progress-weight` x progress. Advantage: reward minus the mean
of its group (no value network). Update: on-policy REINFORCE on the log-probabilities of the played commands.
"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from core import play_games
from evaluate import adapter_base_model, compute_metrics, is_invalid
from policies import LLMPolicy
from process_games import format_game

DATA_FOLDER = Path("data")
CHECKPOINTS_FOLDER = Path("checkpoints")
DEFAULT_ITERATIONS = 50


def progress(trajectory):
    """Share of the way to the goal covered: (L0 - L) / L0 in [-1, 1], L = length of the winning policy.

    Potential-based shaping (Ng et al., 1999): going back and forth earns nothing. -1 if lost or unwinnable.
    """
    if trajectory["won"]:
        return 1.0
    initial = len(trajectory["steps"][0]["policy_commands"])
    final = trajectory.get("final_policy_length")
    if trajectory["lost"] or not final or not initial:
        return -1.0
    return max(-1.0, (initial - final) / initial)


def reward(trajectory, max_steps, move_penalty, invalid_penalty, progress_weight=0.0):
    """1 if won, minus the move and invalid penalties, plus `progress_weight` x progress.

    A game not won counts max_steps moves and a defeat gets the lowest reward: ending early never pays.
    """
    shaping = progress_weight * progress(trajectory) if progress_weight else 0.0
    if trajectory["lost"]:
        return -(move_penalty + invalid_penalty) * max_steps + shaping
    invalid = sum(is_invalid(step) for step in trajectory["steps"])
    moves = trajectory["moves"] if trajectory["won"] else max_steps
    return float(trajectory["won"]) - move_penalty * moves - invalid_penalty * invalid + shaping


def group_advantages(rewards, group_size):
    """Reward minus the mean reward of its group; groups are consecutive blocks of `group_size` attempts."""
    advantages = []
    for start in range(0, len(rewards), group_size):
        group = rewards[start:start + group_size]
        mean = sum(group) / len(group)
        advantages += [r - mean for r in group]
    return advantages


def action_log_prob(model, example, max_length):
    """Sum and number of the log-probabilities of the action tokens of a game, cut at `max_length` tokens."""
    device = model.device
    input_ids = torch.tensor([example["input_ids"][:max_length]], device=device)
    labels = torch.tensor(example["labels"][:max_length], device=device)
    targets = (labels != -100).nonzero().squeeze(1)
    if len(targets) == 0:
        return None, 0
    logits = model(input_ids=input_ids, logits_to_keep=targets - 1, use_cache=False).logits[0].float()
    log_probs = torch.log_softmax(logits, dim=-1).gather(1, labels[targets].unsqueeze(1)).squeeze(1)
    return log_probs.sum(), len(targets)


def policy_gradient_step(model, optimizer, examples, advantages, max_length, max_grad_norm):
    """One step on -advantage x log-probability, averaged over the action tokens. Returns the gradient norm."""
    model.train()
    total_tokens = sum(sum(label != -100 for label in example["labels"][:max_length]) for example in examples)
    for example, advantage in zip(examples, advantages):
        log_prob, tokens = action_log_prob(model, example, max_length)
        if tokens:
            (-advantage * log_prob / total_tokens).backward()
    parameters = [p for p in model.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm).item()
    optimizer.step()
    optimizer.zero_grad()
    return grad_norm


def play_all(game_files, policy, max_steps, batch_size, label):
    """Trajectories of `game_files`, in the same order. Prints the progress about 4 times."""
    trajectories = [None] * len(game_files)
    every = max(1, len(game_files) // 4)
    for done, (index, trajectory) in enumerate(play_games(game_files, policy, max_steps, batch_size), 1):
        trajectories[index] = trajectory
        if done % every == 0 or done == len(game_files):
            print(f"  [{label}] {done}/{len(game_files)} games played", flush=True)
    return trajectories


def game_files(datasets, split, limit=None):
    """The games of `split` of every dataset (the first `limit` of each one)."""
    files = []
    for dataset in datasets:
        files += sorted((DATA_FOLDER / dataset / split).glob("*.z8"))[:limit]
    return files


def save_checkpoint(folder, iteration, model, optimizer, rng):
    """Adapter, optimizer state and random generators. trainer_state.json, written last, marks a complete save."""
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(folder))
    torch.save({
        "optimizer": optimizer.state_dict(),
        "python_rng": rng.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
    }, folder / "trainer_state.pt")
    (folder / "trainer_state.json").write_text(json.dumps({"iteration": iteration}) + "\n")


def save_last(run_folder, iteration, model, optimizer, rng):
    """Checkpoint in <run>/last/, replaced through last.tmp/ and last.old/ so that one always stays complete."""
    tmp, last, old = run_folder / "last.tmp", run_folder / "last", run_folder / "last.old"
    shutil.rmtree(tmp, ignore_errors=True)
    save_checkpoint(tmp, iteration, model, optimizer, rng)
    if last.exists():
        shutil.rmtree(old, ignore_errors=True)
        last.rename(old)
    tmp.rename(last)
    shutil.rmtree(old, ignore_errors=True)


def latest_checkpoint(run_folder):
    """(folder, iteration, has_state) of the most advanced checkpoint of a run, or None."""
    best = None
    for folder in [run_folder / "last", run_folder / "last.old", *sorted(run_folder.glob("iteration-*"))]:
        if not (folder / "adapter_config.json").exists():
            continue
        state_file = folder / "trainer_state.json"
        if state_file.exists():
            iteration, has_state = json.loads(state_file.read_text())["iteration"], True
        elif folder.name.startswith("iteration-"):
            iteration, has_state = int(folder.name.removeprefix("iteration-")), False
        else:
            continue
        if best is None or iteration > best[1]:
            best = (folder, iteration, has_state)
    return best


def discard_after(run_folder, iteration):
    """Remove what a run wrote after `iteration` (log entries, rollouts): the resumed run plays them again."""
    log_file = run_folder / "log.jsonl"
    lines = log_file.read_text().splitlines(keepends=True) if log_file.exists() else []
    def before(line):
        try:
            return json.loads(line)["iteration"] <= iteration
        except json.JSONDecodeError:
            return False
    kept = [line for line in lines if before(line)]
    if len(kept) < len(lines):
        print(f"--resume: {len(lines) - len(kept)} log entries after iteration {iteration} discarded", flush=True)
        log_file.write_text("".join(kept))
    for rollouts in sorted((run_folder / "rollouts").glob("iteration-*.jsonl")):
        if int(rollouts.stem.removeprefix("iteration-")) > iteration:
            print(f"--resume: {rollouts} discarded (after iteration {iteration})", flush=True)
            rollouts.unlink()


def load_model(model_name, adapter_path):
    """Base model + the LoRA adapter to train, without dropout (log-probabilities of the policy that played)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto", device_map="auto")
    model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, tokenizer


def resolve_resume(parser, args, default_iterations):
    """With --resume: the settings of the run (only --iterations may change). Without: check the required arguments."""
    if args.resume:
        if args.overwrite:
            parser.error("--resume and --overwrite cannot be used together")
        given = [action.option_strings[0] if action.option_strings else action.dest for action in parser._actions
                 if action.dest not in ("help", "resume", "iterations")
                 and getattr(args, action.dest) != action.default]
        if given:
            parser.error(f"--resume takes the settings of the run, only --iterations can be given: remove {given}")
        config_file = CHECKPOINTS_FOLDER / args.resume / "run_config.json"
        if not config_file.exists():
            parser.error(f"{config_file} does not exist: no run to resume")
        name, iterations = args.resume, args.iterations
        vars(args).update(json.loads(config_file.read_text()))
        args.run_name, args.resume, args.overwrite = name, name, False
        args.iterations = iterations or args.iterations
    else:
        if not args.datasets or not args.run_name:
            parser.error("the datasets and --run-name are required (or --resume <run-name>)")
        args.iterations = args.iterations or default_iterations


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an adapter by reinforcement learning on its own games (GRPO-style policy gradient).")
    parser.add_argument("datasets", nargs="*", default=[], metavar="dataset",
                        help="dataset name(s): games are drawn from data/<dataset>/train/, validation on .../val/")
    parser.add_argument("--run-name", help="the run is saved in checkpoints/<run-name>/ (required)")
    parser.add_argument("--overwrite", action="store_true", help="allow writing into an existing run folder")
    parser.add_argument("--resume", metavar="RUN_NAME",
                        help="resume an interrupted run after its last checkpoint, with its settings (only "
                             "--iterations can be given, to train longer). Nothing else must be passed")
    parser.add_argument("--adapter", default="checkpoints/bc-large-1ep/final", help="adapter to start from")
    parser.add_argument("--model", default=None, help="base model (default: the adapter's base model)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=35, help="maximum number of moves per game")

    rollouts = parser.add_argument_group("rollouts")
    rollouts.add_argument("--iterations", type=int, default=None,
                          help=f"number of updates (default {DEFAULT_ITERATIONS}; with --resume: the run's)")
    rollouts.add_argument("--games", type=int, default=8, help="training games drawn at each iteration")
    rollouts.add_argument("--group-size", type=int, default=8, help="attempts at each game (G of GRPO)")
    rollouts.add_argument("--temperature", type=float, default=1.0,
                          help="sampling temperature of the rollouts (the evaluation stays greedy)")
    rollouts.add_argument("--rollout-batch", type=int, default=64,
                          help="games played at the same time (default: all the attempts of an iteration)")
    rollouts.add_argument("--max-batch-tokens", type=int, default=16384,
                          help="maximum padded tokens per generate call (lower it if the GPU runs out of memory)")
    rollouts.add_argument("--no-save-rollouts", action="store_true",
                          help="do not save the games of each iteration in checkpoints/<run-name>/rollouts/")

    rewards = parser.add_argument_group("reward")
    rewards.add_argument("--move-penalty", type=float, default=0.01,
                         help="subtracted per move: shorter wins are better")
    rewards.add_argument("--invalid-penalty", type=float, default=0.01,
                         help="subtracted per invalid command (not in admissible_commands)")
    rewards.add_argument("--progress-weight", type=float, default=0.0,
                         help="weight of the progress bonus (share of the winning policy covered, in [-1, 1]; "
                              "potential-based shaping). 0 (default): reward of the win only")

    training = parser.add_argument_group("training")
    training.add_argument("--lr", type=float, default=1e-5, help="learning rate")
    training.add_argument("--max-grad-norm", type=float, default=1.0)
    training.add_argument("--max-length", type=int, default=8000,
                          help="games are cut at this many tokens for the update (actions after the cut are ignored)")

    validation = parser.add_argument_group("validation (greedy, as evaluate.py)")
    validation.add_argument("--eval-every", type=int, default=10,
                            help="evaluate on val and save the adapter every N iterations (and before training)")
    validation.add_argument("--val-games", type=int, default=25, help="first N val games of each dataset")

    args = parser.parse_args()
    resolve_resume(parser, args, DEFAULT_ITERATIONS)
    if args.temperature <= 0:
        parser.error("--temperature must be > 0: the attempts of a group must differ")
    if args.group_size < 2:
        parser.error("--group-size must be at least 2: the advantage compares the attempts at a game")
    if args.progress_weight < 0:
        parser.error("--progress-weight must be >= 0")
    return args


if __name__ == "__main__":
    args = parse_args()

    run_folder = CHECKPOINTS_FOLDER / args.run_name
    start_iteration, checkpoint = 0, None
    if args.resume:
        checkpoint = latest_checkpoint(run_folder)
        if checkpoint is None:
            raise SystemExit(f"{run_folder} has no checkpoint to resume from.")
        start_iteration = checkpoint[1]
        if start_iteration >= args.iterations:
            raise SystemExit(f"{args.run_name} already reached iteration {start_iteration}: "
                             f"pass --iterations N with N > {start_iteration} to train longer.")
    elif run_folder.exists() and any(run_folder.iterdir()) and not args.overwrite:
        raise SystemExit(f"{run_folder} already exists: choose another --run-name, pass --overwrite, "
                         f"or --resume {args.run_name} to continue it.")
    train_files = game_files(args.datasets, "train")
    val_files = game_files(args.datasets, "val", args.val_games)
    if len(train_files) < args.games:
        raise SystemExit(f"Only {len(train_files)} training games in {', '.join(args.datasets)}.")

    args.model = args.model or adapter_base_model(args.adapter)
    model, tokenizer = load_model(args.model, checkpoint[0] if checkpoint else args.adapter)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sampler = LLMPolicy(model, tokenizer, temperature=args.temperature, max_batch_tokens=args.max_batch_tokens)
    greedy = LLMPolicy(model, tokenizer, max_batch_tokens=args.max_batch_tokens)

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    config = {key: value for key, value in vars(args).items() if key != "resume"}
    config_file = run_folder / "run_config.json"
    if checkpoint:
        folder, iteration, has_state = checkpoint
        if has_state:
            state = torch.load(folder / "trainer_state.pt", map_location="cpu", weights_only=False)
            optimizer.load_state_dict(state["optimizer"])
            rng.setstate(state["python_rng"])
            torch.set_rng_state(state["torch_rng"])
            torch.cuda.set_rng_state_all(state["cuda_rng"])
            print(f"Resuming {args.run_name} after iteration {iteration}, from {folder}", flush=True)
        else:
            for _ in range(iteration):
                rng.sample(train_files, args.games)
            torch.manual_seed(args.seed + iteration)
            print(f"Resuming {args.run_name} after iteration {iteration}, from {folder}: no optimizer state saved, "
                  "AdamW restarts", flush=True)
        discard_after(run_folder, iteration)
        if json.loads(config_file.read_text()).get("iterations") != args.iterations:
            print(f"--resume: iterations of the run set to {args.iterations} in {config_file}", flush=True)
            config_file.write_text(json.dumps(config, indent=2) + "\n")
    else:
        run_folder.mkdir(parents=True, exist_ok=True)
        config_file.write_text(json.dumps(config, indent=2) + "\n")
    rollouts_folder = run_folder / "rollouts"
    if not args.no_save_rollouts:
        rollouts_folder.mkdir(exist_ok=True)
    log_file = open(run_folder / "log.jsonl", "a" if checkpoint else "w")

    def log(entry):
        log_file.write(json.dumps(entry) + "\n")
        log_file.flush()
        print(json.dumps(entry), flush=True)

    def validate(iteration):
        start = time.perf_counter()
        metrics = compute_metrics(play_all(val_files, greedy, args.max_steps, args.rollout_batch,
                                           f"validation {iteration}"))
        log({"iteration": iteration, "val": metrics, "seconds": round(time.perf_counter() - start)})
        if iteration > 0:
            save_checkpoint(run_folder / f"iteration-{iteration:04d}", iteration, model, optimizer, rng)

    if not checkpoint:
        validate(0)

    for iteration in range(start_iteration + 1, args.iterations + 1):
        start = time.perf_counter()
        games = rng.sample(train_files, args.games)
        attempts = [game for game in games for _ in range(args.group_size)]
        trajectories = play_all(attempts, sampler, args.max_steps, args.rollout_batch, f"iteration {iteration}")
        rewards = [reward(t, args.max_steps, args.move_penalty, args.invalid_penalty, args.progress_weight)
                   for t in trajectories]
        progresses = [progress(t) for t in trajectories]
        advantages = group_advantages(rewards, args.group_size)
        rollout_seconds = time.perf_counter() - start

        examples, used_advantages, skipped = [], [], 0
        for trajectory, advantage in zip(trajectories, advantages):
            if advantage == 0:
                continue
            try:
                examples.append(format_game(trajectory, tokenizer))
                used_advantages.append(advantage)
            except ValueError:
                skipped += 1

        start = time.perf_counter()
        grad_norm = policy_gradient_step(model, optimizer, examples, used_advantages, args.max_length,
                                         args.max_grad_norm) if examples else None

        metrics = compute_metrics(trajectories)
        groups = [rewards[i:i + args.group_size] for i in range(0, len(rewards), args.group_size)]
        log({
            "iteration": iteration,
            "reward": round(sum(rewards) / len(rewards), 4),
            "won": metrics["completion_rate"],
            "progress": round(sum(progresses) / len(progresses), 4),
            "invalid": metrics["invalid_action_rate"],
            "invalid_after_invalid": metrics["invalid_after_invalid_rate"],
            "mean_moves": metrics["mean_moves"],
            "groups_with_signal": sum(len(set(group)) > 1 for group in groups),
            "games_trained": len(examples),
            "games_skipped": skipped,
            "grad_norm": grad_norm,
            "rollout_seconds": round(rollout_seconds),
            "update_seconds": round(time.perf_counter() - start),
        })

        if not args.no_save_rollouts:
            with open(rollouts_folder / f"iteration-{iteration:04d}.jsonl", "w") as f:
                for i, (trajectory, r, p, a) in enumerate(zip(trajectories, rewards, progresses, advantages)):
                    entry = {**trajectory, "group": i // args.group_size, "reward": r, "progress": p, "advantage": a}
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        if iteration % args.eval_every == 0 or iteration == args.iterations:
            validate(iteration)
        save_last(run_folder, iteration, model, optimizer, rng)

    final_folder = run_folder / "final"
    model.save_pretrained(str(final_folder))
    (final_folder / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    log_file.close()
    print(f"Adapter saved in {final_folder}")
