"""DAgger: the model plays, the expert (first of policy_commands) labels every state it reached.

Each iteration plays `--games` training games greedily, then trains with cross-entropy on the expert's commands,
on these games plus `--replay` games of the buffer (expert trajectories and earlier rollouts). A game gives one
sequence for the moves that matched the expert, plus one example per corrected move (at most `--max-corrections`).
With `--progress-agrees`, the moves that made progress count as matching and only the others are corrected.
"""

import argparse
import json
import math
import random
import time

import torch

from core import clean_action
from evaluate import adapter_base_model, compute_metrics
from policies import LLMPolicy
from process_games import build_history, format_game, load_trajectories
from rl import (CHECKPOINTS_FOLDER, DATA_FOLDER, action_log_prob, discard_after, game_files, latest_checkpoint,
                load_model, play_all, resolve_resume, save_checkpoint, save_last)

DEFAULT_ITERATIONS = 30


def expert_label(step):
    """The expert's command from the state of `step`, None when the game can no longer be won."""
    commands = step.get("policy_commands")
    return clean_action(commands[0]) if commands else None


def tokenize(tokenizer, messages, add_generation_prompt=False):
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=add_generation_prompt, tokenize=True, return_dict=True
    )["input_ids"]


def correction_example(prompt, command, tokenizer):
    """Tokenized history `prompt` followed by the expert's `command`, with the loss on the command only."""
    prompt_ids = tokenize(tokenizer, prompt, add_generation_prompt=True)
    input_ids = tokenize(tokenizer, prompt + [{"role": "assistant", "content": command}])
    if input_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("the tokens of the prompt are not a prefix of the prompt + command")
    return {"input_ids": input_ids, "labels": [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]}


def made_progress(trajectory, k):
    """Whether move k brought the game closer to the win: it won, or fewer commands are left in the expert's plan."""
    steps = trajectory["steps"]
    if k == len(steps) - 1 and trajectory.get("won"):
        return True
    before = steps[k].get("policy_commands")
    after = steps[k + 1].get("policy_commands") if k + 1 < len(steps) else None
    after_length = len(after) if after is not None else trajectory.get("final_policy_length")
    return bool(before) and bool(after_length) and after_length < len(before)


def game_examples(trajectory, tokenizer, max_corrections, rng, progress_agrees=False):
    """Examples of a played game (one sequence + one per correction) and the number of corrections.

    With `progress_agrees`, a move that made progress counts as agreeing with the expert even if it is not the
    expert's command: it is learned as is and never corrected (the expert's plan is not always the shortest).
    """
    steps = trajectory["steps"]
    labels = [expert_label(step) for step in steps]
    agrees = [
        label is not None and (step["action"] == label or (progress_agrees and made_progress(trajectory, k)))
        for k, (step, label) in enumerate(zip(steps, labels))
    ]
    examples = []

    if any(agrees):
        flagged = {**trajectory, "steps": [{**step, "noise": not agree} for step, agree in zip(steps, agrees)]}
        try:
            examples.append(format_game(flagged, tokenizer))
        except ValueError:
            pass

    wrong = [k for k, (label, agree) in enumerate(zip(labels, agrees)) if label is not None and not agree]
    if max_corrections is not None and len(wrong) > max_corrections:
        wrong = sorted(rng.sample(wrong, max_corrections))
    history = build_history(trajectory)
    corrections = 0
    for k in wrong:
        try:
            examples.append(correction_example(history[:2 + 2 * k], labels[k], tokenizer))
            corrections += 1
        except ValueError:
            pass
    return examples, corrections


def disagreement(trajectories):
    """Share of the labelled moves of the model that are not the expert's command."""
    flags = [step["action"] != label for t in trajectories for step in t["steps"]
             if (label := expert_label(step)) is not None]
    return sum(flags) / len(flags) if flags else None


def supervised_step(model, optimizer, examples, max_length, max_grad_norm):
    """One optimizer step of cross-entropy, averaged over all labelled tokens. Returns (loss, gradient norm)."""
    model.train()
    total_tokens = sum(sum(label != -100 for label in example["labels"][:max_length]) for example in examples)
    if total_tokens == 0:
        return None, None
    loss_value = 0.0
    for example in examples:
        log_prob, tokens = action_log_prob(model, example, max_length)
        if tokens:
            loss = -log_prob / total_tokens
            loss.backward()
            loss_value += loss.item()
    parameters = [p for p in model.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm).item()
    optimizer.step()
    optimizer.zero_grad()
    return loss_value, grad_norm


def expert_trajectories(datasets):
    """The expert's training trajectories of every dataset: DAgger's first iteration (behavior cloning)."""
    trajectories = []
    for dataset in datasets:
        jsonl_file = DATA_FOLDER / dataset / "train.jsonl"
        if not jsonl_file.exists():
            raise SystemExit(f"{jsonl_file} does not exist: run process_games.py {dataset} first, "
                             "or pass --no-expert-data.")
        trajectories += [light(t) for t in load_trajectories(jsonl_file) if t["won"]]
    return trajectories


def light(trajectory):
    """The trajectory without the fields training never reads (admissible commands, ...), to save memory."""
    keep = ("description", "inventory", "feedback", "action", "policy_commands", "noise")
    return {**trajectory, "steps": [{key: step[key] for key in keep if key in step} for step in trajectory["steps"]]}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an adapter with DAgger: the model plays, the expert labels the states it reached.")
    parser.add_argument("datasets", nargs="*", default=[], metavar="dataset",
                        help="dataset name(s): games are drawn from data/<dataset>/train/, validation on .../val/")
    parser.add_argument("--run-name", help="the run is saved in checkpoints/<run-name>/ (required)")
    parser.add_argument("--overwrite", action="store_true", help="allow writing into an existing run folder")
    parser.add_argument("--resume", metavar="RUN_NAME",
                        help="resume an interrupted run after its last checkpoint, with its settings (only "
                             "--iterations can be given, to train longer). Nothing else must be passed")
    parser.add_argument("--adapter", default="checkpoints/bc-large-1ep+rl-progress-large-brief-70it/final",
                        help="adapter to start from")
    parser.add_argument("--model", default=None, help="base model (default: the adapter's base model)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=35, help="maximum number of moves per game")

    rollouts = parser.add_argument_group("rollouts")
    rollouts.add_argument("--iterations", type=int, default=None,
                          help=f"number of iterations (default {DEFAULT_ITERATIONS}; with --resume: the run's)")
    rollouts.add_argument("--games", type=int, default=32, help="training games played by the model at each iteration")
    rollouts.add_argument("--temperature", type=float, default=0.0,
                          help="0 (default): greedy, the states the evaluated policy reaches. > 0: sampled commands")
    rollouts.add_argument("--rollout-batch", type=int, default=32, help="games played at the same time")
    rollouts.add_argument("--max-batch-tokens", type=int, default=16384,
                          help="maximum padded tokens per generate call (lower it if the GPU runs out of memory)")

    data = parser.add_argument_group("aggregated data")
    data.add_argument("--replay", type=int, default=32,
                      help="games of the previous iterations (and of the expert) trained on again at each iteration")
    data.add_argument("--no-expert-data", action="store_true",
                      help="do not start the buffer with the expert's trajectories (data/<dataset>/train.jsonl)")
    data.add_argument("--replay-datasets", nargs="+", default=[], metavar="dataset",
                      help="expert trajectories of these datasets are added to the buffer too (e.g. the datasets "
                           "the adapter was trained on, so that it keeps what it learned)")
    data.add_argument("--progress-agrees", action="store_true",
                      help="a move of the model that made progress (fewer commands left in the expert's plan, or "
                           "the win) is learned as is instead of being corrected: only the moves that did not "
                           "progress (invalid, loops, detours) get the expert's command")
    data.add_argument("--max-corrections", type=int, default=8,
                      help="maximum number of corrected moves per game, drawn at random (each one is an example "
                           "of its own, with the whole history)")

    training = parser.add_argument_group("training")
    training.add_argument("--lr", type=float, default=5e-5, help="learning rate")
    training.add_argument("--batch-games", type=int, default=16,
                          help="games per optimizer step (all their examples): (games + replay) / batch-games "
                               "steps per iteration")
    training.add_argument("--max-grad-norm", type=float, default=1.0)
    training.add_argument("--max-length", type=int, default=8000,
                          help="examples are cut at this many tokens (the labels after the cut are ignored)")

    validation = parser.add_argument_group("validation (greedy, as evaluate.py)")
    validation.add_argument("--eval-every", type=int, default=5,
                            help="evaluate on val and save the adapter every N iterations (and before training)")
    validation.add_argument("--val-games", type=int, default=None,
                            help="first N val games of each dataset (default: all)")
    validation.add_argument("--val-datasets", nargs="+", default=None, metavar="dataset",
                            help="validate on the val games of these datasets (default: the training datasets)")

    args = parser.parse_args()
    resolve_resume(parser, args, DEFAULT_ITERATIONS)
    if args.temperature < 0:
        parser.error("--temperature must be >= 0")
    if args.games < 1 or args.batch_games < 1 or args.replay < 0:
        parser.error("--games and --batch-games must be >= 1, --replay >= 0")
    if args.max_corrections < 0:
        parser.error("--max-corrections must be >= 0")
    return args


if __name__ == "__main__":
    args = parse_args()

    run_folder = CHECKPOINTS_FOLDER / args.run_name
    start_iteration, checkpoint = 0, None
    if args.resume:
        checkpoint = latest_checkpoint(run_folder)
        if checkpoint is None:
            raise SystemExit(f"{run_folder} has no checkpoint to resume from.")
        if not checkpoint[2]:
            raise SystemExit(f"{checkpoint[0]} has no optimizer state: the run cannot be resumed exactly.")
        start_iteration = checkpoint[1]
        if start_iteration >= args.iterations:
            raise SystemExit(f"{args.run_name} already reached iteration {start_iteration}: "
                             f"pass --iterations N with N > {start_iteration} to train longer.")
    elif run_folder.exists() and any(run_folder.iterdir()) and not args.overwrite:
        raise SystemExit(f"{run_folder} already exists: choose another --run-name, pass --overwrite, "
                         f"or --resume {args.run_name} to continue it.")
    train_files = game_files(args.datasets, "train")
    val_files = game_files(args.val_datasets or args.datasets, "val", args.val_games)
    if len(train_files) < args.games:
        raise SystemExit(f"Only {len(train_files)} training games in {', '.join(args.datasets)}.")
    buffer = [] if args.no_expert_data else expert_trajectories(args.datasets)
    buffer += expert_trajectories(args.replay_datasets)

    args.model = args.model or adapter_base_model(args.adapter)
    model, tokenizer = load_model(args.model, checkpoint[0] if checkpoint else args.adapter)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    player = LLMPolicy(model, tokenizer, temperature=args.temperature, max_batch_tokens=args.max_batch_tokens)
    greedy = LLMPolicy(model, tokenizer, max_batch_tokens=args.max_batch_tokens)

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    config = {key: value for key, value in vars(args).items() if key != "resume"}
    config_file = run_folder / "run_config.json"
    rollouts_folder = run_folder / "rollouts"
    if checkpoint:
        folder, iteration, _ = checkpoint
        state = torch.load(folder / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"Resuming {args.run_name} after iteration {iteration}, from {folder}", flush=True)
        discard_after(run_folder, iteration)
        for rollouts in sorted(rollouts_folder.glob("iteration-*.jsonl")):
            buffer += load_trajectories(rollouts)
        if json.loads(config_file.read_text()).get("iterations") != args.iterations:
            print(f"--resume: iterations of the run set to {args.iterations} in {config_file}", flush=True)
            config_file.write_text(json.dumps(config, indent=2) + "\n")
    else:
        run_folder.mkdir(parents=True, exist_ok=True)
        config_file.write_text(json.dumps(config, indent=2) + "\n")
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
        trajectories = play_all(games, player, args.max_steps, args.rollout_batch, f"iteration {iteration}")
        with open(rollouts_folder / f"iteration-{iteration:04d}.jsonl", "w") as f:
            for trajectory in trajectories:
                f.write(json.dumps(trajectory, ensure_ascii=False) + "\n")
        rollout_seconds = time.perf_counter() - start

        replayed = rng.sample(buffer, min(args.replay, len(buffer)))
        buffer += trajectories
        batch = trajectories + replayed
        rng.shuffle(batch)

        start = time.perf_counter()
        losses, grad_norms, examples_count, corrections_count = [], [], 0, 0
        for chunk in range(math.ceil(len(batch) / args.batch_games)):
            examples = []
            for trajectory in batch[chunk * args.batch_games:(chunk + 1) * args.batch_games]:
                game, corrections = game_examples(trajectory, tokenizer, args.max_corrections, rng,
                                                  args.progress_agrees)
                examples += game
                corrections_count += corrections
            examples_count += len(examples)
            loss, grad_norm = supervised_step(model, optimizer, examples, args.max_length, args.max_grad_norm)
            if loss is not None:
                losses.append(loss)
                grad_norms.append(grad_norm)

        metrics = compute_metrics(trajectories)
        log({
            "iteration": iteration,
            "won": metrics["completion_rate"],
            "invalid": metrics["invalid_action_rate"],
            "invalid_after_invalid": metrics["invalid_after_invalid_rate"],
            "mean_moves": metrics["mean_moves"],
            "disagreement": disagreement(trajectories),
            "buffer_games": len(buffer),
            "examples": examples_count,
            "corrections": corrections_count,
            "loss": round(sum(losses) / len(losses), 4) if losses else None,
            "grad_norm": round(max(grad_norms), 4) if grad_norms else None,
            "rollout_seconds": round(rollout_seconds),
            "update_seconds": round(time.perf_counter() - start),
        })

        if iteration % args.eval_every == 0 or iteration == args.iterations:
            validate(iteration)
        save_last(run_folder, iteration, model, optimizer, rng)

    final_folder = run_folder / "final"
    model.save_pretrained(str(final_folder))
    (final_folder / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    log_file.close()
    print(f"Adapter saved in {final_folder}")
