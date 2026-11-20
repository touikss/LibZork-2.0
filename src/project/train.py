import argparse
import json
from pathlib import Path

from datasets import concatenate_datasets
from peft import LoraConfig, TaskType
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

from process_games import DEFAULT_INVALID_SHARE, make_dataset, trajectories_file

DATA_FOLDER = Path("data")
CHECKPOINTS_FOLDER = Path("checkpoints")
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

LORA_TARGETS = {
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "mlp": ["gate_proj", "up_proj", "down_proj"],
}
LORA_TARGETS["all"] = LORA_TARGETS["attention"] + LORA_TARGETS["mlp"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune a model with LoRA on the expert trajectories of one or several datasets.")
    parser.add_argument("datasets", nargs="+", metavar="dataset",
                        help="dataset name(s): trajectories are read from data/<dataset>/{train,val}.jsonl "
                             "and concatenated when several are given")
    parser.add_argument("--run-name", default=None,
                        help="the run is saved in checkpoints/<run-name>/ "
                             "(default: the dataset name; required with several datasets)")
    parser.add_argument("--overwrite", action="store_true", help="allow writing into an existing run folder")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="base model")
    parser.add_argument("--seed", type=int, default=42)

    data = parser.add_argument_group("data")
    data.add_argument("--max-turns", type=int, default=None,
                      help="K: number of past turns kept in the prompt (default: all). Use the same value at evaluation")
    data.add_argument("--examples", default="step", choices=["step", "game"],
                      help="step: one example per move (prompt -> action). game: one example per game, with the loss "
                           "on all its actions; same learning signal, each game is read once instead of once per move")
    data.add_argument("--train-games", type=int, default=None,
                      help="only use the first N training games of each dataset (default: all)")
    data.add_argument("--noise", type=float, default=0.0,
                      help="train on the noisy expert's trajectories, data/<dataset>/train_noise<NOISE>.jsonl "
                           "(process_games.py --noise). Validation stays on the expert's val.jsonl, so the "
                           "val losses of all runs remain comparable")
    data.add_argument("--invalid-share", type=float, default=DEFAULT_INVALID_SHARE,
                      help="with --noise: share of invalid mistakes the trajectories were collected with "
                           "(process_games.py --invalid-share), which selects the file, e.g. train_noise0.2_invalid1.jsonl")

    lora = parser.add_argument_group("LoRA")
    lora.add_argument("--lora-r", type=int, default=8, help="rank")
    lora.add_argument("--lora-alpha", type=int, default=32, help="scaling: the update is multiplied by alpha / r")
    lora.add_argument("--lora-dropout", type=float, default=0.1)
    lora.add_argument("--lora-targets", default="all", choices=sorted(LORA_TARGETS),
                      help="which linear layers get an adapter")

    training = parser.add_argument_group("training")
    training.add_argument("--epochs", type=float, default=1)
    training.add_argument("--lr", type=float, default=2e-4, help="learning rate")
    training.add_argument("--batch-size", type=int, default=1, help="examples per GPU step")
    training.add_argument("--grad-accum", type=int, default=8,
                          help="gradient accumulation steps (effective batch = batch-size x grad-accum)")
    training.add_argument("--max-length", type=int, default=8000,
                          help="longer examples are truncated at the end, which removes the action to learn")
    training.add_argument("--eval-steps", type=int, default=100, help="evaluate on val every N optimizer steps")

    args = parser.parse_args()
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("the same dataset is listed twice")
    if args.examples == "game" and args.max_turns is not None:
        parser.error("--max-turns cannot be used with --examples game (the whole game is one sequence)")
    if args.run_name is None:
        if len(args.datasets) > 1:
            parser.error("--run-name is required when training on several datasets")
        args.run_name = args.datasets[0]
    return args


def load_examples(datasets, split, max_turns, max_games=None, tokenizer=None, noise=0.0,
                  invalid_share=DEFAULT_INVALID_SHARE):
    """Examples of `split` for every dataset: per game with `tokenizer`, the noisy expert's with `noise`."""
    parts = []
    for dataset in datasets:
        jsonl_file = trajectories_file(DATA_FOLDER / dataset, split, noise, invalid_share)
        part = make_dataset(jsonl_file, max_turns, max_games=max_games, tokenizer=tokenizer)
        print(f"  {jsonl_file}: {len(part)} examples")
        parts.append(part)
    return concatenate_datasets(parts)


if __name__ == "__main__":
    args = parse_args()

    run_folder = CHECKPOINTS_FOLDER / args.run_name
    final_folder = run_folder / "final"
    if run_folder.exists() and any(run_folder.iterdir()) and not args.overwrite:
        raise SystemExit(f"{run_folder} already exists: choose another --run-name or pass --overwrite.")

    files = [trajectories_file(DATA_FOLDER / dataset, split, args.noise if split == "train" else 0.0, args.invalid_share)
             for dataset in args.datasets for split in ("train", "val")]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"Missing trajectories: {', '.join(missing)}. Run process_games.py on these datasets first"
                         + (f" (with --splits train --noise {args.noise:g} --invalid-share {args.invalid_share:g} "
                            "for the noisy ones)." if args.noise else "."))

    tokenizer = AutoTokenizer.from_pretrained(args.model) if args.examples == "game" else None
    train_dataset = load_examples(args.datasets, "train", args.max_turns, args.train_games, tokenizer, args.noise,
                                  args.invalid_share)
    val_dataset = load_examples(args.datasets, "val", args.max_turns, tokenizer=tokenizer)
    print(f"{len(train_dataset)} training examples, {len(val_dataset)} validation examples")

    peft_config = LoraConfig(
        target_modules=LORA_TARGETS[args.lora_targets],
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    training_args = SFTConfig(
        output_dir=str(run_folder),
        learning_rate=args.lr,
        max_length=args.max_length,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=2,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="epoch",
        seed=args.seed,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=args.model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        peft_config=peft_config,
    )
    trainer.train()

    trainer.save_model(str(final_folder))
    (final_folder / "run_config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    print(f"Adapter saved in {final_folder}")
