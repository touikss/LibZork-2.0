import argparse
import json
from pathlib import Path

from peft import LoraConfig, TaskType
from trl import SFTConfig, SFTTrainer

from process_games import make_dataset

DATA_FOLDER = Path("data")
CHECKPOINTS_FOLDER = Path("checkpoints")
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

LORA_TARGETS = {
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "mlp": ["gate_proj", "up_proj", "down_proj"],
}
LORA_TARGETS["all"] = LORA_TARGETS["attention"] + LORA_TARGETS["mlp"]


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a model with LoRA on the expert trajectories of a dataset.")
    parser.add_argument("dataset", help="dataset name: trajectories are read from data/<dataset>/{train,val}.jsonl")
    parser.add_argument("--run-name", default=None,
                        help="the run is saved in checkpoints/<run-name>/ (default: the dataset name)")
    parser.add_argument("--overwrite", action="store_true", help="allow writing into an existing run folder")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="base model")
    parser.add_argument("--seed", type=int, default=42)

    data = parser.add_argument_group("data")
    data.add_argument("--max-turns", type=int, default=None,
                      help="K: number of past turns kept in the prompt (default: all). Use the same value at evaluation")
    data.add_argument("--train-games", type=int, default=None,
                      help="only use the first N training games (default: all)")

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
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    dataset_folder = DATA_FOLDER / args.dataset
    run_folder = CHECKPOINTS_FOLDER / (args.run_name or args.dataset)
    final_folder = run_folder / "final"
    if run_folder.exists() and any(run_folder.iterdir()) and not args.overwrite:
        raise SystemExit(f"{run_folder} already exists: choose another --run-name or pass --overwrite.")

    train_dataset = make_dataset(dataset_folder / "train.jsonl", args.max_turns, max_games=args.train_games)
    val_dataset = make_dataset(dataset_folder / "val.jsonl", args.max_turns)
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
