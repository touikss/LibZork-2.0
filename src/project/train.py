from peft import LoraConfig, TaskType
from trl import SFTTrainer, SFTConfig
from process_games import make_dataset

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
peft_config = LoraConfig(
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    task_type=TaskType.CAUSAL_LM, 
    inference_mode=False, 
    r=8, 
    lora_alpha=32, 
    lora_dropout=0.1
)

if __name__ == "__main__":
    train_dataset = make_dataset("data/simple/train.jsonl")
    val_dataset = make_dataset("data/simple/val.jsonl")
    training_args = SFTConfig(
        output_dir="checkpoints/simple",
        learning_rate=2e-4,
        max_length=8000,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        per_device_eval_batch_size=2,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="epoch",
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model_name,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model("checkpoints/final")