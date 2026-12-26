import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_ID = "/root/autodl-tmp/Qwen2.5-7B-Instruct"
DATA_FILE = "data/train.jsonl"   # 真实数据到位后改成 data/train.json

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    use_kernels=False,
    torch_dtype=torch.bfloat16,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

peft_config = LoraConfig(
    r=64, lora_alpha=128, lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

dataset = load_dataset("json", data_files=DATA_FILE, split="train")

args = SFTConfig(
    output_dir="output/lora-legal",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_steps=2,
    logging_steps=1,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=1,
    bf16=False,
    fp16=False,
    gradient_checkpointing=True,
    optim="adamw_torch",
    max_grad_norm=1.0,
    max_length=1024,
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)
trainer.train()
trainer.save_model("output/lora-legal/adapter")
