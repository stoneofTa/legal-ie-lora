import json
import math
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer
from trl import SFTConfig, SFTTrainer


MODEL_ID = "/root/autodl-tmp/Qwen2.5-7B-Instruct"
DATA_FILE = "data/train.jsonl"
OUTPUT_DIR = "output/lora-legal"


class FullLogitsSFTTrainer(SFTTrainer):
    """SFT trainer that uses the standard causal-LM loss instead of TRL's fused kernel.

    TRL 1.20.0's ChunkedLogProbFunctionBackward returned NaN gradients on this
    environment (PyTorch 2.16.0 + transformers 5.27.1), even when bf16 autocast
    was enabled. The full-logits path uses transformers' standard FP32 loss.
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        return Trainer.compute_loss(
            self,
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    use_kernels=False,
    dtype=torch.bfloat16,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

peft_config = LoraConfig(
    r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

dataset = load_dataset("json", data_files=DATA_FILE, split="train")

args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_steps=2,
    logging_steps=1,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,
    bf16=True,
    fp16=False,
    gradient_checkpointing=True,
    optim="adamw_torch",
    max_grad_norm=1.0,
    max_length=1024,
    seed=42,
    report_to="none",
)

trainer = FullLogitsSFTTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)
trainer.train()

train_steps = [
    item for item in trainer.state.log_history
    if "grad_norm" in item and "loss" in item
]
if not train_steps or any(
    not math.isfinite(item["grad_norm"]) or not math.isfinite(item["loss"])
    for item in train_steps
):
    raise RuntimeError("Training produced a non-finite loss or gradient norm; refusing to save.")

bad_params = sum(
    1 for _, param in trainer.model.named_parameters()
    if "lora_" in _ and not torch.isfinite(param).all()
)
if bad_params:
    raise RuntimeError(f"Found {bad_params} non-finite LoRA tensors; refusing to save.")

adapter_dir = Path(OUTPUT_DIR) / "adapter"
trainer.save_model(str(adapter_dir))

metrics = {
    "num_optimizer_steps": len(train_steps),
    "first_step": train_steps[0],
    "last_step": train_steps[-1],
    "all_losses_finite": True,
    "all_grad_norms_finite": True,
    "nonfinite_lora_tensors": bad_params,
    "peak_cuda_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
    "train_runtime_seconds": trainer.state.log_history[-1].get("train_runtime"),
}
(Path(OUTPUT_DIR) / "train_metrics.json").write_text(
    json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("TRAIN_METRICS", json.dumps(metrics, ensure_ascii=False), flush=True)
