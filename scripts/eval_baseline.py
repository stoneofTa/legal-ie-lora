import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "/root/autodl-tmp/Qwen2.5-7B-Instruct"
TEST_FILE = "data/test.jsonl"
OUT_FILE = "output/baseline_predictions.jsonl"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    use_kernels=False,
    dtype=torch.bfloat16,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model.eval()

with open(TEST_FILE, "r", encoding="utf-8") as f:
    samples = [json.loads(line) for line in f if line.strip()]

results = []
for i, sample in enumerate(samples):
    user_content = sample["messages"][0]["content"]
    # Fair 0-shot baseline: same Qwen ChatML instruction format as the LoRA run.
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    results.append({
        "id": i,
        "input": user_content,
        "raw_output": generated,
    })
    print(f"[{i+1}/{len(samples)}] done", flush=True)

with open(OUT_FILE, "w", encoding="utf-8") as f:
    for result in results:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
