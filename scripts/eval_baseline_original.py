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
    # 取 user 消息作为输入，构造与训练一致的 prompt
    user_content = sample["messages"][0]["content"]
    inputs = tokenizer(user_content, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,          # 贪心解码，保证可复现
            temperature=None,
            top_p=None,
        )

    generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    results.append({
        "id": i,
        "input": user_content,
        "raw_output": generated,
    })
    print(f"[{i+1}/{len(samples)}] done")

with open(OUT_FILE, "w", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
