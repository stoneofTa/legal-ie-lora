import json
import sys

PRED_FILE = sys.argv[1] if len(sys.argv) > 1 else "output/baseline_predictions.jsonl"
TEST_FILE = "data/test.jsonl"

with open(TEST_FILE, "r", encoding="utf-8") as f:
    golds = [json.loads(line) for line in f if line.strip()]
with open(PRED_FILE, "r", encoding="utf-8") as f:
    preds = [json.loads(line) for line in f if line.strip()]

assert len(golds) == len(preds), f"样本数不一致: gold={len(golds)}, pred={len(preds)}"

FIELDS = ["dispute_type", "amount", "time_node", "demand"]

parse_ok = 0
field_correct = {f: 0 for f in FIELDS}
all_correct = 0
parse_fail_examples = []

for i, (gold, pred) in enumerate(zip(golds, preds)):
    gold_json = json.loads(gold["messages"][1]["content"])
    raw = pred.get("raw_output") or pred.get("generated") or pred.get("output", "")
    try:
        pred_json = json.loads(raw)
        parse_ok += 1
    except Exception:
        parse_fail_examples.append({"id": i, "raw": raw[:200]})
        continue

    all_match = True
    for f in FIELDS:
        if pred_json.get(f) == gold_json.get(f):
            field_correct[f] += 1
        else:
            all_match = False
    if all_match:
        all_correct += 1

n = len(golds)
print(f"样本数: {n}")
print(f"JSON 解析成功率: {parse_ok}/{n} = {parse_ok/n:.1%}")
for f in FIELDS:
    print(f"{f} 准确率: {field_correct[f]}/{n} = {field_correct[f]/n:.1%}")
print(f"全字段正确率: {all_correct}/{n} = {all_correct/n:.1%}")

if parse_fail_examples:
    print(f"\n解析失败示例（前 3 条）:")
    for ex in parse_fail_examples[:3]:
        print(f"  id={ex['id']}: {ex['raw']!r}")
