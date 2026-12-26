import json

INPUT = "data/labeling_report.json"
OUTPUT = "data/train_messages.jsonl"

PROMPT = "从以下法律咨询中抽取争议类型、金额、时间节点、诉求，输出JSON：\n"

with open(INPUT, "r", encoding="utf-8") as f:
    lines = [l for l in f if l.strip()]

out = []
for i, line in enumerate(lines, 1):
    try:
        d = json.loads(line)
    except json.JSONDecodeError as e:
        print(f"第{i}行解析失败，跳过: {e}")
        continue

    # 兼容两种字段名
    instruction = d.get("instruction", "")
    label = d.get("json_label") or d.get("label")
    if not instruction or label is None:
        print(f"第{i}行缺字段，跳过: {list(d.keys())}")
        continue

    out.append({
        "messages": [
            {"role": "user", "content": PROMPT + instruction},
            {"role": "assistant", "content": json.dumps(label, ensure_ascii=False)},
        ]
    })

with open(OUTPUT, "w", encoding="utf-8") as f:
    for s in out:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

print(f"转换完成：{len(out)} 条 → {OUTPUT}")
