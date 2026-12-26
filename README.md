```markdown
# legal-ie-lora

基于 Qwen2.5-7B-Instruct 的 LoRA 微调项目，用于中文法律咨询文本的结构化信息抽取。

## 任务

输入一段非结构化的法律咨询原文，输出固定 schema 的 JSON：

```json
{
  "dispute_type": "劳动纠纷",
  "amount": "未提及",
  "time_node": "试用期",
  "demand": "赔偿金"
}
```

四个字段的定义：

| 字段 | 含义 |
|---|---|
| `dispute_type` | 争议类型（合同纠纷 / 劳动纠纷 / 婚姻家庭） |
| `amount` | 涉及金额，未提及则填 "未提及" |
| `time_node` | 关键时间节点（如"试用期""2023年3月"） |
| `demand` | 用户诉求（如"赔偿金""追讨货款"） |

## 方法

- **基座模型**：Qwen2.5-7B-Instruct
- **微调方法**：LoRA（r=64, lora_alpha=128, lora_dropout=0.05, target_modules=all-linear）
- **训练框架**：Transformers + PEFT + TRL SFTTrainer
- **训练配置**：3 epochs, learning_rate=1e-4, per_device_train_batch_size=2, gradient_accumulation_steps=8, max_length=1024, bf16=False（fp32 训练）
- **数据**：558 条法律咨询样本，按 `dispute_type` 分层切分，测试集 56 条（合同纠纷 38 / 劳动纠纷 11 / 婚姻家庭 7），训练集 502 条

## 结果

评测集为 56 条分层抽样的测试样本，解码使用贪心策略（`do_sample=False`），prompt 在基座与微调模型间保持一致。

| 指标 | 基座（0-shot） | LoRA 微调后 |
|---|---|---|
| JSON 解析成功率 | 0.0% (0/56) | **100.0% (56/56)** |
| `dispute_type` 准确率 | 0.0% | **94.6% (53/56)** |
| `amount` 准确率 | 0.0% | **100.0% (56/56)** |
| `time_node` 准确率 | 0.0% | 32.1% (18/56) |
| `demand` 准确率 | 0.0% | 41.1% (23/56) |
| 全字段正确率 | 0.0% | 16.1% (9/56) |

### 结果分析

**格式遵循是微调最确定的收益。** 基座模型在 0-shot 下输出混有中文解释、Markdown 代码块和中文键名，JSON 解析成功率为 0%。微调后 56 条全部输出合法 JSON，解析成功率 100%。

**`dispute_type` 和 `amount` 表现稳定。** 争议类型只有三个类别，金额字段的取值模式相对固定（"X万元""未提及"），模型学得比较扎实。

**`time_node` 和 `demand` 准确率偏低，主要原因是严格字符串匹配口径。** 这两个字段的标注值较长、表述多样，例如 `demand` 的标注可能是"确认房屋归己所有、拒绝分割增值收益"，模型输出"确认房屋归己所有"会被判错。字段级准确率用的是完全匹配（`==`），没有做语义等价判断，因此低估了模型的实际抽取能力。后续可以引入字段级 F1 或 LLM-as-judge 做补充评估。

**全字段正确率 16.1% 偏低，是四个字段严格匹配的联合结果。** 只要有一个字段表述不一致，整条样本就算错。`time_node` 和 `demand` 的严格匹配拉低了联合指标，这不代表模型整体不可用，而是说明当前评测口径对长文本字段过于苛刻。

## 复现

```bash
# 1. 环境
pip install transformers peft trl datasets accelerate bitsandbytes modelscope

# 2. 下载模型（ModelScope）
python scripts/download_model.py

# 3. 数据切分
python scripts/split_data.py

# 4. 基座推理与打分
python scripts/eval_baseline.py
python scripts/score.py output/baseline_predictions.jsonl

# 5. LoRA 训练
python scripts/train_lora.py

# 6. 微调模型推理与打分
python scripts/eval_lora.py
python scripts/score.py output/lora_predictions.jsonl
```

## 已知问题与后续改进

- `time_node` / `demand` 的严格匹配口径低估了抽取质量，后续引入字段级 F1 或语义匹配评估
- 训练中曾出现 `grad_norm: nan`，通过关闭 bf16/fp16、降低学习率、去掉 `modules_to_save` 解决
- 微调后推理输出曾出现感叹号乱码，定位为 Qwen2.5 tied embeddings 加载问题，当前通过推理时手动绑定 `lm_head` 与 `embed_tokens` 权重处理
```

### 几个写法上的取舍

**如实写低分字段，不藏。** `time_node` 32.1%、`demand` 41.1% 不好看，但面试官看到 100% 的解析成功率后一定会追问字段准确率。你主动在 README 里解释“严格字符串匹配口径低估了实际能力”，比被问出来再解释要主动得多。

**全字段正确率 16.1% 要给出归因。** 这个数字单独看很低，但它是由四个字段严格匹配的联合结果，`time_node` 和 `demand` 两个长文本字段拉低了整体。README 里写清楚这一点，面试官能理解这不是模型“整体失败”，而是评测口径的问题。

**“已知问题”里写训练踩坑，是加分项。** `grad_norm: nan` 和感叹号乱码这两个问题你实际遇到过并解决了，写进 README 比只写“训练成功”更能体现工程能力。面试时这两个点都可以展开讲五分钟。

**结果表里基座一列全是 0%，不要觉得难看。** 0% → 100% 的解析成功率对比，本身就是这个项目最清晰的故事：基座模型能做语义理解，但不会遵循固定 schema，微调解决的是格式遵循问题。
