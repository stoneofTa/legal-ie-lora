# legal-ie-qlora 错误与修正记录

本文记录排查 `grad_norm` 变 NaN、loss 塌缩为 0 时遇到的项目错误、错误写法、修正写法及验证方法。

运行环境：AutoDL RTX 4090 48GB，PyTorch 2.16.0+cu132、Transformers 5.27.1、PEFT 0.22.0、TRL 1.20.0。

## 错误速览

| 编号 | 错误 | 后果 | 修正 |
|---|---|---|---|
| 1 | 基座加载为 `bfloat16`，训练却设置 `bf16=False, fp16=False` | 训练精度配置错误，加重数值不稳定 | 设置 `bf16=True, fp16=False` |
| 2 | 使用 TRL `SFTTrainer` 默认的 fused LM head / `ChunkedLogProbFunction` 反向路径 | 主因：反向梯度返回 NaN，继而全部 LoRA 权重变 NaN | 覆盖 `compute_loss`，改用标准完整 logits 损失 |
| 3 | 训练结束后不做有限值检查，直接保存适配器 | 全 NaN 适配器仍被写入磁盘并用于推理 | 保存前检查 loss、grad_norm 和 LoRA 权重 |
| 4 | 推理时把原始 user 文本直接送入 Instruct 模型，没有应用 Qwen ChatML 模板 | 推理格式与训练格式不一致，输出 Markdown、中文键或解释文字 | 基线和 LoRA 推理统一使用 `apply_chat_template` |
| 5 | 用字符串包含关系判断 PEFT 实际挂载了哪些模块 | 把 `lora_embedding_A/B` 误报成 LoRA 已应用到 embedding 层 | 删除这段误导性检查 |

下面逐项给出错误写法、修正写法和验证结果。

---

## 错误 1：训练精度配置与模型 dtype 不一致

### 原本的错误写法

```python
# scripts/train_lora.py（原版）
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    use_kernels=False,
    torch_dtype=torch.bfloat16,
)

args = SFTConfig(
    # ...
    bf16=False,
    fp16=False,
    gradient_checkpointing=True,
    optim="adamw_torch",
    max_grad_norm=1.0,
    max_length=1024,
)
```

### 问题说明

模型权重被加载为 `bfloat16`，但 `SFTConfig` 又显式关闭了 `bf16` 和 `fp16` 两种混合精度模式。RTX 4090 支持 BF16；这里的配置与模型精度、目标训练方式不一致。

不过，**这不是唯一的根因**。实测只改成 `bf16=True` 后仍然出现 NaN：

| 配置 | step 1 grad_norm | step 2 grad_norm | step 3 grad_norm |
|---|---:|---:|---:|
| 原版：`bf16=False, fp16=False` | 7.2907 | NaN | NaN |
| 仅修复：`bf16=True, fp16=False` | 7.2912 | 7.3221 | NaN |

因此还不能在只改这一处后停止排查，必须继续检查“仅修复版”在第 3 步产生的 NaN。

### 修正后的写法

```python
args = SFTConfig(
    # ...
    bf16=True,
    fp16=False,
    gradient_checkpointing=True,
    optim="adamw_torch",
    max_grad_norm=1.0,
    max_length=1024,
    seed=42,
    report_to="none",
)
```

同时将旧参数名 `torch_dtype=torch.bfloat16` 更新为当前 Transformers 版本推荐的 `dtype=torch.bfloat16`，消除弃用警告。

---

## 错误 2：TRL fused LM head 的自定义反向产生 NaN

这是导致旧训练失败的主要错误。

### 原本的错误写法

`train_lora.py` 直接使用默认的 `SFTTrainer`：

```python
from trl import SFTConfig, SFTTrainer

# ...
trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)
trainer.train()
trainer.save_model("output/lora-legal/adapter")
```

这段代码本身没有显式调用 fused loss。问题在于 TRL 1.20.0 的 `SFTTrainer` 会自动给模型挂上 fused LM head，并在自己的 `compute_loss` 中走下面的路径：

```python
# 环境中 TRL 1.20.0 的内部调用（不是项目手写的代码）
outputs = model(**inputs, fused_lm_head=True)
per_token_loss = -outputs.log_probs
# ...
```

该路径最终调用：

```text
trl/trainer/utils.py
  _ChunkedLogProbFunction.apply(...)
  └─ 反向：ChunkedLogProbFunctionBackward
```

### 现象与定位

旧训练：

```text
step 1: loss=3.2884, grad_norm=7.2907
step 2: grad_norm=NaN
step 3 起: loss=0, grad_norm=NaN
```

旧适配器的 392 个 LoRA 张量、161,480,704 个参数全部为 NaN，旧 LoRA 推理输出几乎全是 `!!!!!!!!`。

对“仅将 `bf16` 改为 `True`”的版本开启异常检测：

```python
torch.autograd.set_detect_anomaly(True)
trainer.train()
```

最先报错的是：

```text
RuntimeError: Function 'ChunkedLogProbFunctionBackward' returned nan values in its 0th output.
```

报错前一步的前向 loss 仍为有限的 `2.65`，LoRA 权重也仍有限。也就是说，是 fused log-prob 自定义反向先返回了 NaN 梯度；随后 AdamW 用该梯度更新，将全部 LoRA 权重和优化器动量污染为 NaN。之后的 `loss=0` 是权重被污染后的表象，不是正常收敛。

这可以排除“数据中有坏样本”“学习率一开始就必然爆炸”等解释：训练/测试数据格式完整、JSON 标签可解析、训练与测试无文本重叠；将自定义损失替换为标准损失后，完全相同的学习率和 batch 设置下梯度正常。

### 修正后的写法

在 `scripts/train_lora.py` 中继承 `SFTTrainer`，覆盖 `compute_loss`，直接调用 Transformers 的标准 `Trainer.compute_loss`，使用完整 logits 计算因果语言模型损失，从而不再进入 fused log-prob 的自定义反向内核：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer
from trl import SFTConfig, SFTTrainer


class FullLogitsSFTTrainer(SFTTrainer):
    """使用标准因果语言模型损失，绕过 TRL 的 fused log-prob 内核。"""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        return Trainer.compute_loss(
            self,
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


# ...
trainer = FullLogitsSFTTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)
trainer.train()
```

### 验证

保持数据顺序、LoRA 参数、学习率、batch、梯度累积等不变，仅切换损失路径后：

| step | loss | grad_norm |
|---:|---:|---:|
| 1 | 3.2885 | 7.2932 |
| 2 | 3.2816 | 7.3156 |
| 3 | 2.5949 | 3.6351 |

完整训练共 96 步，全部 loss 和 grad_norm 有限；末步 loss 为 0.5186，grad_norm 为 0.9304；保存后 LoRA 权重无 NaN、无 Inf。

---

## 错误 3：训练结束后未校验就保存 NaN 适配器

### 原本的错误写法

```python
trainer.train()
trainer.save_model("output/lora-legal/adapter")
```

即使训练已经出现 NaN，原脚本仍会正常保存 `adapter_model.safetensors`，后续 `eval_lora.py` 也能把它加载进模型，最终输出大量 `!`。

### 修正后的写法

保存前检查所有日志步的 `loss`、`grad_norm`，以及全部 LoRA 参数的有限性；发现问题直接抛出异常，不覆盖正常适配器：

```python
import math
from pathlib import Path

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
    1 for name, param in trainer.model.named_parameters()
    if "lora_" in name and not torch.isfinite(param).all()
)
if bad_params:
    raise RuntimeError(f"Found {bad_params} non-finite LoRA tensors; refusing to save.")

trainer.save_model("output/lora-legal/adapter")
```

最终还在 `output/lora-legal/train_metrics.json` 中记录了总步数、首尾步指标、有限性检查结果、峰值显存和训练时间，方便复核。

---

## 错误 4：评测推理未使用训练时的 Qwen ChatML 模板

### 原本的错误写法

`eval_baseline.py` 和 `eval_lora.py` 都是直接对 user 字符串编码：

```python
for i, sample in enumerate(samples):
    user_content = sample["messages"][0]["content"]
    inputs = tokenizer(user_content, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
```

### 问题说明

训练数据是 `messages` 对话格式，`SFTTrainer` 会套用 Qwen 的 ChatML 模板进行训练；推理时却把裸文本直接送入 Instruct 模型，缺少 `<|im_start|>user ... <|im_end|><|im_start|>assistant` 结构。于是基座模型经常把输入当作普通续写，输出 Markdown 代码围栏、中文键、解释文字或额外内容，不符合固定四字段 JSON 的要求。

旧版基线因此是 `0/56` 可严格解析。统一模板后重新运行公平基线，仍然是 `0/56`，因为基座仍会输出中文键、Markdown 围栏或解释；但这次失败的原因是可解释的格式不合规，而不是没有把输入套成 Instruct 模板。LoRA 则从这次统一模板中受益，全部输出纯 JSON。

### 修正后的写法

基线和 LoRA 推理都采用下面的写法，其他生成参数保持一致：

```python
for i, sample in enumerate(samples):
    user_content = sample["messages"][0]["content"]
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
```

`score.py` 的严格 `json.loads` 与字段精确匹配逻辑没有修改，训练集和测试集也没有修改。

### 修复后的打分

| 模型 | JSON 解析成功 | dispute_type | amount | time_node | demand | 全字段正确 |
|---|---:|---:|---:|---:|---:|---:|
| 0-shot 基座（统一 ChatML） | 0/56 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 修复后 LoRA（统一 ChatML） | 56/56，100% | 94.6% | 100.0% | 32.1% | 41.1% | 16.1% |

---

## 错误 5：LoRA 挂载诊断误报

### 原本的错误写法

```python
for name, module in model.named_modules():
    if "lora" in name.lower() and ("lm_head" in name or "embed" in name):
        print(f"✓ LoRA applied to {name}")
```

### 问题说明

PEFT 的模块名会包含 `lora_embedding_A`、`lora_embedding_B`。本项目的目标模块都是 linear，这两个只是空的 embedding 容器；但它们的名字都包含子串 `embed`，所以这段代码会把每个目标层的 `lora_embedding_A/B` 都打印出来，制造“LoRA 应用到了 embedding 层”的假象。修好的 `eval_lora.py` 删除了这段检查，实际是否加载成功由 `PeftModel.from_pretrained` 加载结果和最终推理分数验证。

### 修正后的写法

删除该误导性循环，不再通过子串猜模块类型。需要检查适配器配置时直接读取最终的 `adapter_config.json`；本次最终配置为 r=64、alpha=128，目标模块是 `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`。

---

## 最终校验结果

- 优化器步数：96（3 epochs）。
- 训练时间：186.3 秒。
- 第 1 步 loss / grad_norm：3.2885 / 7.2932。
- 第 96 步 loss / grad_norm：0.5186 / 0.9304。
- 全部 96 步 loss、grad_norm 均为有限值。
- grad_norm 范围：0.3868–7.3156。
- 保存的 LoRA：392 个张量，161,480,704 个参数，NaN=0、Inf=0。
- 峰值已分配显存：17.844 GiB，未超过 4090 的 48GB，不属于 AutoDL 资源溢出。
- 最终测试：LoRA 严格全字段正确率 16.1%，高于统一模板的 0-shot 基线 0.0%。

错误运行已备份到远端的 `output/lora-legal-nan-original/` 和 `logs/*_nan_original.log`；原脚本保存在 `scripts/train_lora_nan_original.py`、`scripts/eval_lora_original.py`、`scripts/eval_baseline_original.py`。
