import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "/root/autodl-tmp/Qwen2.5-7B-Instruct"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb,
    device_map="auto",
    use_kernels=False,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
print(f"显存占用: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print("tokenizer ok:", tokenizer.decode(tokenizer.encode("测试")[:5]))
