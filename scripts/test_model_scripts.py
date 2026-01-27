from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_DIR = "../models/base/qwen2.5-7b"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    dtype=torch.float16,
    device_map="mps",
    trust_remote_code=True
)

print("✅ Model loaded successfully on MPS")
