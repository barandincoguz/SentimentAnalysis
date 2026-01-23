# scripts/test_model_load.py

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

MODEL_ID = "qwen/Qwen2.5-7B-Instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    trust_remote_code=True
)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
).to("mps")

print("✅ Model loaded successfully on MPS")
