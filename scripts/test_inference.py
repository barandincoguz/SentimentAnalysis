# scripts/test_inference.py

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import json

def extract_json(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in model output")
    return text[start:end + 1]

MODEL_ID = "qwen/Qwen2.5-7B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    trust_remote_code=True
).to("mps")

SYSTEM_PROMPT = """You are an AI system that analyzes customer reviews.
You must output ONLY valid JSON.
Do not include explanations or extra text.
"""

USER_PROMPT = """Analyze the following review.

Review:
"The delivery was fast but the product quality was disappointing."

You MUST respond with a single valid JSON object.
Do NOT omit any keys.
Do NOT return partial JSON.
Do NOT include explanations, comments, or markdown.

The JSON schema is STRICT and must be followed exactly:

{
  "aspects": [
    {
      "aspect": "string",
      "sentiment": "positive | neutral | negative"
    }
  ],
  "rating": number
}

Return ONLY the JSON object.
"""


messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": USER_PROMPT},
]

input_ids = tokenizer.apply_chat_template(
    messages,
    return_tensors="pt"
).to("mps")

with torch.no_grad():
    output_ids = model.generate(
        input_ids,
        max_new_tokens=256,
        temperature=0.2,
        do_sample=False
    )

output_text = tokenizer.decode(
    output_ids[0][input_ids.shape[-1]:],
    skip_special_tokens=True
)

print("Raw output:")
print(output_text)

clean_json = extract_json(output_text)
print("\nClean JSON:")
print(clean_json)
print("\nParsed JSON:")
print(json.loads(clean_json))