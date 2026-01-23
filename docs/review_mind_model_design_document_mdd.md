# 🧠 Model Design Document (MDD)

## Project
**ReviewMind** – Aspect-Based Sentiment Analysis & Rating Prediction Platform

---

## 1. Purpose

This document defines the **modeling decisions, architecture, learning objectives, and fine-tuning strategy** for the ReviewMind system. It serves as the technical bridge between dataset design and implementation.

The goal is to design a model that is:
- Academically sound
- Computationally feasible on consumer hardware
- Product-ready for real-world inference

---

## 2. Problem Formulation

ReviewMind is formulated as a **multi-task learning** problem using a single instruction-tuned Large Language Model.

### 2.1 Tasks

| Task | Type | Output |
|----|----|----|
| Aspect Extraction | Structured prediction | Aspect list |
| Sentiment Classification | Multi-class classification | {positive, neutral, negative} |
| Rating Prediction | Regression | Continuous (1.0–5.0) |

All tasks are learned **jointly** from a single forward pass.

---

## 3. Base Model Selection

### 3.1 Primary Model

**Qwen2.5-3B-Instruct** (Hugging Face)

**Justification**
- Instruction-tuned, suitable for structured outputs
- Strong multilingual performance (English + Turkish)
- Efficient inference and fine-tuning on Apple Silicon
- Lower memory footprint compared to 7B models

### 3.2 Alternative Model

**Mistral-7B-Instruct**

Used for comparative experiments or future scaling.

---

## 4. Input–Output Design

### 4.1 Input Format

The model receives an instruction-based input:

```
Analyze the following review. Extract aspects with sentiment and predict a rating.

Review:
<review_text>
```

### 4.2 Output Schema

The model is constrained to generate valid JSON:

```json
{
  "aspects": [
    { "aspect": "delivery", "sentiment": "positive" },
    { "aspect": "quality", "sentiment": "negative" }
  ],
  "rating": 3.2
}
```

Strict schema validation is applied during inference.

---

## 5. Multi-Task Learning Strategy

### 5.1 Learning Objective

The model learns to:
1. Identify relevant aspects
2. Assign sentiment per aspect
3. Infer an overall numerical rating

These objectives are implicitly encoded through **instruction tuning**.

### 5.2 Loss Functions

Although the model is trained using language modeling loss, the outputs conceptually correspond to:

| Task | Conceptual Loss |
|----|----|
| Sentiment Classification | Cross-Entropy |
| Rating Prediction | Mean Squared Error (MSE) |

Task balancing is achieved via prompt structure and data distribution rather than explicit loss weighting.

---

## 6. Fine-Tuning Strategy

### 6.1 Parameter-Efficient Fine-Tuning

To reduce computational cost, **LoRA / QLoRA** is used.

**Configuration**
- Rank (r): 16
- Alpha: 32
- Target modules: `q_proj`, `v_proj`
- Dropout: 0.05

### 6.2 Quantization

- 4-bit quantization (QLoRA)
- bfloat16 computation where supported

This allows fine-tuning on a MacBook M4 Pro with 24GB RAM.

---

## 7. Training Configuration (Planned)

| Parameter | Value |
|----|----|
| Batch size | 1–2 |
| Gradient accumulation | Enabled |
| Epochs | 3–5 |
| Optimizer | AdamW |
| Learning rate | 2e-4 |
| Scheduler | Cosine |

---

## 8. Inference Design

### 8.1 Decoding Strategy

- Greedy or low-temperature decoding
- Max tokens limited to ensure latency

### 8.2 Post-Processing

- JSON parsing
- Aspect normalization
- Rating range enforcement

---

## 9. Evaluation Strategy

### 9.1 Automatic Metrics

| Task | Metric |
|----|----|
| Aspect Extraction | F1-score |
| Sentiment Classification | Accuracy |
| Rating Prediction | RMSE |

### 9.2 Human Evaluation

- Output correctness
- Aspect relevance
- Rating plausibility

---

## 10. Limitations

- Aspect set is closed
- Implicit loss coupling via language modeling
- Performance dependent on annotation quality

---

## 11. Future Improvements

- Explicit multi-head outputs
- Task-specific loss weighting
- Model distillation for faster inference

---

**End of Model Design Document (MDD)**

