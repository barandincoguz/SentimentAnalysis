# 🏋️ Training Plan & Experiment Design

## Project
**ReviewMind** – Aspect-Based Sentiment Analysis & Rating Prediction Platform

---

## 1. Purpose

This document defines the **end-to-end training procedure and experimental design** for the ReviewMind model. It ensures that fine-tuning is:
- Reproducible
- Measurable
- Interpretable
- Suitable for academic and GitHub presentation

---

## 2. Training Objectives

The training process aims to:
- Improve structured aspect extraction accuracy
- Improve aspect-level sentiment classification
- Reduce rating prediction error (RMSE)
- Maintain low inference latency

---

## 3. Baseline Definition

### 3.1 Baseline Model

- Base model: **Qwen2.5-3B-Instruct** (no fine-tuning)
- Prompt-only inference

### 3.2 Baseline Evaluation

The baseline is evaluated on the test set using:
- Aspect extraction F1
- Sentiment accuracy
- Rating RMSE

These results serve as a reference point.

---

## 4. Fine-Tuning Pipeline

### 4.1 Data Preparation

Steps:
1. Load annotated dataset (JSON)
2. Validate schema
3. Shuffle with fixed random seed
4. Split into train / validation / test

---

### 4.2 Prompt Construction

Each training sample is converted into:

```
### Instruction:
Analyze the following review. Extract aspects with sentiment and predict a rating.

### Input:
<review_text>

### Output:
<ground_truth_json>
```

---

### 4.3 Fine-Tuning Method

- Parameter-Efficient Fine-Tuning (LoRA / QLoRA)
- Frozen base model weights
- Trainable LoRA adapters only

---

## 5. Training Configuration

| Parameter | Value |
|----|----|
| Base model | Qwen2.5-3B-Instruct |
| Precision | bfloat16 |
| Quantization | 4-bit |
| Batch size | 1–2 |
| Gradient accumulation | Yes |
| Epochs | 3–5 |
| Learning rate | 2e-4 |
| Optimizer | AdamW |
| Scheduler | Cosine |
| Warmup steps | 5% |

---

## 6. Evaluation Strategy

### 6.1 Validation During Training

- Evaluation at the end of each epoch
- Early stopping if validation loss plateaus

---

### 6.2 Final Evaluation

| Task | Metric |
|----|----|
| Aspect Extraction | F1-score |
| Sentiment Classification | Accuracy |
| Rating Prediction | RMSE |

---

## 7. Experiment Design

### 7.1 Core Experiments

| Experiment ID | Description |
|----|----|
| E1 | Baseline (no fine-tuning) |
| E2 | LoRA fine-tuning (full dataset) |
| E3 | QLoRA fine-tuning |

---

### 7.2 Ablation Studies

| Ablation | Purpose |
|----|----|
| LoRA vs No-LoRA | Measure adaptation benefit |
| Dataset size (25/50/100%) | Data efficiency |
| Rank r = 8 vs 16 | Adapter capacity |

---

## 8. Logging & Tracking

- Training loss per step
- Validation metrics per epoch
- Hardware utilization (optional)

Experiments are logged with:
- Config files
- Random seeds
- Versioned datasets

---

## 9. Failure Modes & Mitigations

| Issue | Mitigation |
|----|----|
| Invalid JSON output | Schema-constrained decoding |
| Overfitting | Early stopping, smaller r |
| Hallucinated aspects | Closed aspect set enforcement |

---

## 10. Reproducibility

- Fixed random seeds
- Deterministic data splits
- Saved training configs

---

## 11. Deliverables

- Fine-tuned model weights
- Evaluation reports
- Training logs
- Comparison tables

---

## 12. Transition to Implementation

Once this plan is completed:
1. Implement data loader
2. Implement fine-tuning script
3. Run baseline and E2 experiment
4. Evaluate and iterate

---

**End of Training Plan & Experiment Design**

