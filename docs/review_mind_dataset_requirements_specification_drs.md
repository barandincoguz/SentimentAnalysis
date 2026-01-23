# 📊 Dataset Requirements Specification (DRS)

## Project
**ReviewMind** – Aspect-Based Sentiment Analysis & Rating Prediction Platform

---

## 1. Purpose

This document defines the **dataset design, annotation schema, formats, and constraints** for the ReviewMind project. The goal is to ensure that the dataset:
- Supports multi-task learning (aspect extraction + sentiment classification + rating regression)
- Is reproducible, versioned, and suitable for academic-quality experimentation
- Can be directly used for fine-tuning instruction-based LLMs

---

## 2. Dataset Overview

### 2.1 Task Alignment

The dataset must support the following tasks:

| Task | Type |
|----|----|
| Aspect Extraction | Sequence / Structured Prediction |
| Sentiment Classification | Multi-class Classification |
| Rating Prediction | Regression (1.0–5.0) |

All tasks are **jointly learned** by a single model.

---

## 3. Data Sources

### 3.1 Primary Sources

- Public review datasets (Amazon, Yelp)
- Turkish e-commerce reviews (e.g., Kaggle datasets)

### 3.2 Annotation Strategy

A **semi-automatic (weak supervision)** approach is used:
1. Base LLM generates pseudo-labels
2. Human validation on a subset
3. Iterative refinement

This approach is explicitly documented for academic transparency.

---

## 4. Aspect Schema

### 4.1 Aspect Taxonomy

The system uses a **closed aspect set** to ensure consistency.

| Aspect | Description |
|----|----|
| quality | Product or service quality |
| price | Cost, value for money |
| delivery | Shipping speed and reliability |
| packaging | Packaging condition |
| usability | Ease of use |
| support | Customer service |
| experience | Overall experience |

Additional aspects may be added in future versions.

---

## 5. Sentiment Labels

### 5.1 Label Space

| Label | Meaning |
|----|----|
| positive | Favorable opinion |
| neutral | Mixed or factual |
| negative | Unfavorable opinion |

### 5.2 Constraints
- Each aspect must have exactly one sentiment label
- Sentiment is aspect-specific, not global

---

## 6. Rating Specification

### 6.1 Rating Scale

- Continuous value between **1.0 and 5.0**
- One decimal precision

### 6.2 Normalization

- Ratings are kept in original scale
- No min-max normalization applied during training

---

## 7. Data Format

### 7.1 Raw Data Format

```json
{
  "review_text": "The delivery was fast but the quality was disappointing.",
  "rating": 3.0
}
```

### 7.2 Annotated Training Format (Instruction-Based)

```json
{
  "instruction": "Analyze the following review and extract aspects with sentiment and predict a rating.",
  "input": "The delivery was fast but the quality was disappointing.",
  "output": {
    "aspects": [
      { "aspect": "delivery", "sentiment": "positive" },
      { "aspect": "quality", "sentiment": "negative" }
    ],
    "rating": 3.0
  }
}
```

---

## 8. Dataset Splits

### 8.1 Split Strategy

| Split | Percentage |
|----|----|
| Train | 80% |
| Validation | 10% |
| Test | 10% |

### 8.2 Constraints
- Reviews from the same product must not span multiple splits
- Language distribution must be preserved

---

## 9. Dataset Size Targets

| Split | Minimum Samples |
|----|----|
| Train | 8,000 |
| Validation | 1,000 |
| Test | 1,000 |

Total target size: **~10,000 samples**

---

## 10. Quality Control

- JSON schema validation
- Aspect label consistency checks
- Rating range enforcement
- Manual inspection of validation set

---

## 11. Versioning & Reproducibility

- Dataset versions tracked via Git tags
- Changelog maintained for each release
- Annotation scripts versioned

---

## 12. Ethical & Bias Considerations

- Monitor sentiment skew
- Avoid sensitive personal data
- Document known dataset biases

---

## 13. Future Extensions

- Open aspect discovery
- Multilingual datasets
- Confidence scores per aspect

---

**End of Dataset Requirements Specification (DRS)**

