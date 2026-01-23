# 📘 Software Requirements Specification (SRS)

## Project Name
**ReviewMind** – Aspect-Based Sentiment Analysis & Rating Prediction Platform

---

## 1. Introduction

### 1.1 Purpose
This document specifies the functional and non-functional requirements of **ReviewMind**, an AI-powered system that analyzes user-generated text reviews to:
- Extract product/service aspects
- Determine sentiment per aspect
- Predict an overall numerical rating (1–5)

The SRS serves as a reference for development, evaluation, and future academic or industrial extensions.

### 1.2 Scope
ReviewMind is an end-to-end NLP system consisting of:
- A fine-tuned Large Language Model (LLM)
- A RESTful backend API
- A web-based frontend interface

The system targets e-commerce, SaaS, and customer feedback analytics use cases and is designed to be deployable and extensible.

### 1.3 Intended Audience
- AI / ML Engineers
- NLP Researchers
- Graduate-level AI committees
- Software Engineers
- Product Analysts

### 1.4 Definitions & Acronyms
| Term | Definition |
|----|----|
| ABSA | Aspect-Based Sentiment Analysis |
| LLM | Large Language Model |
| LoRA | Low-Rank Adaptation |
| PEFT | Parameter-Efficient Fine-Tuning |
| RMSE | Root Mean Square Error |

---

## 2. Overall Description

### 2.1 Product Perspective
ReviewMind is a standalone AI platform composed of three layers:
1. **Model Layer** – Fine-tuned transformer-based LLM
2. **Service Layer** – FastAPI-based inference service
3. **Presentation Layer** – Web UI for interaction and visualization

### 2.2 User Classes
| User | Description |
|----|----|
| Researcher | Trains and evaluates models |
| Developer | Integrates API into systems |
| Analyst | Uses UI to analyze reviews |
| Admin | Manages deployments and logs |

### 2.3 Operating Environment
- macOS (Apple Silicon – M4 Pro)
- Python 3.10+
- PyTorch
- Hugging Face Transformers
- FastAPI
- Node.js / Next.js

### 2.4 Design Constraints
- Must run inference on consumer-grade hardware
- Fine-tuning limited to LoRA / QLoRA
- JSON-structured outputs required

### 2.5 Assumptions
- Reviews are in English or Turkish
- Internet access is available for model download
- GPU acceleration via Apple Metal (MPS)

---

## 3. System Features & Requirements

### 3.1 Review Analysis

#### Description
The system shall analyze a textual review and output structured insights.

#### Input
Plain text review

#### Output
```json
{
  "aspects": [
    { "aspect": "delivery", "sentiment": "positive" },
    { "aspect": "quality", "sentiment": "negative" }
  ],
  "rating": 3.2
}
```

#### Functional Requirements
- FR-1: The system shall extract one or more aspects from the review
- FR-2: The system shall classify sentiment per aspect
- FR-3: The system shall predict a rating between 1.0 and 5.0

---

### 3.2 Model Training & Fine-Tuning

#### Description
The system shall support parameter-efficient fine-tuning of a pre-trained LLM.

#### Requirements
- FR-4: The system shall use a Hugging Face base model
- FR-5: Fine-tuning shall be performed using LoRA or QLoRA
- FR-6: Training shall support multi-task learning

---

### 3.3 Backend API

#### Description
A RESTful API shall expose inference functionality.

#### Endpoints
| Endpoint | Method | Description |
|----|----|----|
| /analyze | POST | Analyze single review |
| /batch-analyze | POST | Analyze multiple reviews |

#### Requirements
- FR-7: API shall respond in under 2 seconds (single review)
- FR-8: API shall validate input format

---

### 3.4 Frontend Application

#### Description
A web interface shall allow users to interact with the system.

#### Features
- Text input for reviews
- Visualization of aspects and sentiment
- Rating display

#### Requirements
- FR-9: UI shall be responsive
- FR-10: Results shall be visually distinguishable

---

## 4. Non-Functional Requirements

### 4.1 Performance
- NFR-1: Inference latency < 2s per request
- NFR-2: Batch processing up to 100 reviews

### 4.2 Scalability
- NFR-3: Support horizontal scaling via containerization

### 4.3 Usability
- NFR-4: No ML knowledge required to use UI

### 4.4 Maintainability
- NFR-5: Modular codebase
- NFR-6: Clear documentation

### 4.5 Security
- NFR-7: Input sanitization
- NFR-8: Rate limiting on API

---

## 5. Data Requirements

### 5.1 Dataset
- Text reviews
- Aspect labels
- Sentiment labels
- Numeric ratings

### 5.2 Data Sources
- Public review datasets
- Semi-automatically annotated data

---

## 6. Evaluation Metrics

| Task | Metric |
|----|----|
| Aspect Extraction | F1-score |
| Sentiment Classification | Accuracy |
| Rating Prediction | RMSE |

---

## 7. Future Enhancements
- Multilingual support
- Aspect confidence scores
- Time-series sentiment tracking
- Model distillation

---

## 8. Appendix

### 8.1 Ethical Considerations
- Bias monitoring
- Transparent model card

### 8.2 Reproducibility
- Fixed random seeds
- Versioned datasets

---

**End of SRS Document**

