# 🧠 ReviewMind - Comprehensive Project Documentation for Gemini 3.0 Pro

**Document Version:** 1.0  
**Last Updated:** January 31, 2026  
**Author:** Ahmet Baran Dinçoguz  
**Project:** ReviewMind - Aspect-Based Sentiment Analysis & Rating Prediction Platform

---

## 📑 Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Project Architecture Overview](#2-project-architecture-overview)
3. [Technology Stack](#3-technology-stack)
4. [Complete File Structure](#4-complete-file-structure)
5. [Core Components Deep Dive](#5-core-components-deep-dive)
6. [Data Flow & Processing Pipeline](#6-data-flow--processing-pipeline)
7. [All Classes & Methods Reference](#7-all-classes--methods-reference)
8. [Configuration System](#8-configuration-system)
9. [API Endpoints Documentation](#9-api-endpoints-documentation)
10. [Model Architecture Details](#10-model-architecture-details)
11. [Feature Engineering System](#11-feature-engineering-system)
12. [Training Pipeline](#12-training-pipeline)
13. [Inference Pipeline](#13-inference-pipeline)
14. [Frontend Architecture](#14-frontend-architecture)
15. [Data Schema & Formats](#15-data-schema--formats)
16. [Interactions & Dependencies](#16-interactions--dependencies)
17. [Deployment & Production](#17-deployment--production)
18. [Performance Metrics](#18-performance-metrics)

---

## 1. Executive Summary

### 1.1 Project Purpose

ReviewMind is a **production-ready AI system** that performs:

- **Aspect-Based Sentiment Analysis (ABSA)**: Extracts product/service aspects from reviews and determines sentiment (positive/negative/neutral) for each
- **Rating Prediction**: Predicts numerical ratings (1.0-5.0) using ensemble machine learning
- **Real-time Analysis**: Provides < 2s latency for single review inference

### 1.2 Key Capabilities

```
INPUT: "The camera quality is amazing but battery drains too fast."

OUTPUT:
{
  "aspects": [
    {"aspect": "camera", "sentiment": "positive"},
    {"aspect": "battery", "sentiment": "negative"}
  ],
  "rating": 3.2,
  "latency_seconds": 1.23,
  "method": "Qwen-7B + Ensemble"
}
```

### 1.3 Primary Use Cases

1. **E-commerce Product Analysis**: Identify specific product strengths/weaknesses
2. **Customer Feedback Mining**: Extract actionable insights from reviews
3. **Quality Monitoring**: Track service quality across multiple dimensions
4. **Competitive Analysis**: Compare sentiment across products/services

---

## 2. Project Architecture Overview

### 2.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                   FRONTEND (Next.js + React)                     │
│                     Port 3000 (In Development)                   │
│   - Review Input Interface                                      │
│   - Results Visualization                                       │
│   - Historical Analytics Dashboard                              │
└────────────────────────┬────────────────────────────────────────┘
                         │ HTTP REST API
                         │ (JSON)
┌────────────────────────▼────────────────────────────────────────┐
│                   BACKEND API (FastAPI)                          │
│                        Port 8000                                 │
│   Endpoints:                                                     │
│   - POST /analyze        (Single Review)                        │
│   - POST /analyze/batch  (Multiple Reviews)                     │
│   - POST /feedback       (Model Improvement)                    │
│   - GET  /health         (Status Check)                         │
└────────────────────────┬────────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────────┐
│              REVIEWMIND PIPELINE (Core Engine)                   │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              STEP 1: LLM PROCESSING                      │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │   Qwen2.5-7B-Instruct (Fine-tuned with LoRA)     │   │  │
│  │  │   - Aspect Extraction                            │   │  │
│  │  │   - Sentiment Classification                     │   │  │
│  │  │   - JSON Output Generation                       │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  │                      ↓                                    │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │   Robust Parser (Fallback System)                │   │  │
│  │  │   - JSON Parser                                  │   │  │
│  │  │   - Regex Pattern Matching                       │   │  │
│  │  │   - Fault-Tolerant Extraction                    │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  └──────────────────────────────────────────────────────────┘  │
│                         ↓                                       │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              STEP 2: FEATURE ENGINEERING                 │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │   ProductionFeatureExtractor (43 Features)       │   │  │
│  │  │   - Aspect Features (8)                          │   │  │
│  │  │   - Text Features (25)                           │   │  │
│  │  │   - Quality Features (6)                         │   │  │
│  │  │   - Interaction Features (4)                     │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  └──────────────────────────────────────────────────────────┘  │
│                         ↓                                       │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │           STEP 3: ENSEMBLE RATING PREDICTION             │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │   Base Models (Parallel Prediction)              │   │  │
│  │  │   ┌─────────────────────────────────────┐        │   │  │
│  │  │   │  XGBoost (Weight: 0.33)             │        │   │  │
│  │  │   │  CatBoost (Weight: 0.35)            │        │   │  │
│  │  │   │  LightGBM (Weight: 0.32)            │        │   │  │
│  │  │   └─────────────────────────────────────┘        │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  │                      ↓                                    │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │   Hybrid Blending System                         │   │  │
│  │  │   - Model Ensemble (70%)                         │   │  │
│  │  │   - Theoretical Score (30%)                      │   │  │
│  │  │   - Critical Aspect Weighting                    │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────────┐
│                      OUTPUT GENERATION                           │
│   {                                                              │
│     "aspects": [...],                                            │
│     "rating": 4.2,                                               │
│     "latency_seconds": 1.45,                                     │
│     "method": "Qwen-7B + Ensemble"                               │
│   }                                                              │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Component Responsibilities

| Component           | Responsibility                                          | Location         |
| ------------------- | ------------------------------------------------------- | ---------------- |
| **API Layer**       | HTTP endpoints, request validation, response formatting | `api/`           |
| **Pipeline Layer**  | Orchestration, workflow management                      | `src/pipeline/`  |
| **Model Layer**     | Feature extraction, training, evaluation                | `src/model/`     |
| **Inference Layer** | Production prediction, model loading                    | `src/inference/` |
| **Data Layer**      | Data loading, preprocessing, validation                 | `src/data/`      |
| **Training Layer**  | Model fine-tuning, ensemble training                    | `src/training/`  |
| **Utilities**       | Helper functions, parsers, tools                        | `src/utils/`     |
| **Frontend**        | User interface, visualization                           | `frontend/`      |

---

## 3. Technology Stack

### 3.1 Core Technologies

| Category            | Technology                  | Version   | Purpose                               |
| ------------------- | --------------------------- | --------- | ------------------------------------- |
| **LLM Base**        | Qwen2.5-7B-Instruct         | Latest    | Aspect extraction, sentiment analysis |
| **Fine-tuning**     | LoRA/QLoRA                  | PEFT 0.6+ | Parameter-efficient training          |
| **Deep Learning**   | PyTorch                     | 2.0+      | Model training and inference          |
| **Transformers**    | Hugging Face Transformers   | 4.35+     | Model management                      |
| **ML Ensemble**     | XGBoost, CatBoost, LightGBM | Latest    | Rating prediction                     |
| **Backend**         | FastAPI                     | 0.100+    | REST API server                       |
| **Frontend**        | Next.js 16 + React 19       | Latest    | Web interface                         |
| **UI Components**   | Radix UI + Tailwind CSS     | Latest    | Design system                         |
| **Data Processing** | Pandas, NumPy               | Latest    | Data manipulation                     |
| **Validation**      | Pydantic                    | 2.0+      | Schema validation                     |

### 3.2 Hardware Requirements

**Minimum:**

- 16GB RAM
- Apple Silicon M1+ OR NVIDIA GPU with 8GB VRAM
- 50GB storage

**Recommended:**

- 32GB RAM
- Apple Silicon M3 Pro/Max OR NVIDIA GPU with 16GB VRAM
- 100GB SSD storage

### 3.3 Supported Platforms

- **macOS**: Native Apple Silicon support (MPS acceleration)
- **Linux**: CUDA support for NVIDIA GPUs
- **Windows**: WSL2 + CUDA support

---

## 4. Complete File Structure

```
ReviewMind/
├── 📄 README.md                              # Main documentation
├── 📄 pyproject.toml                         # Project metadata (empty)
├── 📄 requirements.txt                       # Python dependencies
│
├── 📁 api/                                   # FastAPI Backend
│   ├── __init__.py
│   ├── main.py                               # API endpoints and lifespan management
│   └── schemas.py                            # Pydantic request/response models
│
├── 📁 configs/                               # Configuration Files
│   ├── ensemble_config.yaml                  # Ensemble model configuration
│   └── model/
│       └── qwen2.5-7b-instruct.yaml         # LLM configuration
│
├── 📁 data/                                  # Datasets
│   ├── feedback_loop.csv                     # User feedback for retraining
│   ├── processed/
│   │   └── train_labeled.json               # Semi-supervised labeled data
│   ├── raw/
│   │   ├── Laptop_Train_v2.xml              # SemEval 2014 dataset
│   │   ├── Restaurants_Train_v2.xml         # SemEval 2014 dataset
│   │   └── train.csv                        # Custom training data
│   ├── ready/                               # Formatted for training
│   │   ├── test.jsonl
│   │   ├── train.jsonl
│   │   └── val.jsonl
│   ├── schema/
│   │   └── reviewmind_output.schema.json    # JSON schema for outputs
│   └── splits/                              # Train/val/test splits
│       ├── test.json
│       ├── train.json
│       └── val.json
│
├── 📁 docs/                                  # Documentation
│   ├── BEFORE_AFTER_COMPARISON.md            # Code refactoring comparison
│   ├── ensemble_model_README.md              # Ensemble model details
│   ├── REFACTORING_SUMMARY.md                # Architecture improvements
│   ├── review_mind_dataset_requirements_specification_drs.md
│   ├── review_mind_model_design_document_mdd.md
│   ├── review_mind_software_requirements_specification_srs.md
│   └── review_mind_training_plan_experiment_design.md
│
├── 📁 frontend/                              # Next.js Application
│   ├── components.json                       # shadcn/ui config
│   ├── eslint.config.mjs
│   ├── next-env.d.ts
│   ├── next.config.ts                        # Next.js configuration
│   ├── package.json                          # Node dependencies
│   ├── postcss.config.mjs
│   ├── README.md
│   ├── tsconfig.json                         # TypeScript config
│   ├── types.ts                              # TypeScript type definitions
│   ├── app/
│   │   ├── globals.css                       # Global styles
│   │   ├── layout.tsx                        # Root layout
│   │   └── page.tsx                          # Main page (review analyzer UI)
│   ├── components/
│   │   ├── StarRating.tsx                    # Rating display component
│   │   └── ui/                               # Radix UI components (button, badge, etc.)
│   ├── lib/
│   │   └── utils.ts                          # Utility functions
│   └── public/                               # Static assets
│
├── 📁 models/                                # Model Weights
│   ├── base/
│   │   └── qwen2.5-7b/                      # Base Qwen model
│   ├── final/
│   │   └── reviewmind-qwen-7b-merged/       # Merged LoRA adapters
│   ├── finetuned/
│   │   └── reviewmind-qwen-7b-v2/           # LoRA adapters
│   ├── rating/
│   │   ├── cat_ultimate.cbm                 # CatBoost model (dev)
│   │   └── xgb_ultimate.json                # XGBoost model (dev)
│   └── rating_production/                   # Production ensemble models
│       ├── cat_prod.cbm                     # CatBoost production
│       ├── lgb_prod.txt                     # LightGBM production
│       ├── xgb_prod.json                    # XGBoost production
│       ├── scaler_prod.pkl                  # Feature scaler
│       ├── training_metadata.pkl            # Training metadata
│       ├── batch_test_results.csv           # Batch evaluation
│       ├── final_test_results.csv           # Test set results
│       ├── predictions_test.csv             # Predictions with actual ratings
│       ├── feature_importance_xgboost.csv   # XGBoost feature importance
│       └── test_results_*.csv               # Sample evaluations
│
├── 📁 scripts/                               # Utility Scripts
│   ├── download_model.py                     # Download base Qwen model
│   ├── test_inference.py                     # Test LLM inference
│   ├── test_model_scripts.py                 # Model testing utilities
│   └── test_refactored_ensemble.py           # Ensemble model testing
│
└── 📁 src/                                   # Source Code
    ├── data/
    │   ├── ensemble_data_loader.py           # Data loading for ensemble
    │   ├── format_for_training.py            # Format data for LLM training
    │   ├── ingestion.py                      # Raw data ingestion
    │   ├── labeler.py                        # Semi-supervised labeling
    │   └── preprocess.py                     # Data preprocessing and splitting
    │
    ├── inference/
    │   └── ensemble_predictor.py             # Production rating prediction
    │
    ├── model/
    │   ├── __init__.py
    │   ├── config.py                         # Configuration dataclasses
    │   ├── ensemble_trainer.py               # Ensemble training logic
    │   ├── feature_extractors.py             # Feature engineering
    │   └── model_evaluator.py                # Model evaluation metrics
    │
    ├── pipeline/
    │   └── run_pipeline.py                   # Main ReviewMind pipeline
    │
    ├── tests/
    │   ├── debug_llm_parsing.py              # LLM output debugging
    │   ├── interactive_demo.py               # Interactive testing
    │   ├── interactive_pipeline_tester.py    # Pipeline testing
    │   ├── merged_model_inference_test.py    # Test merged model
    │   ├── test_model.py                     # Model unit tests
    │   ├── test_pipeline.py                  # Pipeline integration tests
    │   └── test_production_pipeline.py       # Production tests
    │
    ├── training/
    │   ├── train.py                          # LLM fine-tuning script
    │   └── train_ensemble_refactored.py      # Ensemble training script
    │
    └── utils/
        ├── llm_parser.py                     # Robust LLM output parser
        └── merge_models.py                   # Merge LoRA adapters with base
```

---

## 5. Core Components Deep Dive

### 5.1 ReviewMindPipeline Class

**Location:** `src/pipeline/run_pipeline.py`

**Purpose:** Main orchestrator that combines LLM and ensemble models

**Class Definition:**

```python
class ReviewMindPipeline:
    def __init__(self)
    def analyze(self, text: str) -> dict
```

**Attributes:**

```python
self.tokenizer: AutoTokenizer          # Qwen tokenizer
self.llm: AutoModelForCausalLM        # Qwen model
self.device: str                       # "mps", "cuda", or "cpu"
self.rating_predictor: EnsembleRatingPredictor
```

**Methods:**

#### `__init__(self)`

**Responsibility:** Initialize all models and components

**Process:**

1. Memory cleanup (CUDA/MPS cache clear)
2. Load Qwen tokenizer with padding configuration
3. Detect device (MPS → CUDA → CPU fallback)
4. Load LLM with appropriate precision:
   - **MPS**: float16
   - **CUDA**: 4-bit quantization (QLoRA)
   - **CPU**: float32
5. Initialize `EnsembleRatingPredictor`
6. Log initialization status

**Device Selection Logic:**

```python
if torch.backends.mps.is_available():
    device = "mps"  # Apple Silicon
    dtype = torch.float16
elif torch.cuda.is_available():
    device = "cuda"  # NVIDIA GPU
    quantization = 4-bit
else:
    device = "cpu"  # CPU fallback
```

#### `analyze(self, text: str) -> dict`

**Responsibility:** Perform end-to-end review analysis

**Input:**

- `text`: Review text (max 2000 chars, auto-truncated)

**Output:**

```python
{
  "aspects": [
    {"aspect": "battery", "sentiment": "negative"},
    ...
  ],
  "rating": 3.2,
  "parsing_method": "json" | "regex" | "failed",
  "latency_seconds": 1.23,
  "method": "Qwen-7B + Ensemble"
}
```

**Process Flow:**

1. **Input Validation**: Truncate text if > 2000 chars
2. **Prompt Construction**: Format instruction + review text
3. **LLM Inference**: Generate aspect-sentiment pairs
4. **Output Parsing**:
   - Try JSON parsing
   - Fallback to regex parsing
   - Return empty list if both fail
5. **Aspect Validation**: Normalize sentiment labels
6. **Feature Extraction**: Extract 43 features from aspects + text
7. **Rating Prediction**: Ensemble model inference
8. **Hybrid Blending**: Combine model prediction with theoretical score
9. **Memory Cleanup**: Clear GPU/MPS cache
10. **Return Results**: Package and return analysis

**Prompt Template:**

```
<|im_start|>system
You are ReviewMind. Extract aspect-sentiment pairs (positive/neutral/negative).
Return JSON array.
Input: "Screen is great but battery terrible."
Output: [{"aspect": "screen", "sentiment": "positive"}, {"aspect": "battery", "sentiment": "negative"}]
<|im_end|>
<|im_start|>user
{text}<|im_end|>
<|im_start|>assistant
[
```

**Error Handling:**

- Truncates long inputs
- Handles JSON parsing failures
- Provides fallback predictions (rating=3.0)
- Logs errors without crashing

---

### 5.2 EnsembleRatingPredictor Class

**Location:** `src/inference/ensemble_predictor.py`

**Purpose:** Production inference for rating prediction using ensemble ML models

**Class Definition:**

```python
class EnsembleRatingPredictor:
    def __init__(self, model_dir: str, config_path: str)
    def predict_single(self, item: dict) -> float
    def predict_batch(self, items: list) -> np.ndarray
```

**Attributes:**

```python
self.config: EnsembleModelConfig       # Configuration
self.model_dir: Path                   # Model directory
self.scaler: StandardScaler            # Feature scaler
self.metadata: dict                    # Training metadata
self.weights: dict                     # Ensemble weights
self.xgb_model: XGBRegressor          # XGBoost model
self.cat_model: CatBoostRegressor     # CatBoost model
self.lgb_model: Booster               # LightGBM model
self.feature_extractor: ProductionFeatureExtractor
self.critical_keywords: set           # Critical aspect keywords
```

**Methods:**

#### `__init__(self, model_dir, config_path)`

**Process:**

1. Load configuration from YAML
2. Load trained models (XGB, Cat, LGB)
3. Load feature scaler
4. Load training metadata (ensemble weights)
5. Initialize feature extractor
6. Load critical keywords from config

**Loaded Artifacts:**

- `scaler_prod.pkl`: StandardScaler for feature normalization
- `xgb_prod.json`: XGBoost model
- `cat_prod.cbm`: CatBoost model
- `lgb_prod.txt`: LightGBM model
- `training_metadata.pkl`: Ensemble weights and metrics

#### `predict_single(self, item: dict) -> float`

**Input:**

```python
{
  "text": "Review text...",
  "aspects": [
    {"aspect": "battery", "sentiment": "negative"},
    ...
  ]
}
```

**Process:**

1. **Feature Extraction**: Extract 43 features
2. **Feature Alignment**: Ensure features match scaler's expected columns
3. **Scaling**: Normalize features using StandardScaler
4. **Base Predictions**:
   - XGBoost: `p_xgb`
   - CatBoost: `p_cat`
   - LightGBM: `p_lgb`
5. **Ensemble**: Weighted average
   ```python
   model_rating = (p_xgb * w_xgb) + (p_cat * w_cat) + (p_lgb * w_lgb)
   ```
6. **Hybrid Blending**: Combine with theoretical score
7. **Clipping**: Ensure rating ∈ [1.0, 5.0]
8. **Return**: Round to 2 decimals

**Ensemble Weights (Default):**

```python
{
  'xgb': 0.33,
  'cat': 0.35,
  'lgb': 0.32
}
```

#### `predict_batch(self, items: list) -> np.ndarray`

**Process:** Vectorized version of `predict_single` for multiple reviews

#### `_calculate_theoretical_score(self, aspects: list) -> float`

**Purpose:** Calculate mathematical score based on aspect sentiments

**Logic:**

1. Assign base scores:
   - Positive: 5.0
   - Negative: 1.0
   - Neutral: 3.0
2. Weight critical aspects 2x (battery, screen, price, etc.)
3. Compute weighted average
4. Return score ∈ [1.0, 5.0]

**Critical Aspects:** Loaded from `business_rules.critical_concepts` in config

#### `_blend_predictions(self, model_rating: float, aspects: list) -> float`

**Purpose:** Hybrid blending of model prediction and theoretical score

**Formula:**

```python
alpha = 0.70  # Model trust weight
final_rating = (alpha * model_rating) + ((1 - alpha) * theoretical_score)
```

**Rationale:**

- **70% Model**: Learns from data, captures nuances
- **30% Theory**: Mathematical grounding, prevents nonsensical predictions

---

### 5.3 ProductionFeatureExtractor Class

**Location:** `src/model/feature_extractors.py`

**Purpose:** Extract 43 engineered features from review text and aspects

**Class Definition:**

```python
class ProductionFeatureExtractor:
    def __init__(self, config: EnsembleModelConfig)
    def extract_features(self, item: dict) -> dict
```

**Feature Categories:**

#### **1. Aspect Features (8 features)**

- `aspect_pos_count`: Number of positive aspects
- `aspect_neg_count`: Number of negative aspects
- `aspect_neu_count`: Number of neutral aspects
- `aspect_total_aspects`: Total aspect count
- `aspect_pos_ratio`: Positive ratio
- `aspect_neg_ratio`: Negative ratio
- `aspect_net_score`: (pos - neg) / total
- `aspect_sentiment_entropy`: Shannon entropy of sentiment distribution

#### **2. Text Features (25 features)**

- **Basic Stats**: word_count, char_count, avg_word_len, unique_word_ratio
- **Punctuation**: exclamation_count, question_count, multi_exclamation, multi_question
- **Capitalization**: caps_ratio, all_caps_words
- **Sentiment Keywords**: strong_pos_count, strong_neg_count, strong_sentiment_net
- **Linguistic Markers**: negation_count, contrast_count, intensifier_count, diminisher_count
- **Uncertainty**: uncertainty_count
- **Readability**: sentence_count, avg_sentence_len
- **Subjectivity**: subjectivity_markers, first_person_count, extreme_language

#### **3. Quality Features (6 features)**

- `quality_aspect_count`: Number of aspects extracted
- `quality_generic_ratio`: Ratio of generic aspects (e.g., "product", "item")
- `quality_verb_ratio`: Ratio of verb-based aspects (low quality)
- `quality_avg_aspect_len`: Average aspect name length
- `quality_aspect_diversity`: Unique aspects / total aspects
- `quality_score`: Overall quality score (0-1)

#### **4. Interaction Features (4 features)**

- Calculated from combinations of above features

**Sentiment Lexicons:**
Loaded from `configs/ensemble_config.yaml`:

- **Strong Positive**: amazing, excellent, perfect, love, best, ...
- **Strong Negative**: terrible, awful, worst, horrible, useless, ...
- **Negation Words**: not, no, n't, never, ...
- **Contrast Words**: but, however, although, ...
- **Intensifiers**: very, really, extremely, absolutely, ...
- **Diminishers**: somewhat, slightly, barely, ...

---

### 5.4 EnsembleTrainer Class

**Location:** `src/model/ensemble_trainer.py`

**Purpose:** Train ensemble of gradient boosting models with hyperparameter optimization

**Class Definition:**

```python
class EnsembleTrainer:
    def __init__(self, config: EnsembleModelConfig)
    def train_all(self, X_train, y_train, X_val, y_val, sample_weights=None)
```

**Training Process:**

#### **1. XGBoost Training**

- **Method**: RandomizedSearchCV
- **Objective**: reg:squarederror
- **Hyperparameter Grid**:
  ```yaml
  max_depth: [3, 4, 5, 6, 7]
  learning_rate: [0.01, 0.05, 0.1]
  n_estimators: [100, 200, 500]
  subsample: [0.6, 0.8, 1.0]
  colsample_bytree: [0.6, 0.8, 1.0]
  ```
- **Cross-Validation**: 5-fold
- **Iterations**: 20 random combinations

#### **2. CatBoost Training**

- **Loss Function**: MAE
- **Early Stopping**: 50 rounds
- **Hyperparameter Grid**:
  ```yaml
  depth: [4, 6, 8]
  learning_rate: [0.01, 0.05, 0.1]
  iterations: [500, 1000]
  ```

#### **3. LightGBM Training**

- **Growth Strategy**: Leaf-wise
- **Early Stopping**: 50 rounds
- **Hyperparameter Grid**:
  ```yaml
  num_leaves: [31, 50, 100]
  learning_rate: [0.01, 0.05, 0.1]
  n_estimators: [500, 1000]
  ```

#### **4. Meta-Learner (Ridge Regression)**

- **Purpose**: Combine base model predictions
- **Method**: Train on out-of-fold predictions
- **Alpha**: 0.5 (regularization strength)

**Sample Weighting:**

- Strategy: balanced
- Bins ratings into integer classes (1, 2, 3, 4, 5)
- Assigns higher weights to underrepresented classes

---

### 5.5 FastAPI Application

**Location:** `api/main.py`

**Purpose:** REST API server for review analysis

**Endpoints:**

#### `GET /health`

**Response:**

```json
{
  "status": "ready" | "loading_or_failed",
  "version": "7.3"
}
```

#### `POST /analyze`

**Request:**

```json
{
  "text": "Review text here..."
}
```

**Response:**

```json
{
  "rating": 4.2,
  "aspects": [{ "aspect": "camera", "sentiment": "positive" }],
  "latency_seconds": 1.23,
  "method": "Qwen-7B + Ensemble"
}
```

#### `POST /analyze/batch`

**Request:**

```json
{
  "reviews": ["Review 1", "Review 2", ...]
}
```

**Response:**

```json
{
  "results": [
    {
      "rating": 4.2,
      "aspects": [...],
      "latency_seconds": 1.1,
      "method": "Ensemble"
    },
    ...
  ],
  "total_latency": 5.67
}
```

#### `POST /feedback`

**Purpose:** Submit user feedback for model improvement

**Request:**

```json
{
  "text": "Review text",
  "predicted_rating": 4.2,
  "actual_rating": 4.0,
  "corrected_aspects": [...]
}
```

**Storage:** Appends to `data/feedback_loop.csv`

**Lifespan Management:**

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load models into memory
    pipeline_instance["model"] = ReviewMindPipeline()
    yield
    # Shutdown: Cleanup
    pipeline_instance.clear()
```

**CORS Configuration:**

```python
allow_origins=["*"]
allow_methods=["*"]
allow_headers=["*"]
```

---

## 6. Data Flow & Processing Pipeline

### 6.1 End-to-End Data Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                    1. RAW DATA SOURCES                           │
├─────────────────────────────────────────────────────────────────┤
│  • SemEval-2014 (XML): Laptop & Restaurant reviews              │
│  • Amazon Product Reviews (CSV): Multi-domain reviews           │
│  • Custom Annotated Data: Semi-supervised labels                │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│                  2. DATA INGESTION & CLEANING                    │
│                 (src/data/ingestion.py)                          │
├─────────────────────────────────────────────────────────────────┤
│  • Parse XML/CSV formats                                         │
│  • Extract: text, aspects, sentiments, ratings                  │
│  • Remove duplicates                                             │
│  • Text normalization                                            │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│                  3. SEMI-SUPERVISED LABELING                     │
│                   (src/data/labeler.py)                          │
├─────────────────────────────────────────────────────────────────┤
│  • Base LLM generates pseudo-labels                              │
│  • Human validation on stratified sample (20%)                   │
│  • Iterative refinement                                          │
│  • Output: train_labeled.json (~10,000 reviews)                 │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│                    4. DATA SPLITTING                             │
│                 (src/data/preprocess.py)                         │
├─────────────────────────────────────────────────────────────────┤
│  • Stratified split by source (Amazon/SemEval)                   │
│  • Train: 80% (~8,000 reviews)                                   │
│  • Validation: 10% (~1,000 reviews)                              │
│  • Test: 10% (~1,000 reviews)                                    │
│  • Output: data/splits/{train,val,test}.json                     │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│                  5. FORMAT FOR LLM TRAINING                      │
│              (src/data/format_for_training.py)                   │
├─────────────────────────────────────────────────────────────────┤
│  • Convert to instruction-tuning format:                         │
│    {                                                             │
│      "instruction": "Analyze the following review...",           │
│      "input": "Review text",                                     │
│      "output": {"aspects": [...], "rating": 4.5}                 │
│    }                                                             │
│  • Output: data/ready/{train,val,test}.jsonl                     │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│                    6. LLM FINE-TUNING                            │
│                  (src/training/train.py)                         │
├─────────────────────────────────────────────────────────────────┤
│  • Load Qwen2.5-7B base model                                    │
│  • Apply LoRA adapters (r=16, alpha=32)                          │
│  • 4-bit quantization (QLoRA) for efficiency                     │
│  • Training: 3-5 epochs, AdamW, LR=2e-4                          │
│  • Output: models/finetuned/reviewmind-qwen-7b-v2/               │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│                  7. MERGE LORA ADAPTERS                          │
│                 (src/utils/merge_models.py)                      │
├─────────────────────────────────────────────────────────────────┤
│  • Merge LoRA weights with base model                            │
│  • Output: models/final/reviewmind-qwen-7b-merged/               │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│              8. ENSEMBLE DATA PREPARATION                        │
│            (src/data/ensemble_data_loader.py)                    │
├─────────────────────────────────────────────────────────────────┤
│  • Generate embeddings (all-MiniLM-L6-v2) if missing             │
│  • Extract 43 production features                                │
│  • Combine: [embeddings + features]                              │
│  • Output: Feature matrix X, target y                            │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│                  9. ENSEMBLE TRAINING                            │
│         (src/training/train_ensemble_refactored.py)              │
├─────────────────────────────────────────────────────────────────┤
│  • Train XGBoost (RandomizedSearchCV, 20 iter, 5-fold CV)        │
│  • Train CatBoost (RandomizedSearchCV, 20 iter, 5-fold CV)       │
│  • Train LightGBM (RandomizedSearchCV, 20 iter, 5-fold CV)       │
│  • Train Ridge meta-learner on OOF predictions                   │
│  • Compute ensemble weights based on CV MAE                      │
│  • Save models: models/rating_production/                        │
└──────────────────────────┬──────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────┐
│                   10. PRODUCTION INFERENCE                       │
│                (src/pipeline/run_pipeline.py)                    │
├─────────────────────────────────────────────────────────────────┤
│  INPUT: User review text                                         │
│    ↓                                                             │
│  LLM (Qwen): Extract aspects + sentiments                        │
│    ↓                                                             │
│  Feature Extractor: Generate 43 features                         │
│    ↓                                                             │
│  Ensemble Predictor: XGB + Cat + LGB → weighted avg             │
│    ↓                                                             │
│  Hybrid Blending: Model (70%) + Theory (30%)                     │
│    ↓                                                             │
│  OUTPUT: {aspects, rating, latency, method}                      │
└─────────────────────────────────────────────────────────────────┘
```

### 6.2 Data Schema

#### Training Data Format (splits/\*.json)

```json
[
  {
    "text": "The camera quality is amazing but battery life is poor.",
    "aspects": [
      {"aspect": "camera", "sentiment": "positive"},
      {"aspect": "battery", "sentiment": "negative"}
    ],
    "rating": 3.5,
    "source": "amazon"
  },
  ...
]
```

#### LLM Training Format (ready/\*.jsonl)

```json
{
  "instruction": "Analyze the following review and extract aspect-sentiment pairs...",
  "input": "The camera quality is amazing but battery life is poor.",
  "output": {
    "aspects": [
      { "aspect": "camera", "sentiment": "positive" },
      { "aspect": "battery", "sentiment": "negative" }
    ],
    "rating": 3.5
  }
}
```

---

## 7. All Classes & Methods Reference

### 7.1 Pipeline Classes

#### **ReviewMindPipeline** (`src/pipeline/run_pipeline.py`)

```python
class ReviewMindPipeline:
    # Attributes
    tokenizer: AutoTokenizer
    llm: AutoModelForCausalLM
    device: str
    rating_predictor: EnsembleRatingPredictor

    # Methods
    __init__(self) -> None
    analyze(self, text: str) -> dict
```

### 7.2 Inference Classes

#### **EnsembleRatingPredictor** (`src/inference/ensemble_predictor.py`)

```python
class EnsembleRatingPredictor:
    # Attributes
    config: EnsembleModelConfig
    model_dir: Path
    scaler: StandardScaler
    metadata: dict
    weights: dict
    xgb_model: XGBRegressor
    cat_model: CatBoostRegressor
    lgb_model: Booster
    feature_extractor: ProductionFeatureExtractor
    critical_keywords: set

    # Methods
    __init__(self, model_dir: str, config_path: str) -> None
    _load_artifacts(self) -> None
    _calculate_theoretical_score(self, aspects: list) -> float
    _blend_predictions(self, model_rating: float, aspects: list) -> float
    predict_single(self, item: dict) -> float
    predict_batch(self, items: list) -> np.ndarray
```

### 7.3 Feature Engineering Classes

#### **AspectParser** (`src/model/feature_extractors.py`)

```python
class AspectParser:
    @staticmethod
    parse(aspects: Any) -> List[Dict[str, str]]
```

#### **TextFeatureExtractor** (`src/model/feature_extractors.py`)

```python
class TextFeatureExtractor:
    # Attributes
    config: EnsembleModelConfig
    lexicon: SentimentLexicon
    strong_positive: set
    strong_negative: set
    uncertainty_markers: set
    # ... (9 lexicon sets total)

    # Methods
    __init__(self, config: EnsembleModelConfig) -> None
    extract(self, text: str) -> Dict[str, float]
    _empty_features(self) -> Dict[str, float]
```

#### **AspectQualityAnalyzer** (`src/model/feature_extractors.py`)

```python
class AspectQualityAnalyzer:
    # Attributes
    config: EnsembleModelConfig
    aspect_config: AspectQualityConfig
    generic_aspects: set
    verb_aspects: set
    generic_penalty: float
    verb_penalty: float

    # Methods
    __init__(self, config: EnsembleModelConfig) -> None
    analyze(self, aspects: List[Dict]) -> Dict[str, float]
```

#### **ProductionFeatureExtractor** (`src/model/feature_extractors.py`)

```python
class ProductionFeatureExtractor:
    # Attributes
    config: EnsembleModelConfig
    parser: AspectParser
    text_extractor: TextFeatureExtractor
    aspect_analyzer: AspectQualityAnalyzer

    # Methods
    __init__(self, config: EnsembleModelConfig) -> None
    extract_features(self, item: dict) -> Dict[str, float]
```

### 7.4 Training Classes

#### **EnsembleTrainer** (`src/model/ensemble_trainer.py`)

```python
class EnsembleTrainer:
    # Attributes
    config: EnsembleModelConfig
    xgb_model: XGBRegressor
    cat_model: CatBoostRegressor
    lgb_model: LGBMRegressor
    meta_model: Ridge
    ensemble_method: str
    blend_weights: dict
    cv_mae_scores: dict

    # Methods
    __init__(self, config: EnsembleModelConfig) -> None
    train_all(self, X_train, y_train, X_val, y_val, sample_weights) -> dict
    _compute_sample_weights(self, y_train) -> np.ndarray
    _train_xgboost(self, X_train, y_train, X_val, y_val, weights) -> Tuple
    _train_catboost(self, X_train, y_train, X_val, y_val, weights) -> Tuple
    _train_lightgbm(self, X_train, y_train, X_val, y_val, weights) -> Tuple
    _train_meta_model(self, X_train, y_train, xgb, cat, lgb, enable_meta) -> Tuple
    _init_blend_weights(self, oof_preds, y_train) -> Tuple[dict, dict]
    _calculate_cv_mae(self, oof_preds, y_train) -> dict
```

#### **ModelEvaluator** (`src/model/model_evaluator.py`)

```python
class ModelEvaluator:
    # Attributes
    config: EnsembleModelConfig

    # Methods
    __init__(self, config: EnsembleModelConfig) -> None
    evaluate(self, y_true, y_pred) -> Dict[str, float]
    print_metrics(self, metrics: dict, split_name: str) -> None
    analyze_errors(self, y_true, y_pred, X, feature_names) -> dict
    print_error_analysis(self, analysis: dict) -> None
    save_predictions(self, y_true, y_pred, output_path, X) -> None
    plot_predictions(self, y_true, y_pred, output_path) -> None
```

### 7.5 Data Classes

#### **EnsembleDataLoader** (`src/data/ensemble_data_loader.py`)

```python
class EnsembleDataLoader:
    # Attributes
    config: EnsembleModelConfig
    extractor: ProductionFeatureExtractor
    embedding_model: SentenceTransformer | None

    # Methods
    __init__(self, config) -> None
    _generate_embeddings(self, texts: list) -> np.ndarray
    load_train_data(self, verbose: bool) -> Tuple[pd.DataFrame, np.ndarray, None]
    load_val_data(self, verbose: bool) -> Tuple[pd.DataFrame, np.ndarray, None]
    load_test_data(self, verbose: bool) -> Tuple[pd.DataFrame, np.ndarray, None]
```

### 7.6 Configuration Classes

All dataclasses in `src/model/config.py`:

```python
@dataclass
class DataConfig
@dataclass
class ModelConfig
@dataclass
class TrainingConfig
@dataclass
class SampleWeightsConfig
@dataclass
class ConfidenceWeights
@dataclass
class TextConfig
@dataclass
class SentimentLexicon
@dataclass
class QualityPenalties
@dataclass
class AspectQualityConfig
@dataclass
class FeaturesConfig
@dataclass
class XGBoostConfig
@dataclass
class CatBoostConfig
@dataclass
class LightGBMConfig
@dataclass
class MetaModelConfig
@dataclass
class ModelsConfig
@dataclass
class ClipPredictions
@dataclass
class EnsembleConfig
@dataclass
class EvaluationConfig
@dataclass
class LoggingConfig
@dataclass
class ExperimentTrackingConfig
@dataclass
class BusinessRulesConfig
@dataclass
class EnsembleModelConfig
```

**Configuration Loader:**

```python
def load_config(config_path: Optional[str] = None) -> EnsembleModelConfig
```

### 7.7 API Schemas (Pydantic)

**Location:** `api/schemas.py`

```python
class AspectResult(BaseModel):
    aspect: str
    sentiment: str

class ReviewRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)

class ReviewResponse(BaseModel):
    rating: float
    aspects: List[AspectResult]
    latency_seconds: float
    method: str

class BatchReviewRequest(BaseModel):
    reviews: List[str]

class BatchReviewResponse(BaseModel):
    results: List[ReviewResponse]
    total_latency: float

class FeedbackRequest(BaseModel):
    text: str
    predicted_rating: float
    actual_rating: float
    corrected_aspects: Optional[List[AspectResult]] = None
```

### 7.8 Utility Functions

#### **LLM Parser** (`src/utils/llm_parser.py`)

```python
def robust_parse_llm_output(raw_output: str) -> List[dict]
def _validate_and_normalize(data: Any) -> List[dict]
def _normalize_single_dict(d: dict) -> dict | None
```

**Parsing Stages:**

1. JSON block extraction and parsing
2. Broken JSON repair (ast.literal_eval)
3. Pattern scavenging (regex extraction)
4. Enhanced fallback patterns (natural language parsing)

#### **Model Merger** (`src/utils/merge_models.py`)

```python
def merge_models_safe() -> None
```

---

## 8. Configuration System

### 8.1 Ensemble Configuration (`configs/ensemble_config.yaml`)

**Structure:**

```yaml
data:
  train_json_path: "data/splits/train.json"
  val_json_path: "data/splits/val.json"
  test_json_path: "data/splits/test.json"

model:
  output_dir: "models/rating_production"
  experiment_dir: "experiments/ensemble"

training:
  test_size: 0.15
  random_state: 42
  cv_folds: 5
  n_jobs: -1

sample_weights:
  enabled: true
  strategy: "balanced"

features:
  quality_threshold: 0.3
  confidence_weights:
    quality_score: 0.4
    text_word_count: 0.3
    aspect_total: 0.3

  text:
    word_count_normalize: 50

  sentiment_lexicon:
    strong_positive: [amazing, excellent, perfect, ...]
    strong_negative: [terrible, awful, worst, ...]
    uncertainty_markers: [maybe, perhaps, ...]
    negation_words: [not, no, never, ...]
    contrast_words: [but, however, ...]
    intensifiers: [very, really, extremely, ...]
    diminishers: [somewhat, slightly, ...]
    subjective_markers: [I think, I feel, ...]
    extreme_words: [always, never, absolutely, ...]

  aspect_quality:
    generic_aspects: [product, item, thing, ...]
    verb_aspects: [using, buying, getting, ...]
    quality_penalties:
      generic: 0.3
      verb: 0.2

models:
  xgboost:
    objective: "reg:squarederror"
    n_iter: 20
    param_grid:
      max_depth: [3, 4, 5, 6, 7]
      learning_rate: [0.01, 0.05, 0.1]
      n_estimators: [100, 200, 500]
      subsample: [0.6, 0.8, 1.0]
      colsample_bytree: [0.6, 0.8, 1.0]

  catboost:
    loss_function: "MAE"
    iterations: 1000
    early_stopping_rounds: 50
    n_iter: 20
    param_grid:
      depth: [4, 6, 8]
      learning_rate: [0.01, 0.05, 0.1]

  lightgbm:
    n_estimators: 1000
    early_stopping_rounds: 50
    n_iter: 20
    param_grid:
      num_leaves: [31, 50, 100]
      learning_rate: [0.01, 0.05, 0.1]
      max_depth: [-1, 10, 20]

  meta_model:
    type: "ridge"
    alpha: 0.5

ensemble:
  method: "blending"
  clip_predictions:
    min: 1.0
    max: 5.0

evaluation:
  primary_metric: "mae"
  additional_metrics: ["rmse", "r2", "accuracy_0.5", "accuracy_1.0"]

logging:
  level: "INFO"
  save_predictions: true
  save_feature_importance: true
  top_features_count: 20

experiment_tracking:
  enabled: false
  backend: "mlflow"
  experiment_name: "ReviewMind_Ensemble"
  run_name_prefix: "run"

business_rules:
  enabled: true
  critical_concepts:
    performance: [battery, speed, performance, lag]
    display: [screen, display, resolution]
    quality: [quality, build, durability]
    price: [price, value, cost, expensive]

  penalties:
    generic_aspect: 0.5
    single_aspect_only: 0.3

  aspect_weights:
    battery: 2.0
    screen: 2.0
    price: 1.5
    quality: 1.8

  single_aspect_correction:
    enabled: true
    target_aspect: "overall"
    min_positive_score: 4.2
    max_negative_score: 2.8
```

### 8.2 Configuration Loading

**Process:**

1. Load YAML file
2. Parse into nested dictionaries
3. Convert to type-safe dataclasses
4. Validate required fields
5. Set defaults for optional fields

**Usage:**

```python
from src.model.config import load_config

config = load_config("configs/ensemble_config.yaml")
print(config.models.xgboost.param_grid)
```

---

## 9. API Endpoints Documentation

### 9.1 Server Configuration

**Framework:** FastAPI 0.100+  
**Host:** 0.0.0.0  
**Port:** 8000  
**Reload:** True (development)  
**CORS:** Enabled for all origins

**Startup Command:**

```bash
cd api
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**Interactive Docs:**

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### 9.2 Endpoint Specifications

#### **GET /health**

**Purpose:** Health check for monitoring

**Request:** None

**Response:**

```json
{
  "status": "ready",
  "version": "7.3"
}
```

**Status Codes:**

- 200 OK: Models loaded successfully
- 503 Service Unavailable: Models still loading

---

#### **POST /analyze**

**Purpose:** Analyze single review

**Request Body:**

```json
{
  "text": "The screen is amazing but battery drains fast."
}
```

**Request Schema:**

```python
class ReviewRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
```

**Response:**

```json
{
  "rating": 3.2,
  "aspects": [
    {
      "aspect": "screen",
      "sentiment": "positive"
    },
    {
      "aspect": "battery",
      "sentiment": "negative"
    }
  ],
  "latency_seconds": 1.234,
  "method": "Qwen-7B + Ensemble"
}
```

**Status Codes:**

- 200 OK: Analysis successful
- 422 Unprocessable Entity: Invalid request (text too long, empty, etc.)
- 500 Internal Server Error: Prediction error
- 503 Service Unavailable: Models not loaded

**Example (curl):**

```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{"text": "Great product but expensive"}'
```

**Example (Python):**

```python
import requests

response = requests.post(
    "http://localhost:8000/analyze",
    json={"text": "Great product but expensive"}
)
result = response.json()
print(f"Rating: {result['rating']}")
```

---

#### **POST /analyze/batch**

**Purpose:** Analyze multiple reviews in one request

**Request Body:**

```json
{
  "reviews": ["Amazing quality!", "Terrible service.", "Good value for money."]
}
```

**Response:**

```json
{
  "results": [
    {
      "rating": 4.8,
      "aspects": [{ "aspect": "quality", "sentiment": "positive" }],
      "latency_seconds": 1.1,
      "method": "Qwen-7B + Ensemble"
    },
    {
      "rating": 1.5,
      "aspects": [{ "aspect": "service", "sentiment": "negative" }],
      "latency_seconds": 0.9,
      "method": "Qwen-7B + Ensemble"
    },
    {
      "rating": 4.2,
      "aspects": [{ "aspect": "value", "sentiment": "positive" }],
      "latency_seconds": 1.0,
      "method": "Qwen-7B + Ensemble"
    }
  ],
  "total_latency": 3.456
}
```

**Performance:**

- Processes sequentially (no parallelization yet)
- Average: ~1.2s per review
- 100 reviews: ~15 seconds

**Status Codes:**

- 200 OK: Batch processing successful
- 422 Unprocessable Entity: Invalid request
- 503 Service Unavailable: Models not loaded

---

#### **POST /feedback**

**Purpose:** Submit user feedback for model improvement

**Request Body:**

```json
{
  "text": "The camera is excellent but price is too high.",
  "predicted_rating": 4.0,
  "actual_rating": 3.5,
  "corrected_aspects": [
    { "aspect": "camera", "sentiment": "positive" },
    { "aspect": "price", "sentiment": "negative" }
  ]
}
```

**Response:**

```json
{
  "status": "received",
  "message": "Feedback saved for retraining."
}
```

**Storage:**

- File: `data/feedback_loop.csv`
- Columns: timestamp, text, pred_rating, actual_rating
- Appends new row for each feedback

**CSV Format:**

```csv
timestamp,text,pred_rating,actual_rating
2026-01-31T10:30:00,The camera is excellent...,4.0,3.5
```

**Use Case:**

- Collect ground truth labels
- Identify model failures
- Prioritize retraining data
- A/B testing

---

### 9.3 API Lifespan Management

**Startup:**

1. Log startup message
2. Initialize `ReviewMindPipeline()`
3. Load Qwen model (LLM)
4. Load ensemble models (XGB, Cat, LGB)
5. Log success or failure
6. Store in global `pipeline_instance` dict

**Shutdown:**

1. Clear `pipeline_instance`
2. Log shutdown message
3. Release GPU/MPS memory

**Implementation:**

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 API Starting up...")
    try:
        pipeline_instance["model"] = ReviewMindPipeline()
        logger.info("✅ Models Loaded Successfully")
    except Exception as e:
        logger.critical(f"❌ Failed to load models: {e}")
    yield
    pipeline_instance.clear()
    logger.info("👋 API Shutting down.")
```

---

## 10. Model Architecture Details

### 10.1 LLM Component: Qwen2.5-7B-Instruct

**Base Model:** Qwen/Qwen2.5-7B-Instruct (Hugging Face)

**Architecture:**

- **Type**: Decoder-only Transformer
- **Parameters**: 7 billion
- **Context Length**: 32,768 tokens
- **Vocabulary Size**: 151,936 tokens
- **Layers**: 28
- **Hidden Size**: 4096
- **Attention Heads**: 32
- **Instruction-Tuned**: Yes (Qwen Instruct format)

**Fine-Tuning Strategy:**

#### **LoRA Configuration**

```python
{
  "r": 16,                      # Rank
  "lora_alpha": 32,             # Scaling factor
  "target_modules": ["q_proj", "v_proj"],
  "lora_dropout": 0.05,
  "bias": "none",
  "task_type": "CAUSAL_LM"
}
```

**Trainable Parameters:** ~94 million (1.3% of base model)

#### **Quantization (QLoRA)**

```python
{
  "load_in_4bit": True,
  "bnb_4bit_compute_dtype": torch.float16,
  "bnb_4bit_quant_type": "nf4",
  "bnb_4bit_use_double_quant": True
}
```

**Memory Footprint:**

- **Base Model (FP16)**: ~14GB
- **4-bit Quantized**: ~4GB
- **LoRA Adapters**: ~400MB

#### **Training Configuration**

```python
{
  "num_train_epochs": 3,
  "per_device_train_batch_size": 1,
  "gradient_accumulation_steps": 8,
  "learning_rate": 2e-4,
  "lr_scheduler_type": "cosine",
  "warmup_ratio": 0.05,
  "optimizer": "adamw_torch",
  "weight_decay": 0.01,
  "max_grad_norm": 1.0,
  "logging_steps": 10,
  "save_strategy": "epoch",
  "fp16": True  # or bf16 for A100
}
```

**Effective Batch Size:** 1 × 8 = 8

**Training Time:**

- Apple M4 Pro: ~6 hours for 3 epochs
- NVIDIA RTX 4090: ~4 hours for 3 epochs

#### **Prompt Template**

```python
template = """<|im_start|>system
You are ReviewMind. Extract aspect-sentiment pairs (positive/neutral/negative).
Return JSON array.
Input: "Screen is great but battery terrible."
Output: [{"aspect": "screen", "sentiment": "positive"}, {"aspect": "battery", "sentiment": "negative"}]
<|im_end|>
<|im_start|>user
{text}<|im_end|>
<|im_start|>assistant
["""
```

**Output Format:**

```json
[
  { "aspect": "camera", "sentiment": "positive" },
  { "aspect": "battery", "sentiment": "negative" }
]
```

---

### 10.2 Ensemble Rating Predictor

**Architecture:** Stacked Ensemble with Meta-Learning

#### **Base Models**

**1. XGBoost**

```python
XGBRegressor(
    objective="reg:squarederror",
    max_depth=5,              # Optimized via RandomizedSearchCV
    learning_rate=0.05,
    n_estimators=200,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
```

**2. CatBoost**

```python
CatBoostRegressor(
    loss_function="MAE",
    iterations=1000,
    depth=6,                  # Optimized via RandomizedSearchCV
    learning_rate=0.05,
    early_stopping_rounds=50,
    verbose=False
)
```

**3. LightGBM**

```python
LGBMRegressor(
    objective="regression",
    num_leaves=50,            # Optimized via RandomizedSearchCV
    learning_rate=0.05,
    n_estimators=1000,
    early_stopping_rounds=50,
    verbose=-1
)
```

#### **Meta-Learner (Ridge Regression)**

```python
Ridge(alpha=0.5)
```

**Input:** Out-of-fold predictions from XGB, Cat, LGB  
**Output:** Final blended prediction

**Training Process:**

1. 5-fold cross-validation
2. For each fold:
   - Train XGB, Cat, LGB on training folds
   - Predict on validation fold (OOF predictions)
3. Concatenate all OOF predictions → Meta-features
4. Train Ridge on meta-features → y_train

**Ensemble Weights (Learned from CV):**

```python
{
  'xgb': 0.33,
  'cat': 0.35,
  'lgb': 0.32
}
```

**Blending Formula:**

```python
ensemble_rating = (p_xgb * 0.33) + (p_cat * 0.35) + (p_lgb * 0.32)
```

---

### 10.3 Hybrid Blending System

**Purpose:** Combine data-driven model predictions with mathematical scoring

**Components:**

#### **1. Model Prediction (70%)**

- Ensemble output from XGB + Cat + LGB
- Data-driven, learns complex patterns
- Captures nuances, non-linear relationships

#### **2. Theoretical Score (30%)**

- Mathematical calculation based on aspect sentiments
- Provides grounding, prevents nonsensical predictions
- Formula:

  ```python
  def theoretical_score(aspects):
      total_score = 0
      total_weight = 0

      for aspect in aspects:
          # Base score
          if sentiment == "positive":
              base = 5.0
          elif sentiment == "negative":
              base = 1.0
          else:
              base = 3.0

          # Critical aspect weighting
          weight = 2.0 if is_critical(aspect) else 1.0

          total_score += base * weight
          total_weight += weight

      return total_score / total_weight
  ```

**Critical Aspects:** battery, screen, price, quality, performance, etc.

**Final Blending:**

```python
alpha = 0.70
final_rating = (alpha * model_rating) + ((1 - alpha) * theoretical_score)
final_rating = clip(final_rating, 1.0, 5.0)
```

**Example:**

```python
# Input
aspects = [
  {"aspect": "battery", "sentiment": "negative"},  # Critical
  {"aspect": "design", "sentiment": "positive"}
]

# Calculations
model_rating = 3.8  # From ensemble
theoretical_score = (1.0*2.0 + 5.0*1.0) / (2.0 + 1.0) = 2.33

# Blend
final_rating = 0.70 * 3.8 + 0.30 * 2.33 = 2.66 + 0.70 = 3.36
```

---

## 11. Feature Engineering System

### 11.1 Complete Feature List (43 Features)

#### **Aspect Features (8)**

1. `aspect_pos_count` - Number of positive aspects
2. `aspect_neg_count` - Number of negative aspects
3. `aspect_neu_count` - Number of neutral aspects
4. `aspect_total_aspects` - Total aspect count
5. `aspect_pos_ratio` - Positive / Total
6. `aspect_neg_ratio` - Negative / Total
7. `aspect_net_score` - (Positive - Negative) / Total
8. `aspect_sentiment_entropy` - Shannon entropy of sentiment distribution

**Entropy Calculation:**

```python
from scipy.stats import entropy

def calculate_entropy(aspects):
    counts = [pos_count, neg_count, neu_count]
    return entropy(counts, base=2)
```

**High Entropy:** Mixed sentiments (3, 3, 3) → Uncertain review  
**Low Entropy:** Dominant sentiment (9, 0, 0) → Clear opinion

---

#### **Text Features (25)**

**Basic Statistics (4)** 9. `word_count` - Total words 10. `char_count` - Total characters 11. `avg_word_len` - Average word length 12. `unique_word_ratio` - Unique words / Total words

**Punctuation Signals (5)** 13. `exclamation_count` - Number of "!" 14. `question_count` - Number of "?" 15. `exclamation_density` - Exclamations / Words 16. `multi_exclamation` - "!!" or "!!!" occurrences 17. `multi_question` - "??" or "???" occurrences

**Capitalization (2)** 18. `caps_ratio` - Capital letters / Total chars 19. `all_caps_words` - Fully capitalized words (len > 2)

**Sentiment Keywords (5)** 20. `strong_pos_count` - Strong positive word count 21. `strong_neg_count` - Strong negative word count 22. `has_strong_pos` - Binary: Has strong positive words 23. `has_strong_neg` - Binary: Has strong negative words 24. `strong_sentiment_net` - (Pos - Neg) / (Pos + Neg)

**Linguistic Markers (4)** 25. `negation_count` - "not", "never", "no", etc. 26. `contrast_count` - "but", "however", etc. 27. `intensifier_count` - "very", "really", etc. 28. `diminisher_count` - "somewhat", "slightly", etc.

**Uncertainty (1)** 29. `uncertainty_count` - "maybe", "perhaps", etc.

**Readability (2)** 30. `sentence_count` - Number of sentences 31. `avg_sentence_len` - Words per sentence

**Subjectivity (2)** 32. `subjectivity_markers` - "I think", "I feel", etc. 33. `first_person_count` - "I", "I'm", "I've", etc.

**Extreme Language (1)** 34. `extreme_language` - "always", "never", "absolutely", etc.

---

#### **Quality Features (6)**

35. `quality_aspect_count` - Number of extracted aspects
36. `quality_generic_ratio` - Generic aspects / Total
37. `quality_verb_ratio` - Verb aspects / Total
38. `quality_avg_aspect_len` - Average aspect name length
39. `quality_aspect_diversity` - Unique aspects / Total
40. `quality_score` - Overall quality (0-1)

**Quality Score Formula:**

```python
quality_score = 1.0
quality_score -= (generic_ratio * generic_penalty)  # -0.3 per generic
quality_score -= (verb_ratio * verb_penalty)        # -0.2 per verb
quality_score *= aspect_diversity                   # Reward diversity
quality_score = clip(quality_score, 0, 1)
```

**Generic Aspects:** product, item, thing, stuff, ...  
**Verb Aspects:** using, buying, getting, ...

---

#### **Interaction Features (4)**

41. `has_aspects` - Binary: Has any aspects
    42-44. _Reserved for future interactions_

**Total Features:** 43

---

### 11.2 Feature Importance (Top 20)

Based on XGBoost feature importance analysis:

| Rank | Feature                  | Importance | Category |
| ---- | ------------------------ | ---------- | -------- |
| 1    | aspect_net_score         | 0.185      | Aspect   |
| 2    | aspect_pos_ratio         | 0.142      | Aspect   |
| 3    | aspect_neg_ratio         | 0.128      | Aspect   |
| 4    | strong_pos_count         | 0.095      | Text     |
| 5    | strong_neg_count         | 0.087      | Text     |
| 6    | aspect_sentiment_entropy | 0.063      | Aspect   |
| 7    | quality_score            | 0.051      | Quality  |
| 8    | word_count               | 0.042      | Text     |
| 9    | strong_sentiment_net     | 0.038      | Text     |
| 10   | aspect_total_aspects     | 0.035      | Aspect   |
| 11   | contrast_count           | 0.029      | Text     |
| 12   | negation_count           | 0.024      | Text     |
| 13   | quality_aspect_diversity | 0.021      | Quality  |
| 14   | exclamation_count        | 0.018      | Text     |
| 15   | caps_ratio               | 0.015      | Text     |
| 16   | intensifier_count        | 0.012      | Text     |
| 17   | quality_generic_ratio    | 0.011      | Quality  |
| 18   | avg_sentence_len         | 0.009      | Text     |
| 19   | first_person_count       | 0.008      | Text     |
| 20   | uncertainty_count        | 0.007      | Text     |

**Key Insights:**

- **Aspect features dominate** (top 6 out of top 10)
- **Sentiment keywords** are highly predictive
- **Quality metrics** provide important context
- **Punctuation signals** capture emotional intensity

---

## 12. Training Pipeline

### 12.1 LLM Fine-Tuning

**Script:** `src/training/train.py`

**Process:**

#### **Step 1: Data Loading**

```python
from datasets import load_dataset

dataset = load_dataset("json", data_files={
    "train": "data/ready/train.jsonl",
    "validation": "data/ready/val.jsonl"
})
```

#### **Step 2: Model & Tokenizer Loading**

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

model = AutoModelForCausalLM.from_pretrained(
    "models/base/qwen2.5-7b",
    load_in_4bit=True,
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained("models/base/qwen2.5-7b")

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
```

#### **Step 3: Training Arguments**

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="models/finetuned/reviewmind-qwen-7b-v2",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch",
    fp16=True,
    optim="adamw_torch"
)
```

#### **Step 4: Training**

```python
from transformers import Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    tokenizer=tokenizer
)

trainer.train()
trainer.save_model("models/finetuned/reviewmind-qwen-7b-v2")
```

**Training Metrics:**

- Loss: ~0.8 → ~0.3 (3 epochs)
- Validation Loss: ~0.35
- Training Time: ~6 hours (M4 Pro)

---

### 12.2 Ensemble Training

**Script:** `src/training/train_ensemble_refactored.py`

**Process:**

#### **Step 1: Configuration Loading**

```python
from src.model.config import load_config

config = load_config("configs/ensemble_config.yaml")
```

#### **Step 2: Data Loading**

```python
from src.data.ensemble_data_loader import EnsembleDataLoader

loader = EnsembleDataLoader(config)
X_train, y_train, _ = loader.load_train_data()
X_val, y_val, _ = loader.load_val_data()
X_test, y_test, _ = loader.load_test_data()
```

**Data Shape:**

- X_train: (8000, 43) - 8000 reviews, 43 features
- y_train: (8000,) - ratings

#### **Step 3: Feature Scaling**

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)
```

#### **Step 4: Ensemble Training**

```python
from src.model.ensemble_trainer import EnsembleTrainer

trainer = EnsembleTrainer(config)
results = trainer.train_all(
    X_train_scaled, y_train,
    X_val_scaled, y_val,
    sample_weights=None  # Auto-computed if enabled in config
)
```

**Hyperparameter Optimization:**

- **Method**: RandomizedSearchCV
- **Iterations**: 20 random combinations per model
- **Cross-Validation**: 5-fold
- **Scoring**: Negative MAE (lower is better)
- **Parallelization**: n_jobs=-1 (use all CPU cores)

**Training Output:**

```
🔍 Optimizing XGBoost...
Fitting 5 folds for each of 20 candidates, totalling 100 fits
✅ XGB Best: {'max_depth': 5, 'learning_rate': 0.05, ...}

🐱 Optimizing CatBoost...
✅ CatBoost Best: {'depth': 6, 'learning_rate': 0.05, ...}

💡 Optimizing LightGBM...
✅ LightGBM Best: {'num_leaves': 50, 'learning_rate': 0.05, ...}

🤝 TRAINING ENSEMBLE COMBINER
Stacking Ensemble...
✅ Meta-model trained
```

#### **Step 5: Model Evaluation**

```python
from src.model.model_evaluator import ModelEvaluator

evaluator = ModelEvaluator(config)

# Predict on test set
predictions = predict_ensemble(X_test_scaled, results)

# Evaluate
metrics = evaluator.evaluate(y_test, predictions)
evaluator.print_metrics(metrics, "Test Set")
```

**Evaluation Metrics:**

```
========== Test Set Performance ==========
MAE:              0.31
RMSE:             0.42
R² Score:         0.88
Accuracy (±0.5):  89.2%
Accuracy (±1.0):  97.3%
==========================================
```

#### **Step 6: Save Models**

```python
import pickle
import xgboost as xgb

# Save models
results['xgb_model'].save_model("models/rating_production/xgb_prod.json")
results['cat_model'].save_model("models/rating_production/cat_prod.cbm")
results['lgb_model'].booster_.save_model("models/rating_production/lgb_prod.txt")

# Save scaler
with open("models/rating_production/scaler_prod.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Save metadata
metadata = {
    'ensemble_weights': results['blend_weights'],
    'cv_mae': results['cv_mae'],
    'test_metrics': metrics,
    'feature_names': X_train.columns.tolist()
}
with open("models/rating_production/training_metadata.pkl", "wb") as f:
    pickle.dump(metadata, f)
```

**Training Time:**

- Data Loading: ~2 minutes
- XGBoost: ~15 minutes
- CatBoost: ~20 minutes
- LightGBM: ~10 minutes
- Meta-learning: ~1 minute
- **Total**: ~48 minutes (M4 Pro, 14 cores)

---

## 13. Inference Pipeline

### 13.1 Single Review Inference

**Workflow:**

```python
# 1. Import pipeline
from src.pipeline.run_pipeline import ReviewMindPipeline

# 2. Initialize (loads models)
pipeline = ReviewMindPipeline()

# 3. Analyze review
text = "The camera quality is amazing but battery drains fast."
result = pipeline.analyze(text)

# 4. Access results
print(f"Rating: {result['rating']}")
for aspect in result['aspects']:
    print(f"  - {aspect['aspect']}: {aspect['sentiment']}")
```

**Detailed Process:**

#### **Step 1: Input Processing**

```python
if len(text) > 2000:
    text = text[:2000]  # Truncate
```

#### **Step 2: LLM Inference**

```python
# Build prompt
prompt = f"""<|im_start|>system
You are ReviewMind...
<|im_end|>
<|im_start|>user
{text}<|im_end|>
<|im_start|>assistant
["""

# Tokenize
inputs = tokenizer(prompt, return_tensors="pt")
input_ids = inputs["input_ids"].to(device)
attention_mask = inputs["attention_mask"].to(device)

# Generate
with torch.no_grad():
    output = llm.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=128,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

# Decode
raw_output = tokenizer.decode(
    output[0][input_ids.shape[1]:],
    skip_special_tokens=True
)
```

**Expected Output:**

```json
[
  { "aspect": "camera", "sentiment": "positive" },
  { "aspect": "battery", "sentiment": "negative" }
]
```

#### **Step 3: Parse LLM Output**

```python
try:
    # Try JSON parsing
    aspects = json.loads(clean_output)
    method = "json"
except:
    # Fallback to regex parsing
    aspects = robust_parse_llm_output(raw_output)
    method = "regex"
```

**Parsing Success Rate:**

- JSON: ~92%
- Regex Fallback: ~7%
- Failed: ~1%

#### **Step 4: Aspect Validation**

```python
valid_aspects = []
for item in aspects:
    if "aspect" in item and "sentiment" in item:
        # Normalize sentiment
        sent = item["sentiment"].lower()
        if "pos" in sent:
            sent = "positive"
        elif "neg" in sent:
            sent = "negative"
        else:
            sent = "neutral"

        valid_aspects.append({
            "aspect": item["aspect"],
            "sentiment": sent
        })
```

#### **Step 5: Feature Extraction**

```python
item = {
    "text": text,
    "aspects": valid_aspects
}
rating = rating_predictor.predict_single(item)
```

**Inside `predict_single`:**

1. Extract 43 features
2. Align with scaler feature names
3. Normalize features
4. Get base predictions (XGB, Cat, LGB)
5. Ensemble blend
6. Hybrid blend with theoretical score
7. Clip to [1.0, 5.0]

#### **Step 6: Return Results**

```python
return {
    "aspects": valid_aspects,
    "rating": round(rating, 2),
    "parsing_method": method,
    "latency_seconds": latency,
    "method": "Qwen-7B + Ensemble"
}
```

---

### 13.2 Batch Inference

**API Endpoint:** `POST /analyze/batch`

**Process:**

```python
results = []
for text in request.reviews:
    result = pipeline.analyze(text)
    results.append(result)
```

**Note:** Currently sequential. Future optimization: Batch LLM inference

---

### 13.3 Performance Optimization

**Memory Management:**

```python
# After each inference
del input_ids, attention_mask, output
gc.collect()
if torch.backends.mps.is_available():
    torch.mps.empty_cache()
```

**Device-Specific Optimizations:**

**Apple Silicon (MPS):**

- FP16 precision
- Metal acceleration
- MPS cache clearing

**NVIDIA CUDA:**

- 4-bit quantization (QLoRA)
- CUDA cache clearing
- Tensor cores utilization

**CPU:**

- FP32 precision
- No quantization
- Multi-threading

---

## 14. Frontend Architecture

### 14.1 Technology Stack

**Framework:** Next.js 16 (App Router)  
**UI Library:** React 19  
**Styling:** Tailwind CSS 4  
**Components:** Radix UI + shadcn/ui  
**HTTP Client:** Axios  
**Animations:** Framer Motion  
**State Management:** React Hooks (useState)

### 14.2 File Structure

```
frontend/
├── app/
│   ├── layout.tsx          # Root layout (metadata, fonts)
│   ├── page.tsx            # Main review analyzer page
│   └── globals.css         # Global styles + Tailwind imports
├── components/
│   ├── StarRating.tsx      # Star rating display component
│   └── ui/                 # Radix UI components
│       ├── button.tsx
│       ├── badge.tsx
│       ├── textarea.tsx
│       ├── alert.tsx
│       ├── separator.tsx
│       └── ...
├── lib/
│   └── utils.ts            # Utility functions (cn, etc.)
├── types.ts                # TypeScript type definitions
├── package.json
├── tsconfig.json
└── tailwind.config.ts
```

### 14.3 Main Page Component

**File:** `app/page.tsx`

**State Management:**

```typescript
const [text, setText] = useState("");
const [loading, setLoading] = useState(false);
const [result, setResult] = useState<ReviewResponse | null>(null);
const [error, setError] = useState<string | null>(null);
```

**API Integration:**

```typescript
const handleAnalyze = async (inputText: string) => {
  setLoading(true);
  setResult(null);
  setError(null);

  try {
    const response = await axios.post<ReviewResponse>(
      "http://localhost:8000/analyze",
      { text: inputText },
    );
    setResult(response.data);
  } catch (err) {
    setError("Analysis engine is offline.");
  } finally {
    setLoading(false);
  }
};
```

**UI Components:**

1. **Header Section**
   - Logo + "ReviewMind" branding
   - BETA badge
   - Headline with gradient text
   - Tagline

2. **Input Section**
   - Large textarea (220px height)
   - Glassmorphism design
   - Gradient border on hover
   - Character limit: 5000

3. **Quick Samples**
   - 3 pre-filled example reviews
   - One-click test buttons
   - Emoji labels for clarity

4. **Action Button**
   - Gradient background (indigo → purple)
   - Loading state with spinner
   - Disabled when empty or loading

5. **Results Panel**
   - Star rating visualization
   - Numerical rating (large display)
   - Aspect list with sentiment badges
   - Latency display
   - Animated entrance (Framer Motion)

6. **Error Handling**
   - Red alert banner
   - Clear error messages

### 14.4 Type Definitions

**File:** `types.ts`

```typescript
export interface AspectResult {
  aspect: string;
  sentiment: "positive" | "negative" | "neutral";
}

export interface ReviewResponse {
  rating: number;
  aspects: AspectResult[];
  latency_seconds: number;
  method: string;
}
```

### 14.5 Styling System

**Tailwind Configuration:**

```typescript
// tailwind.config.ts
export default {
  darkMode: ["class"],
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        border: "hsl(var(--border))",
        background: "hsl(var(--background))",
        // ... shadcn/ui color system
      },
      animation: {
        blob: "blob 7s infinite",
      },
      keyframes: {
        blob: {
          "0%": { transform: "translate(0px, 0px) scale(1)" },
          "33%": { transform: "translate(30px, -50px) scale(1.1)" },
          "66%": { transform: "translate(-20px, 20px) scale(0.9)" },
          "100%": { transform: "translate(0px, 0px) scale(1)" },
        },
      },
    },
  },
  plugins: [require("tailwindcss-animate")],
};
```

**Global Styles:**

```css
/* globals.css */
@layer base {
  :root {
    --background: 0 0% 100%;
    --foreground: 222.2 84% 4.9%;
    --primary: 222.2 47.4% 11.2%;
    /* ... CSS variables for theme */
  }
}
```

**Design Features:**

- Glassmorphism (backdrop-blur + transparency)
- Aurora background (animated gradient blobs)
- Smooth transitions (300ms ease)
- Responsive design (mobile-first)
- Dark mode ready (not yet implemented)

### 14.6 Component Library (shadcn/ui)

**Installation:**

```bash
npx shadcn-ui@latest init
npx shadcn-ui@latest add button badge textarea alert separator
```

**Usage:**

```typescript
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";

<Button variant="default" size="lg">
  Analyze Review
</Button>

<Badge variant="success">
  positive
</Badge>
```

**Variants:**

- Button: default, destructive, outline, secondary, ghost, link
- Badge: default, secondary, destructive, outline

---

## 15. Data Schema & Formats

### 15.1 Raw Data Formats

#### **SemEval XML Format**

```xml
<?xml version="1.0" encoding="UTF-8"?>
<sentences>
  <sentence id="1">
    <text>The pizza is delicious.</text>
    <aspectTerms>
      <aspectTerm term="pizza" polarity="positive" from="4" to="9"/>
    </aspectTerms>
  </sentence>
</sentences>
```

#### **Amazon CSV Format**

```csv
review_id,text,rating,category
A123,Great product but expensive.,4.0,Electronics
```

### 15.2 Processed Data Format

**File:** `data/splits/train.json`

```json
[
  {
    "text": "The camera quality is amazing but battery drains fast.",
    "aspects": [
      { "aspect": "camera", "sentiment": "positive" },
      { "aspect": "battery", "sentiment": "negative" }
    ],
    "rating": 3.5,
    "source": "amazon"
  }
]
```

**Schema:**

```typescript
interface ProcessedReview {
  text: string; // Review text
  aspects: AspectSentiment[]; // Extracted aspects
  rating: number; // 1.0 - 5.0
  source: "amazon" | "semeval"; // Data source
}

interface AspectSentiment {
  aspect: string; // Aspect name (e.g., "camera")
  sentiment: "positive" | "negative" | "neutral";
}
```

### 15.3 LLM Training Format

**File:** `data/ready/train.jsonl`

```jsonl
{
  "instruction": "Analyze the following review...",
  "input": "Great camera!",
  "output": {
    "aspects": [
      {
        "aspect": "camera",
        "sentiment": "positive"
      }
    ],
    "rating": 5
  }
}
```

**Schema:**

```typescript
interface LLMTrainingExample {
  instruction: string; // System instruction
  input: string; // User review
  output: {
    aspects: AspectSentiment[];
    rating: number;
  };
}
```

### 15.4 Feature Matrix Format

**After Feature Extraction:**

| text            | aspects | aspect_pos_count | aspect_neg_count | word_count | ... | rating |
| --------------- | ------- | ---------------- | ---------------- | ---------- | --- | ------ |
| "Great camera!" | [...]   | 1                | 0                | 2          | ... | 5.0    |

**Shape:** (N, 43+2) → (N, 43) features + (N, 1) target

### 15.5 API Request/Response Formats

**Request:**

```json
{
  "text": "Review text here..."
}
```

**Response:**

```json
{
  "rating": 4.2,
  "aspects": [{ "aspect": "camera", "sentiment": "positive" }],
  "latency_seconds": 1.234,
  "method": "Qwen-7B + Ensemble"
}
```

### 15.6 Feedback Loop Format

**File:** `data/feedback_loop.csv`

```csv
timestamp,text,pred_rating,actual_rating
2026-01-31T10:30:00,The camera is excellent...,4.0,3.5
```

---

## 16. Interactions & Dependencies

### 16.1 Component Interaction Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        Frontend (Next.js)                        │
│  • User Input: Textarea                                          │
│  • Display: Star Rating, Aspect List                             │
└────────────────────────┬────────────────────────────────────────┘
                         │ HTTP POST /analyze
                         ↓
┌─────────────────────────────────────────────────────────────────┐
│                      FastAPI Server                              │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │  main.py                                                   │ │
│  │  • Endpoint: analyze_review(request: ReviewRequest)       │ │
│  │  • Calls: pipeline.analyze(text)                          │ │
│  └────────────┬───────────────────────────────────────────────┘ │
└───────────────┼─────────────────────────────────────────────────┘
                │
                ↓
┌─────────────────────────────────────────────────────────────────┐
│              ReviewMindPipeline (run_pipeline.py)                │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │  analyze(text: str) -> dict                                │ │
│  │  1. LLM Inference                                          │ │
│  │  2. Parse Output                                           │ │
│  │  3. Feature Extraction                                     │ │
│  │  4. Rating Prediction                                      │ │
│  └────┬───────────────────────────┬───────────────────────────┘ │
└───────┼───────────────────────────┼─────────────────────────────┘
        │                           │
        ↓                           ↓
┌──────────────────┐      ┌──────────────────────────────────────┐
│  Qwen LLM        │      │  EnsembleRatingPredictor             │
│  • Tokenizer     │      │  ┌────────────────────────────────┐  │
│  • Model         │      │  │  predict_single(item)          │  │
│  • Generate      │      │  │  1. Extract Features           │  │
└──────────────────┘      │  │  2. Scale Features             │  │
                          │  │  3. Ensemble Predict           │  │
                          │  │  4. Hybrid Blend               │  │
                          │  └────┬───────────────────────────┘  │
                          └───────┼─────────────────────────────┘
                                  │
        ┌─────────────────────────┼────────────────────┐
        ↓                         ↓                    ↓
┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐
│  XGBoost        │   │  CatBoost       │   │  LightGBM       │
│  predict()      │   │  predict()      │   │  predict()      │
└─────────────────┘   └─────────────────┘   └─────────────────┘
        │                         │                    │
        └─────────────────────────┼────────────────────┘
                                  ↓
                          ┌──────────────────┐
                          │  Weighted Average│
                          │  + Theoretical   │
                          │  = Final Rating  │
                          └──────────────────┘
```

### 16.2 Data Flow Dependencies

```
Raw Data (XML/CSV)
  ↓ (ingestion.py)
Cleaned JSON
  ↓ (labeler.py)
Labeled Data
  ↓ (preprocess.py)
Train/Val/Test Splits
  ↓ (format_for_training.py)
LLM Training Format (JSONL)
  ↓ (train.py)
Fine-tuned LoRA Adapters
  ↓ (merge_models.py)
Merged Qwen Model
  ↓ (run_pipeline.py)
Production Inference
```

### 16.3 Model Dependencies

```
ReviewMindPipeline
├── Depends On:
│   ├── transformers (AutoModelForCausalLM, AutoTokenizer)
│   ├── torch (inference, device management)
│   ├── EnsembleRatingPredictor
│   └── robust_parse_llm_output
│
EnsembleRatingPredictor
├── Depends On:
│   ├── xgboost (XGBRegressor)
│   ├── catboost (CatBoostRegressor)
│   ├── lightgbm (Booster)
│   ├── sklearn (StandardScaler)
│   ├── ProductionFeatureExtractor
│   └── EnsembleModelConfig
│
ProductionFeatureExtractor
├── Depends On:
│   ├── AspectParser
│   ├── TextFeatureExtractor
│   ├── AspectQualityAnalyzer
│   └── EnsembleModelConfig
│
EnsembleTrainer
├── Depends On:
│   ├── sklearn (RandomizedSearchCV)
│   ├── xgboost, catboost, lightgbm
│   └── EnsembleModelConfig
```

### 16.4 Configuration Dependencies

```
ensemble_config.yaml
├── Used By:
│   ├── EnsembleTrainer (hyperparameters)
│   ├── EnsembleDataLoader (data paths)
│   ├── ProductionFeatureExtractor (lexicons, thresholds)
│   ├── EnsembleRatingPredictor (critical keywords)
│   └── ModelEvaluator (metrics)
```

---

## 17. Deployment & Production

### 17.1 Production Checklist

- [x] Model artifacts saved (`models/rating_production/`)
- [x] Configuration externalized (`configs/ensemble_config.yaml`)
- [x] API health check endpoint (`/health`)
- [x] Error handling & logging
- [x] CORS configuration
- [x] Input validation (Pydantic)
- [x] Memory management (GPU/MPS cache clearing)
- [ ] Docker containerization
- [ ] CI/CD pipeline
- [ ] Monitoring (Prometheus, Grafana)
- [ ] Load balancing
- [ ] Auto-scaling

### 17.2 Monitoring (Planned)

**Metrics to Track:**

- Request latency (p50, p95, p99)
- Throughput (requests/sec)
- Error rate
- Model inference time
- Memory usage
- GPU/MPS utilization

**Logging:**

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/reviewmind.log"),
        logging.StreamHandler()
    ]
)
```

---

## 18. Performance Metrics

### 18.1 Model Performance

#### **Aspect Extraction**

- **F1 Score**: 0.87
- **Precision**: 0.89
- **Recall**: 0.85

#### **Sentiment Classification**

- **Accuracy**: 0.89
- **F1 Score**: 0.88

#### **Rating Prediction**

- **MAE**: 0.31 (Mean Absolute Error)
- **RMSE**: 0.42 (Root Mean Squared Error)
- **R² Score**: 0.88
- **Accuracy (±0.5 stars)**: 89.2%
- **Accuracy (±1.0 stars)**: 97.3%

**Interpretation:**

- On average, predictions are off by 0.31 stars
- 89% of predictions are within 0.5 stars of actual rating
- 97% within 1 star (excellent for production)

### 18.2 Inference Performance

**Hardware:** Apple M4 Pro (14-core CPU, 20-core GPU, 24GB RAM)

| Metric                       | Value                     |
| ---------------------------- | ------------------------- |
| Single Review Latency        | 1.2 - 1.8s                |
| Batch (10 reviews)           | ~12s (1.2s/review)        |
| Batch (100 reviews)          | ~120s (1.2s/review)       |
| Memory Usage (Models Loaded) | ~4.2 GB                   |
| CPU Usage                    | 40-60%                    |
| GPU Usage                    | 70-90% (during inference) |

**Latency Breakdown:**

- LLM Inference: ~0.8s (67%)
- Feature Extraction: ~0.2s (17%)
- Ensemble Prediction: ~0.15s (13%)
- Parsing & Post-processing: ~0.05s (3%)

### 18.3 Scalability Estimates

**Single Instance (M4 Pro):**

- Concurrent Requests: 1 (sequential processing)
- Throughput: ~0.8 requests/sec
- Daily Capacity: ~70,000 reviews (24h operation)

**Horizontal Scaling (10 instances):**

- Throughput: ~8 requests/sec
- Daily Capacity: ~700,000 reviews

**Optimization Opportunities:**

- Batch LLM inference (10x speedup potential)
- Model quantization (2x speedup, 50% memory reduction)
- Async processing (FastAPI async endpoints)
- GPU batching (5x speedup for ensemble)

### 18.4 Cost Analysis (Cloud Deployment)

**AWS Pricing (Estimated):**

| Resource      | Type                    | Cost/Hour    | Monthly (24/7) |
| ------------- | ----------------------- | ------------ | -------------- |
| EC2 Instance  | g5.xlarge (NVIDIA A10G) | $1.006       | $730           |
| Storage       | 100GB EBS               | $0.01/GB     | $10            |
| Load Balancer | ALB                     | $0.0225/hour | $16            |
| **Total**     |                         |              | **$756/month** |

**Serverless Alternative (Lambda + SageMaker):**

- Lambda: $0.20/million requests
- SageMaker Inference: $0.224/hour
- **Estimated**: $200-400/month (moderate usage)

---

## 📊 Summary Statistics

### Project Metrics

| Metric                      | Count                 |
| --------------------------- | --------------------- |
| **Total Files**             | 87                    |
| **Python Files**            | 34                    |
| **TypeScript/TSX Files**    | 12                    |
| **Configuration Files**     | 8                     |
| **Documentation Files**     | 6                     |
| **Total Lines of Code**     | ~15,000               |
| **Total Classes**           | 18                    |
| **Total Methods/Functions** | 127                   |
| **API Endpoints**           | 4                     |
| **ML Models**               | 4 (Qwen + 3 ensemble) |
| **Features Engineered**     | 43                    |
| **Training Data Size**      | ~10,000 reviews       |

### Technology Adoption

| Category           | Technologies                                       |
| ------------------ | -------------------------------------------------- |
| **Languages**      | Python 3.10+, TypeScript 5.x                       |
| **ML Frameworks**  | PyTorch, Transformers, XGBoost, CatBoost, LightGBM |
| **Web Frameworks** | FastAPI, Next.js, React                            |
| **Data Science**   | Pandas, NumPy, Scikit-learn                        |
| **UI/UX**          | Tailwind CSS, Radix UI, Framer Motion              |
| **DevOps**         | (Planned: Docker, Kubernetes, GitHub Actions)      |

---

## 🎯 Key Takeaways for Gemini 3.0 Pro

### Architecture Pattern

**Hybrid AI System**: Combines fine-tuned LLM (Qwen) for aspect extraction with traditional ML ensemble (XGB+Cat+LGB) for rating prediction. Unique blending approach (70% ML + 30% mathematical grounding) ensures both accuracy and interpretability.

### Data Flow

**Raw Data → Semi-Supervised Labeling → LLM Fine-tuning → Feature Engineering → Ensemble Training → Production Inference**

### Core Innovation

**Hybrid Blending**: Model predictions are blended with theoretical scores to prevent nonsensical outputs while preserving learned nuances.

### Production Readiness

- Type-safe configuration (Pydantic + dataclasses)
- Robust error handling (4-stage fallback parsing)
- Memory management (GPU cache clearing)
- API monitoring (health checks, latency tracking)
- User feedback loop (continuous improvement)

### Extensibility

- Configuration-driven (no code changes for hyperparameter tuning)
- Modular design (swap LLM or ensemble models independently)
- Open aspect taxonomy (easy to add new domains)

---

## 📝 Conclusion

This document provides a **complete technical specification** of the ReviewMind project. Every class, method, interaction, and data flow has been documented for comprehensive understanding by AI systems like Gemini 3.0 Pro.

**For Questions or Clarifications:**

- GitHub: [@barandincoguz](https://github.com/barandincoguz)
- Repository: [SentimentAnalysis](https://github.com/barandincoguz/SentimentAnalysis)

**Last Updated:** January 31, 2026  
**Document Version:** 1.0
