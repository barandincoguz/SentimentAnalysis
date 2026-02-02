import sys
import os
import time
import logging
import csv
from datetime import datetime
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# --- PATH AYARI (Garanti Çözüm) ---
# api/main.py -> ReviewMind/api/main.py
current_dir = os.path.dirname(os.path.abspath(__file__))
# ReviewMind/ (Proje Kökü)
root_dir = os.path.abspath(os.path.join(current_dir, "../"))

if root_dir not in sys.path:
    sys.path.append(root_dir)

# --- İMPORTLAR ---
try:
    # Az önce güncellediğimiz pipeline
    from src.pipeline.run_pipeline import ReviewMindPipeline
    from api.schemas import (
        ReviewRequest, ReviewResponse, 
        BatchReviewRequest, BatchReviewResponse, 
        FeedbackRequest
    )
except ImportError as e:
    print(f"❌ HATA: Modül import hatası. Root dir: {root_dir}")
    raise e

# Logger Setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("ReviewMindAPI")

# Global Pipeline Variable
pipeline_instance = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 API Starting up... Initializing AI Pipeline.")
    try:
        # Pipeline'ı başlat (Bu işlem LLM ve Ensemble modellerini RAM'e yükler)
        pipeline_instance["model"] = ReviewMindPipeline()
        logger.info("✅ All Models Loaded Successfully (Qwen + Ensemble). Ready.")
    except Exception as e:
        logger.critical(f"❌ Failed to load models: {e}")
        # Hata olsa bile app çalışsın ki /health endpoint'i cevap verebilsin
    yield
    pipeline_instance.clear()
    logger.info("👋 API Shutting down.")

app = FastAPI(
    title="ReviewMind API",
    description="Aspect-Based Sentiment Analysis & Rating Prediction API (Production v7.3)",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.get("/health")
def health():
    """Health check endpoint for Docker"""
    status = "ready" if "model" in pipeline_instance else "loading_or_failed"
    return {"status": status, "version": "7.3"}

@app.post("/analyze", response_model=ReviewResponse)
def analyze_review(request: ReviewRequest):
    if "model" not in pipeline_instance:
        raise HTTPException(status_code=503, detail="AI Models are still loading or failed to load.")
    
    try:
        # Pipeline'ın analyze metodunu çağır
        result = pipeline_instance["model"].analyze(request.text)
        
        return ReviewResponse(
            rating=result["rating"],
            aspects=result["aspects"],
            latency_seconds=round(result["latency_seconds"], 4),
            method=result.get("parsing_method", "Ensemble") 
        )
        
    except Exception as e:
        logger.error(f"Prediction Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/batch", response_model=BatchReviewResponse)
def analyze_batch(request: BatchReviewRequest):
    if "model" not in pipeline_instance:
        raise HTTPException(status_code=503, detail="Model not ready")
    
    results = []
    start_time = time.time()
    
    # Batch işlemleri için ileride threading eklenebilir
    for text in request.reviews:
        try:
            res = pipeline_instance["model"].analyze(text)
            results.append(ReviewResponse(
                rating=res["rating"],
                aspects=res["aspects"],
                latency_seconds=res["latency_seconds"],
                method=res.get("parsing_method", "Ensemble")
            ))
        except Exception:
            results.append(ReviewResponse(rating=0.0, aspects=[], latency_seconds=0, method="error"))
            
    total_time = time.time() - start_time
    return BatchReviewResponse(results=results, total_latency=total_time)

@app.post("/feedback")
def submit_feedback(feedback: FeedbackRequest):
    # Feedback dosyasını data klasörüne kaydet
    file_path = os.path.join(root_dir, "data", "feedback_loop.csv")
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    file_exists = os.path.isfile(file_path)
    
    with open(file_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "text", "pred_rating", "actual_rating"])
        
        writer.writerow([
            datetime.now().isoformat(),
            feedback.text,
            feedback.predicted_rating,
            feedback.actual_rating
        ])
    
    return {"status": "received", "message": "Feedback saved for retraining."}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)