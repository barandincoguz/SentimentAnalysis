import sys
import os
import time
import logging
import csv
from datetime import datetime
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
import uvicorn

# --- PATH AYARI ---
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)

if root_dir not in sys.path:
    sys.path.append(root_dir)

# --- İMPORTLAR ---
try:
    from src.pipeline.run_pipeline import ReviewMindPipeline
    from api.schemas import (
        ReviewRequest, ReviewResponse, 
        BatchReviewRequest, BatchReviewResponse, 
        FeedbackRequest
    )
except ImportError as e:
    print("❌ HATA: Modüller bulunamadı.")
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
    logger.info("🚀 API Starting up... Loading models into RAM.")
    try:
        pipeline_instance["model"] = ReviewMindPipeline()
        logger.info("✅ Models loaded successfully. Ready to serve.")
    except Exception as e:
        logger.critical(f"❌ Failed to load models: {e}")
    yield
    pipeline_instance.clear()
    logger.info("👋 API Shutting down.")

app = FastAPI(
    title="ReviewMind API",
    description="Aspect-Based Sentiment Analysis & Rating Prediction API",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/")
def health_check():
    status = "ready" if "model" in pipeline_instance else "loading_or_failed"
    return {"status": status}

@app.post("/predict", response_model=ReviewResponse)
def analyze_review(request: ReviewRequest):
    if "model" not in pipeline_instance:
        raise HTTPException(status_code=503, detail="Inference Model is loading or failed.")
    
    start_time = time.time()
    
    try:
        result = pipeline_instance["model"].analyze(request.text)
        process_time = time.time() - start_time
        
        # --- DÜZELTME BURADA ---
        # result["method"] yerine result.get("parsing_method") kullanıyoruz.
        return ReviewResponse(
            rating=result["rating"],
            aspects=result["aspects"],
            latency_seconds=round(process_time, 4),
            method=result.get("parsing_method", "unknown") 
        )
        
    except Exception as e:
        logger.error(f"Prediction Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch", response_model=BatchReviewResponse)
def predict_batch(request: BatchReviewRequest):
    if "model" not in pipeline_instance:
        raise HTTPException(status_code=503, detail="Model not ready")
    
    results = []
    start_time = time.time()
    
    for text in request.reviews:
        try:
            res = pipeline_instance["model"].analyze(text)
            # --- DÜZELTME BURADA DA YAPILDI ---
            results.append(ReviewResponse(
                rating=res["rating"],
                aspects=res["aspects"],
                latency_seconds=0.0,
                method=res.get("parsing_method", "unknown")
            ))
        except Exception:
            results.append(ReviewResponse(rating=0.0, aspects=[], latency_seconds=0, method="error"))
            
    total_time = time.time() - start_time
    return BatchReviewResponse(results=results, total_latency=total_time)

@app.post("/feedback")
def submit_feedback(feedback: FeedbackRequest):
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
    
    return {"status": "received", "message": "Feedback saved."}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)