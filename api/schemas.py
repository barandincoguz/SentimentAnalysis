from pydantic import BaseModel, Field
from typing import List, Optional

# --- Temel Modeller ---
class AspectResult(BaseModel):
    aspect: str
    sentiment: str

class ReviewRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, example="Amazing screen but terrible battery life.")

class ReviewResponse(BaseModel):
    rating: float
    aspects: List[AspectResult]
    latency_seconds: float
    method: str

# --- Batch Modelleri ---
class BatchReviewRequest(BaseModel):
    reviews: List[str]
    
class BatchReviewResponse(BaseModel):
    results: List[ReviewResponse]
    total_latency: float

# --- Feedback Modelleri ---
class FeedbackRequest(BaseModel):
    text: str
    predicted_rating: float
    actual_rating: float
    corrected_aspects: Optional[List[AspectResult]] = None