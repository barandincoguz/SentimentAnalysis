import os
import sys
import torch
import json
import gc
import logging
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Proje yollarını bağla
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.ensemble_predictor import EnsembleRatingPredictor
from src.utils.llm_parser import robust_parse_llm_output

# --- CONFIG ---
BASE_PATH = "/Users/barandincoguz/Desktop/ReviewMind Sentiment Analysis"
MODEL_PATH_LLM = os.path.join(BASE_PATH, "models/final/reviewmind-qwen-7b-merged")
RATING_MODEL_DIR = os.path.join(BASE_PATH, "models/rating_production")

# --- LOGGER SETUP ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("ReviewMindPipeline")


class ReviewMindPipeline:
    def __init__(self, model_dir=RATING_MODEL_DIR, llm_path=MODEL_PATH_LLM):
        # ============================================================
        # ÇÖZÜM 1: AGRESİF BELLEK TEMİZLİĞİ
        # ============================================================
        logger.info("🧹 Aggressive memory cleanup...")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        logger.info("🏗️  Initializing ReviewMind Pipeline (Memory Optimized)...")

        try:
            # Tokenizer yükle (Mistral regex fix)
            self.tokenizer = AutoTokenizer.from_pretrained(
                llm_path,
                trust_remote_code=True,
                use_fast=True
            )
            
            # Padding side ayarla
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = 'left'
            
            # MPS (Apple Silicon) kontrolü
            if torch.backends.mps.is_available():
                device = "mps"
                logger.info("🍎 Using Apple Silicon MPS (FP16)")
                
                # MPS için optimize edilmiş yükleme
                self.llm = AutoModelForCausalLM.from_pretrained(
                    llm_path,
                    device_map={"": device},
                    dtype=torch.float16,
                    low_cpu_mem_usage=True,
                    trust_remote_code=True,
                    # Bellek optimizasyonu
                    use_cache=True,  # KV cache kullan
                    attn_implementation="sdpa"  # Scaled dot-product attention
                )
                
            elif torch.cuda.is_available():
                device = "cuda"
                logger.info("🚀 Using NVIDIA CUDA with 4-bit quantization")
                
                # CUDA için quantization
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
                
                self.llm = AutoModelForCausalLM.from_pretrained(
                    llm_path,
                    quantization_config=quantization_config,
                    device_map="auto",
                    low_cpu_mem_usage=True,
                    dtype=torch.float16,
                    trust_remote_code=True
                )
                
            else:
                device = "cpu"
                logger.warning("💻 Using CPU (slow, not recommended)")
                
                self.llm = AutoModelForCausalLM.from_pretrained(
                    llm_path,
                    device_map=device,
                    dtype=torch.float32,
                    low_cpu_mem_usage=True,
                    trust_remote_code=True
                )
            
            # ============================================================
            # ÇÖZÜM 3: MODEL EVALUATION MODE
            # ============================================================
            self.llm.eval()  # Training modunu kapat (gradient hesaplama yok)
            
            # Gereksiz gradient hesaplamalarını kapat
            for param in self.llm.parameters():
                param.requires_grad = False

            # ============================================================
            # ÇÖZÜM 4: PREDICTOR'U SONRA YÜKLE
            # ============================================================
            logger.info("📊 Loading Ensemble Predictor...")
            self.predictor = EnsembleRatingPredictor(model_dir=model_dir)
            
            # Son temizlik
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            
            logger.info("✅ System Ready (Memory Optimized).")

        except Exception as e:
            logger.critical(f"❌ Initialization Failed: {e}")
            raise e

    def analyze(self, text: str):
        # Input truncation
        if len(text) > 5000:
            logger.warning(f"⚠️ Input too long ({len(text)} chars). Truncating...")
            text = text[:5000]

        # OPTIMIZED PROMPT (Accuracy Focused)
        prompt = f"""<|im_start|>system
You are ReviewMind, an expert aspect-based sentiment analyzer. Extract aspect-sentiment pairs from reviews.

RULES:
1. Output ONLY valid JSON array format
2. Each object: {{"aspect": "name", "sentiment": "positive/neutral/negative"}}
3. Handle negations: "No complaints"→positive, "Not bad"→positive, "Nothing special"→neutral
4. Use "overall" when no specific aspect mentioned
5. Aspect names: 1-3 words maximum

CATEGORIES: quality, price, delivery, support, performance, design, value, service, battery, screen, camera

EXAMPLES:

Input: "Screen is great but battery terrible. Camera decent."
Output: [{{"aspect": "screen", "sentiment": "positive"}}, {{"aspect": "battery", "sentiment": "negative"}}, {{"aspect": "camera", "sentiment": "neutral"}}]

Input: "No complaints! Works perfectly."
Output: [{{"aspect": "performance", "sentiment": "positive"}}]

Input: "Not bad for the price."
Output: [{{"aspect": "value", "sentiment": "positive"}}]

Input: "Love it!"
Output: [{{"aspect": "overall", "sentiment": "positive"}}]
<|im_end|>
<|im_start|>user
Analyze this review and extract aspect-sentiment pairs:

{text}<|im_end|>
<|im_start|>assistant
["""

        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.llm.device)

        # ============================================================
        # ÇÖZÜM 5: INFERENCE SIRASINDA BELLEK OPTİMİZASYONU
        # ============================================================
        with torch.no_grad():  # Gradient hesaplama
            with torch.inference_mode():  # İlave optimizasyon
                out = self.llm.generate(
                    **inputs,
                    max_new_tokens=120,  # Reduced: Sadeleşmiş prompt için yeterli
                    do_sample=False,
                    temperature=0.0,
                    top_p=1.0,
                    repetition_penalty=1.05,  # Minimal to avoid cutting valid content
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    stop_strings=["<|im_end|>"],  # SAFE: Only use model's natural stop
                    tokenizer=self.tokenizer
                )

        raw_output = self.tokenizer.decode(
            out[0][len(inputs["input_ids"][0]):], 
            skip_special_tokens=True
        ).strip()
        
        # SAFE JSON post-processing 
        raw_output = raw_output.strip()
        
        # SAFE: Find last complete JSON array structure
        json_start = -1
        json_end = -1
        bracket_count = 0
        
        for i, char in enumerate(raw_output):
            if char == '[':
                if json_start == -1:
                    json_start = i
                bracket_count += 1
            elif char == ']':
                bracket_count -= 1
                if bracket_count == 0 and json_start != -1:
                    json_end = i
                    break
        
        # Extract safe JSON if found, else repair
        if json_start != -1 and json_end != -1:
            raw_output = raw_output[json_start:json_end+1]
        else:
            # Conservative repair: only add missing brackets
            if not raw_output.startswith("["):
                raw_output = "[" + raw_output
            if not raw_output.endswith("]"):
                # Close incomplete objects conservatively
                open_braces = raw_output.count('{') - raw_output.count('}')
                raw_output += "}" * max(0, open_braces)
                raw_output += "]"

        # ============================================================
        # PARSING
        # ============================================================
        aspects = []
        parsing_method = "json"

        try:
            clean_json = raw_output.replace("'", '"').strip()
            clean_json = clean_json.replace('\n', ' ')
            clean_json = ' '.join(clean_json.split())
            
            aspects = json.loads(clean_json)

            valid_aspects = []
            if isinstance(aspects, list):
                for item in aspects:
                    if isinstance(item, dict) and "aspect" in item and "sentiment" in item:
                        sentiment = str(item["sentiment"]).lower().strip()
                        if sentiment in ["positive", "neutral", "negative"]:
                            valid_aspects.append({
                                "aspect": str(item["aspect"]).strip(),
                                "sentiment": sentiment
                            })
            aspects = valid_aspects

            if not aspects:
                raise ValueError("No valid aspects found in JSON")

        except Exception as e:
            logger.warning(f"🛡️ JSON parsing failed. Using Regex Fallback.")
            
            # Regex fallback varsa kullan, yoksa basit parsing
            try:
                aspects = robust_parse_llm_output(raw_output)
                parsing_method = "regex"
            except Exception as fallback_error:
                logger.warning(f"⚠️ Regex fallback also failed: {str(fallback_error)}")
                aspects = []
                parsing_method = "manual"
            
            # Manuel parsing son çare
            if not aspects:
                logger.info("🔧 Attempting manual parsing...")
                import re
                
                # STRICT Pattern 1: Complete JSON objects only
                pattern1 = r'\{\s*"aspect"\s*:\s*"([^"]{1,50})"\s*,\s*"sentiment"\s*:\s*"(positive|negative|neutral)"\s*\}'
                matches1 = re.findall(pattern1, raw_output, re.IGNORECASE)
                
                # STRICT Pattern 2: Colon format with validation
                pattern2 = r'(?:^|[,;])\s*([a-zA-Z][a-zA-Z\s]{1,20})\s*:\s*(positive|negative|neutral)'
                matches2 = re.findall(pattern2, raw_output, re.IGNORECASE | re.MULTILINE)
                
                all_matches = matches1 + matches2
                
                for aspect, sentiment in all_matches:
                    aspect = aspect.strip().strip('"').strip("'")
                    sentiment = sentiment.strip().strip('"').strip("'").lower()
                    
                    if sentiment in ["positive", "neutral", "negative"]:
                        aspects.append({
                            "aspect": aspect,
                            "sentiment": sentiment
                        })
            
            # Hala boşsa fallback
            if not aspects:
                logger.error("❌ All parsing methods failed. Using fallback.")
                aspects = [{"aspect": "overall", "sentiment": "neutral"}]
                parsing_method = "fallback"

        # ============================================================
        # RATING PREDICTION
        # ============================================================
        try:
            rating = self.predictor.predict_single({"text": text, "aspects": aspects})
            rating = round(float(rating), 2)
            rating = max(1.0, min(5.0, rating))
        except Exception as e:
            logger.error(f"❌ Prediction Error: {e}")
            # BUSINESS RULES AWARE fallback scoring
            if aspects:
                sentiment_counts = {"positive": 0, "neutral": 0, "negative": 0}
                for a in aspects:
                    sentiment_counts[a["sentiment"]] += 1
                
                total = len(aspects)
                pos_weight = sentiment_counts["positive"] / total
                neg_weight = sentiment_counts["negative"] / total
                neu_weight = sentiment_counts["neutral"] / total
                
                # Base scoring
                rating = (pos_weight * 4.2) + (neu_weight * 3.0) + (neg_weight * 1.9)
                
                # Apply simplified business rules manually
                critical_negative = False
                critical_aspects = ['quality', 'build quality', 'performance', 'durability']
                for a in aspects:
                    if a['sentiment'] == 'negative':
                        aspect_name = a['aspect'].lower()
                        if any(crit in aspect_name for crit in critical_aspects):
                            rating -= 1.5  # Critical negative penalty
                            rating = min(rating, 3.0)  # Cap at 3.0
                            critical_negative = True
                            break
                
                rating = round(max(1.0, min(5.0, rating)), 2)
            else:
                rating = 3.0

        # ============================================================
        # ÇÖZÜM 6: HER INFERENCE SONRASI TEMIZLIK
        # ============================================================
        del inputs, out
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        logger.info(f"✅ Analyzed ({parsing_method}): {len(aspects)} aspects, Rating: {rating}")

        return {
            "aspects": aspects,
            "rating": rating,
            "parsing_method": parsing_method,
            "input_truncated": len(text) > 5000,
            "raw_llm_output": raw_output
        }


if __name__ == "__main__":
    # Test
    pipe = ReviewMindPipeline()
    
    test_cases = [
        "I absolutely love the camera resolution, but the battery drains too fast.",
        "No complaints at all! Everything works perfectly.",
        "Not bad, decent value for money.",
        "Terrible quality but great customer support.",
        "Average performance, nothing special. Packaging was damaged."
    ]
    
    for i, review in enumerate(test_cases, 1):
        print(f"\n{'='*60}")
        print(f"TEST CASE {i}: {review}")
        print('='*60)
        result = pipe.analyze(review)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"Memory cleanup after test {i}...")
        gc.collect()