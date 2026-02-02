import os
import sys
import torch
import json
import gc
import logging
import re
import time
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Proje yollarını bağla
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# --- IMPORTLAR ---
from src.utils.llm_parser import robust_parse_llm_output
# YENİ: Eğittiğimiz Ensemble Predictor'ı çağırıyoruz
from src.inference.ensemble_predictor import EnsembleRatingPredictor 

# --- CONFIG ---
MODEL_PATH_LLM = os.path.join(project_root, "models/base/qwen2.5-7b")
RATING_MODEL_DIR = os.path.join(project_root, "models/rating_production")
CONFIG_PATH = os.path.join(project_root, "configs/ensemble_config.yaml")

# --- LOGGER SETUP ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("ReviewMindPipeline")


class ReviewMindPipeline:
    def __init__(self):
        # ============================================================
        # 1. BELLEK TEMİZLİĞİ
        # ============================================================
        logger.info("🧹 Performing memory cleanup...")
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        if torch.backends.mps.is_available(): torch.mps.empty_cache()

        logger.info("🏗️  Initializing ReviewMind Pipeline v7.4 (MPS Fix)...")

        try:
            # ============================================================
            # 2. LLM YÜKLEME (ASPECT EXTRACTION)
            # ============================================================
            logger.info("🧠 Loading LLM (Qwen) for Aspect Extraction...")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                MODEL_PATH_LLM, 
                trust_remote_code=True, 
                use_fast=True
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = 'left'
            
            # Cihaz Seçimi
            if torch.backends.mps.is_available():
                self.device = "mps"
                logger.info("🍎 Using Apple Silicon MPS (FP16 Mode)")
                self.llm = AutoModelForCausalLM.from_pretrained(
                    MODEL_PATH_LLM,
                    device_map={"": self.device},
                    torch_dtype=torch.float16, # Eğer hata devam ederse burayı torch.float32 yap
                    low_cpu_mem_usage=True,
                    trust_remote_code=True,
                    use_cache=True
                ).eval()
            
            elif torch.cuda.is_available():
                self.device = "cuda"
                logger.info("🚀 Using NVIDIA CUDA")
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4"
                )
                self.llm = AutoModelForCausalLM.from_pretrained(
                    MODEL_PATH_LLM,
                    quantization_config=quantization_config,
                    device_map="auto",
                    trust_remote_code=True
                ).eval()
            
            else:
                self.device = "cpu"
                logger.warning("💻 Using CPU (Slow Mode)")
                self.llm = AutoModelForCausalLM.from_pretrained(
                    MODEL_PATH_LLM,
                    device_map=self.device,
                    trust_remote_code=True
                ).eval()

            # ============================================================
            # 3. ENSEMBLE PREDICTOR YÜKLEME (RATING PREDICTION)
            # ============================================================
            logger.info("📊 Loading Ensemble Rating Predictor (XGB+Cat+LGB)...")
            
            self.rating_predictor = EnsembleRatingPredictor(
                model_dir=RATING_MODEL_DIR,
                config_path=CONFIG_PATH
            )
            
            logger.info("✅ Pipeline Ready.")

        except Exception as e:
            logger.critical(f"❌ Initialization Failed: {e}")
            raise e

    def analyze(self, text: str):
        # Input Sınırlama (MPS hafızası şişmesin diye)
        if len(text) > 2000:
            logger.warning(f"⚠️ Input too long ({len(text)} chars). Truncating...")
            text = text[:2000]

        start_time = time.time()

        # ============================================================
        # ADIM 1: LLM ile Aspect Çıkarma
        # ============================================================
        prompt = f"""<|im_start|>system
You are ReviewMind. Extract aspect-sentiment pairs (positive/neutral/negative).
Return JSON array.
Input: "Screen is great but battery terrible."
Output: [{{"aspect": "screen", "sentiment": "positive"}}, {{"aspect": "battery", "sentiment": "negative"}}]
<|im_end|>
<|im_start|>user
{text}<|im_end|>
<|im_start|>assistant
["""

        # --- DÜZELTME BAŞLANGICI ---
        # 1. Tokenizer'dan çıktıyı al
        inputs = self.tokenizer(prompt, return_tensors="pt")
        
        # 2. Sadece gerekli olanları Cihaza (MPS/CUDA) taşı
        input_ids = inputs["input_ids"].to(self.llm.device)
        attention_mask = inputs["attention_mask"].to(self.llm.device)

        with torch.no_grad():
            # 3. Modele **inputs YERİNE sadece ihtiyacı olanı veriyoruz
            out = self.llm.generate(
                input_ids=input_ids,           # <-- DÜZELTME
                attention_mask=attention_mask, # <-- DÜZELTME
                max_new_tokens=128,
                do_sample=False,               # Greedy (Deterministik)
                # temperature parametresini sildik çünkü do_sample=False iken geçersizdir.
                pad_token_id=self.tokenizer.eos_token_id,
                stop_strings=["<|im_end|>"],
                tokenizer=self.tokenizer
            )
        # --- DÜZELTME BİTİŞİ ---

        # Cevabı parse et (Prompt kısmını atarak)
        raw_output = self.tokenizer.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True).strip()
        
        # --- BURADAN SONRASI AYNI ---
        
        # JSON Temizleme ve Parse Etme
        try:
            if not raw_output.startswith("["): raw_output = "[" + raw_output
            if "]" not in raw_output: raw_output += "]"
            
            import re
            clean_json = re.sub(r',\s*]', ']', raw_output)
            clean_json = re.sub(r',\s*}', '}', clean_json)
            
            aspects = json.loads(clean_json)
            parsing_method = "json"
        except:
            try:
                aspects = robust_parse_llm_output(raw_output)
                parsing_method = "regex"
            except:
                aspects = []
                parsing_method = "failed"

        # Aspect Doğrulama
        valid_aspects = []
        if isinstance(aspects, list):
            for item in aspects:
                if isinstance(item, dict) and "aspect" in item:
                    sent = str(item.get("sentiment", "neutral")).lower()
                    if "pos" in sent: sent = "positive"
                    elif "neg" in sent: sent = "negative"
                    else: sent = "neutral"
                    
                    valid_aspects.append({
                        "aspect": str(item["aspect"]),
                        "sentiment": sent
                    })
        
        # ============================================================
        # ADIM 2: Ensemble Model ile Puanlama
        # ============================================================
        try:
            item = {"text": text, "aspects": valid_aspects}
            rating = self.rating_predictor.predict_single(item)
            
        except Exception as e:
            logger.error(f"❌ Prediction Error: {e}")
            rating = 3.0 # Fallback

        latency = time.time() - start_time
        
        # Temizlik
        del input_ids, attention_mask, out
        gc.collect()
        if torch.backends.mps.is_available(): torch.mps.empty_cache()

        logger.info(f"✅ Analyzed: Rating {rating} | Aspects {len(valid_aspects)}")

        return {
            "aspects": valid_aspects,
            "rating": rating,
            "parsing_method": parsing_method,
            "latency_seconds": latency,
            "method": "Qwen-7B + Ensemble"
        } 

if __name__ == "__main__":
    pipe = ReviewMindPipeline()
    
    test_cases = [
        "I absolutely love the camera resolution, but the battery drains too fast."
    ]
    
    for text in test_cases:
        print(f"\nTEST: {text}")
        res = pipe.analyze(text)
        print(json.dumps(res, indent=2))