import re
import json
import ast


def robust_parse_llm_output(raw_output: str):
    """
    LLM çıktısını 4 aşamalı bir filtreleme ile analiz eder:
    1. Aşama: Temiz JSON Yakalama (Markdown temizliği vb.)
    2. Aşama: Bozuk JSON Onarımı (Eksik virgül, tırnak vb.)
    3. Aşama: Pattern Scavenging (JSON yoksa metinden yapı kazıma)
    4. Aşama: Enhanced Fallback (Güçlü regex pattern matching)
    """
    if not raw_output:
        return []
    
    # ENHANCED: Aggressive preprocessing
    raw_output = raw_output.strip()
    # Remove common LLM artifacts
    raw_output = re.sub(r'(Here\s+are|Here\s+is|The\s+analysis)', '', raw_output, flags=re.IGNORECASE)
    raw_output = re.sub(r'(Based\s+on|According\s+to)', '', raw_output, flags=re.IGNORECASE)

    # --- AŞAMA 1: ÖN TEMİZLİK ---
    # Markdown kod bloklarını temizle (```json ... ```)
    clean_text = re.sub(r'```(?:json)?', '', raw_output).replace('```', '').strip()

    # Python tarzı bool/none değerlerini JSON'a çevir
    clean_text = clean_text.replace("None", "null").replace("True", "true").replace("False", "false")

    # Tek tırnakları çift tırnağa çevir (Bazen metin içinde apostrof olabilir, dikkatli olmalıyız)
    # Bu yüzden sadece JSON yapısına benzeyen yerlerdeki tırnakları değiştirmeye çalışacağız
    # Ancak basitlik için önce global replace deneyelim, parse hatası olursa pattern matching'e düşeriz.
    json_candidate = clean_text.replace("'", '"')

    # --- AŞAMA 2: JSON BLOK ARAMA & ONARMA ---
    # En dıştaki köşeli parantezi bul [...]
    match = re.search(r'\[.*\]', json_candidate, re.DOTALL)
    if match:
        potential_json = match.group(0)
        try:
            return _validate_and_normalize(json.loads(potential_json))
        except json.JSONDecodeError:
            # JSON bozuk, cerrahi müdahale deneyelim
            try:
                # ast.literal_eval bazen bozuk JSON'larda json.loads'tan daha esnektir
                # (Özellikle tek tırnaklı Python listelerinde)
                repaired = ast.literal_eval(clean_text[match.start():match.end()])
                return _validate_and_normalize(repaired)
            except:
                pass  # Hâlâ olmadı, Aşama 3'e geç

    # --- AŞAMA 3: PATTERN SCAVENGING (KAZIMA) ---
    # JSON iflas ettiyse, metin içindeki kalıpları regex ile avlayalım.
    extracted_aspects = []

    # Kalıp A: {"aspect": "screen", "sentiment": "positive"} (Virgül eksik vb.)
    # Süslü parantez içlerini tek tek yakala
    dict_matches = re.findall(r'\{.*?\}', clean_text, re.DOTALL)
    for d_str in dict_matches:
        try:
            # Hatalı tırnakları ve anahtarları düzeltmeye çalış
            d_fixed = d_str.replace("'", '"')
            # Anahtarları zorla tırnak içine al (aspect: "bad" -> "aspect": "bad")
            d_fixed = re.sub(r'([a-zA-Z0-9_]+):', r'"\1":', d_fixed)

            obj = json.loads(d_fixed)
            normalized = _normalize_single_dict(obj)
            if normalized: extracted_aspects.append(normalized)
        except:
            pass

    if extracted_aspects:
        return extracted_aspects

    # --- AŞAMA 4: ENHANCED FALLBACK PATTERNS ---
    # Kalıp B: Doğal Dil "Aspect: Screen, Sentiment: Positive"
    text_pattern = re.findall(r'aspect:?\s*(.*?)[,;]\s*sentiment:?\s*(positive|negative|neutral)', clean_text,
                              re.IGNORECASE)
    for aspect, sentiment in text_pattern:
        extracted_aspects.append({
            "aspect": aspect.strip().strip('"').strip("'"),
            "sentiment": sentiment.lower().strip()
        })
    
    # Kalıp C: Simple colon patterns "screen: positive, battery: negative"
    if not extracted_aspects:
        colon_pattern = re.findall(r'([a-zA-Z\s]+):\s*(positive|negative|neutral)', clean_text, re.IGNORECASE)
        for aspect, sentiment in colon_pattern:
            if len(aspect.strip()) > 1:  # Avoid single chars
                extracted_aspects.append({
                    "aspect": aspect.strip(),
                    "sentiment": sentiment.lower().strip()
                })
    
    # Kalıp D: Bullet-like patterns "- screen positive" 
    if not extracted_aspects:
        bullet_pattern = re.findall(r'[-*•]\s*([a-zA-Z\s]+)\s+(positive|negative|neutral)', clean_text, re.IGNORECASE)
        for aspect, sentiment in bullet_pattern:
            extracted_aspects.append({
                "aspect": aspect.strip(),
                "sentiment": sentiment.lower().strip()
            })

    return extracted_aspects


def _validate_and_normalize(data):
    """Liste içindeki verileri standart formata sokar."""
    if isinstance(data, dict):
        data = data.get("aspects", [data])

    if not isinstance(data, list):
        return []

    cleaned = []
    for item in data:
        normalized = _normalize_single_dict(item)
        if normalized:
            cleaned.append(normalized)
    return cleaned


def _normalize_single_dict(d):
    """Tek bir sözlüğü standartlaştırır."""
    if not isinstance(d, dict):
        # ["screen", "positive"] formatı kontrolü
        if isinstance(d, (list, tuple)) and len(d) >= 2:
            return {"aspect": str(d[0]), "sentiment": str(d[1]).lower()}
        return None

    # Alias Mapping (Farklı isimlendirmeleri yakala)
    aspect_keys = ['aspect', 'term', 'feature', 'entity', 'topic', 'asp']
    sentiment_keys = ['sentiment', 'polarity', 'score', 'opinion', 'sent']

    found_aspect = None
    found_sentiment = "neutral"

    # Anahtarları tara
    for k, v in d.items():
        k_lower = str(k).lower()
        if k_lower in aspect_keys:
            found_aspect = str(v)
        if k_lower in sentiment_keys:
            found_sentiment = str(v).lower()

    # Sentiment Normalizasyonu
    if 'pos' in found_sentiment:
        found_sentiment = 'positive'
    elif 'neg' in found_sentiment:
        found_sentiment = 'negative'
    elif 'neu' in found_sentiment:
        found_sentiment = 'neutral'

    if found_aspect:
        return {"aspect": found_aspect, "sentiment": found_sentiment}
    return None