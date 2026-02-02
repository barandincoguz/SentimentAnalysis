import pandas as pd
import numpy as np
import logging
from tqdm import tqdm
from src.model.feature_extractors import ProductionFeatureExtractor

# Sentence Transformers kontrolü (Eğer yüklü değilse script patlamasın, uyarısın)
try:
    from sentence_transformers import SentenceTransformer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

class EnsembleDataLoader:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        # Senin mevcut güçlü extractor'ın
        self.extractor = ProductionFeatureExtractor(config)
        self.embedding_model = None

    def _generate_embeddings(self, texts):
        """
        Dosyada embedding sütunu yoksa, anlık olarak üretir.
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "❌ Verisetinde 'embedding' sütunu yok ve 'sentence-transformers' kütüphanesi bulunamadı.\n"
                "Lütfen şunu yükleyin: pip install sentence-transformers"
            )
        
        self.logger.info("⚠️ Embeddings column missing. Generating embeddings on-the-fly...")
        self.logger.info("⬇️ Loading Embedding Model (all-MiniLM-L6-v2)...")
        
        if self.embedding_model is None:
            # CPU/GPU otomatik seçer, hafif ve hızlı model
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            
        embeddings = self.embedding_model.encode(
            texts, 
            show_progress_bar=True, 
            convert_to_numpy=True,
            batch_size=32
        )
        return embeddings

    def load_train_data(self, verbose=True):
        """
        Train verisini yükler. 
        1. Embeddings (Dosyadan veya Anlık Üretim)
        2. Production Features (Senin Extractor'ın)
        Bunları birleştirip döndürür.
        """
        path = self.config.data.train_json_path
        if verbose: self.logger.info(f"Loading data from {path}...")
        
        try:
            # 1. JSON Verisini Oku
            df = pd.read_json(path)
            
            # 2. Embedding Sütunu Kontrolü
            # Dosyada bu isimlerden biri var mı?
            possible_cols = ['embedding', 'embeddings', 'vector', 'vectors', 'bert_embedding']
            emb_col = next((c for c in possible_cols if c in df.columns), None)

            if emb_col:
                if verbose: self.logger.info(f"✅ Found pre-computed embeddings: '{emb_col}'")
                embeddings = np.stack(df[emb_col].values)
            else:
                # EĞER YOKSA -> O AN ÜRET
                if verbose: self.logger.info("⚡ Pre-computed embeddings not found. Generating now...")
                texts = df['text'].fillna("").tolist()
                embeddings = self._generate_embeddings(texts)

            # Sütun isimleri (emb_0, emb_1...)
            embedding_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
            X_embeddings = pd.DataFrame(embeddings, columns=embedding_cols)
            
            # 3. 🔥 SENİN GELİŞMİŞ FEATURE EXTRACTOR'IN
            if verbose: self.logger.info("⚡ Injecting Advanced Production Features...")
            
            extracted_features = []
            iterator = df.iterrows()
            if verbose:
                iterator = tqdm(iterator, total=len(df), desc="Extracting Features")

            for _, row in iterator:
                item = {
                    'text': row.get('text', ''),
                    'aspects': row.get('aspects', [])
                }
                # ProductionFeatureExtractor kullanımı
                feats = self.extractor.extract_features(item)
                extracted_features.append(feats)
            
            X_features = pd.DataFrame(extracted_features)
            
            # 4. Birleştirme (Embeddings + Features)
            X = pd.concat([X_embeddings, X_features], axis=1)
            
            if verbose:
                self.logger.info(f"✅ Data Ready. Dimensions: {X.shape}")

            y = df['rating'].values
            
            return X, y, None

        except Exception as e:
            self.logger.error(f"Data loading failed: {e}")
            raise e

    def load_val_data(self, verbose=True):
        """Load validation data using the same logic as train."""
        original_path = self.config.data.train_json_path
        self.config.data.train_json_path = self.config.data.val_json_path
        try:
            X, y, raw = self.load_train_data(verbose=verbose)
        finally:
            self.config.data.train_json_path = original_path
        return X, y, raw

    def load_test_data(self, verbose=True):
        """Load test data using the same logic as train."""
        original_path = self.config.data.train_json_path
        self.config.data.train_json_path = self.config.data.test_json_path
        try:
            X, y, raw = self.load_train_data(verbose=verbose)
        finally:
            self.config.data.train_json_path = original_path
        return X, y, raw