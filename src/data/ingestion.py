import pandas as pd
import xml.etree.ElementTree as ET
import os
import glob
from pathlib import Path

class DataIngestion:
    def __init__(self, data_dir=None):
        if data_dir is None:
            # script dosyasına göre path
            self.data_dir = Path(__file__).parent.parent.parent / "data" / "raw"
        else:
            self.data_dir = Path(data_dir)

    def load_semeval_xml(self, filename):
        """
        SemEval 2014 XML dosyasını okur.
        Dönüş Formatı: {'text': str, 'gold_aspects': list, 'rating': None, 'source': 'semeval'}
        """
        filepath = os.path.join(self.data_dir, filename)
        if not os.path.exists(filepath):
            print(f"⚠️ Dosya bulunamadı: {filepath}")
            return []

        print(f"📂 SemEval işleniyor: {filename}...")
        try:
            tree = ET.parse(filepath)
            root = tree.getroot()
        except Exception as e:
            print(f"❌ XML Hatası ({filename}): {e}")
            return []

        samples = []

        # XML Yapısı: <sentence> -> <text>... <aspectTerms> -> <aspectTerm>...
        for sentence in root.findall('sentence'):
            text_node = sentence.find('text')
            if text_node is None: continue
            text = text_node.text

            aspects = []
            aspect_terms = sentence.find('aspectTerms')
            if aspect_terms is not None:
                for at in aspect_terms.findall('aspectTerm'):
                    aspects.append({
                        'aspect': at.get('term'),  # "term" attribute'u aspect ismidir
                        'sentiment': at.get('polarity')  # positive, negative, neutral
                    })

            # Aspect'i olan verileri alıyoruz
            if aspects:
                samples.append({
                    "text": text,
                    "gold_aspects": aspects,  # VAR
                    "rating": None,  # YOK (Teacher Model dolduracak)
                    "source": "semeval"
                })

        print(f"✅ {len(samples)} örnek yüklendi.")
        return samples

    def load_amazon_csv(self, filename, limit=5000):
        """
        Amazon Polarity CSV dosyasını okur.
        Mapping: Class 1 -> 1.0 Rating, Class 2 -> 5.0 Rating
        Dönüş Formatı: {'text': str, 'gold_aspects': None, 'rating': float, 'source': 'amazon'}
        """
        filepath = os.path.join(self.data_dir, filename)
        if not os.path.exists(filepath):
            print(f"⚠️ Dosya bulunamadı: {filepath}")
            return []

        print(f"📂 Amazon işleniyor: {filename} (Limit: {limit})...")

        try:
            # Amazon Polarity Dataset formatı: "polarity", "title", "review_text"
            df = pd.read_csv(filepath, names=['polarity', 'title', 'text'], header=None, nrows=limit)
        except Exception as e:
            print(f"❌ CSV Hatası: {e}")
            return []

        samples = []
        for _, row in df.iterrows():
            # Title ve Text birleştiriliyor
            title = str(row['title']) if pd.notna(row['title']) else ""
            text = str(row['text']) if pd.notna(row['text']) else ""
            full_text = f"{title}: {text}".strip()

            # Rating Mapping (Heuristic)
            # 1 -> 1.0, 2 -> 5.0
            rating = 1.0 if row['polarity'] == 1 else 5.0

            samples.append({
                "text": full_text,
                "gold_aspects": None,  # YOK (Teacher Model dolduracak)
                "rating": rating,  # VAR
                "source": "amazon"
            })

        print(f"✅ {len(samples)} örnek yüklendi.")
        return samples


# Test Bloğu (Script doğrudan çalıştırılırsa burası çalışır)
if __name__ == "__main__":
    ingestor = DataIngestion()

    # 1. SemEval Dosyaları (Sendeki isimlerle)
    semeval_laptops = ingestor.load_semeval_xml("Laptop_Train_v2.xml")
    semeval_restaurants = ingestor.load_semeval_xml("Restaurants_Train_v2.xml")

    # 2. Amazon Dosyası (Sendeki isimle)
    amazon_data = ingestor.load_amazon_csv("train.csv", limit=2000)

    total_len = len(semeval_laptops) + len(semeval_restaurants) + len(amazon_data)
    print(f"\n--- SONUÇ ---")
    print(f"Toplam Veri Sayısı: {total_len}")

    if semeval_laptops:
        print(f"\n[Örnek SemEval]: {semeval_laptops[0]}")
    if amazon_data:
        print(f"\n[Örnek Amazon]: {amazon_data[0]}")