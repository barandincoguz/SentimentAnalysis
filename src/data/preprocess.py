import json
import random
import sys
from pathlib import Path

# --- PATH AYARLARI ---
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

# Dizinler
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
INPUT_FILE = PROCESSED_DIR / "train_labeled.json"


def save_split(data, filename):
    filepath = SPLITS_DIR / filename
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"   💾 {filename:<12} : {len(data)} örnek")


def main():
    print(f"✂️  Veri Seti Bölünüyor (Strateji: 80/10/10)...")

    if not INPUT_FILE.exists():
        print(f"❌ HATA: {INPUT_FILE} bulunamadı.")
        return

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 1. Veri Temizliği (Aynı yorumun kopyalarını temizle)
    unique_data = {item['text']: item for item in data}.values()
    data = list(unique_data)
    total_count = len(data)
    print(f"📊 Toplam Veri: {total_count}")

    # 2. Kaynaklara Göre Ayır (Stratified Split)
    amazon_pool = [d for d in data if d.get('source') == 'amazon']
    semeval_pool = [d for d in data if d.get('source') == 'semeval']

    print(f"   - Amazon: {len(amazon_pool)}")
    print(f"   - SemEval: {len(semeval_pool)}")

    # 3. Bölme Fonksiyonu
    def split_list(dataset, train_ratio=0.8, val_ratio=0.1):
        random.seed(42)  # Sabit seed (Her çalıştırmada aynı sonucu verir)
        random.shuffle(dataset)

        n = len(dataset)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        return dataset[:train_end], dataset[train_end:val_end], dataset[val_end:]

    # Her iki kaynağı da kendi içinde bölüyoruz
    amz_train, amz_val, amz_test = split_list(amazon_pool)
    sem_train, sem_val, sem_test = split_list(semeval_pool)

    # 4. Parçaları Birleştir
    # Train setinde Amazon ve SemEval karışık olacak
    train_set = amz_train + sem_train
    val_set = amz_val + sem_val
    test_set = amz_test + sem_test

    # Son bir karıştırma (Data loader için iyi olur)
    random.shuffle(train_set)
    random.shuffle(val_set)
    random.shuffle(test_set)

    # 5. Kaydet
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    print("\n📦 Dosyalar oluşturuluyor...")

    save_split(train_set, "train.json")
    save_split(val_set, "val.json")
    save_split(test_set, "test.json")

    print("\n✅ İŞLEM TAMAMLANDI!")
    print(f"   Train Seti: {len(train_set)} (%{len(train_set) / total_count * 100:.1f})")
    print(f"   Val Seti:   {len(val_set)}   (%{len(val_set) / total_count * 100:.1f})")
    print(f"   Test Seti:  {len(test_set)}  (%{len(test_set) / total_count * 100:.1f})")


if __name__ == "__main__":
    main()