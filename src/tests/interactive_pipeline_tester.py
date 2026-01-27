import os
import sys
import time
import json
import torch
import gc

# Proje kök dizinini ekle
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.pipeline.run_pipeline import ReviewMindPipeline

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def main():
    clear_screen()
    print("="*60)
    print("🤖 REVIEWMIND INTERACTIVE CONSOLE")
    print("="*60)
    
    # 1. Modelleri Yükle
    print("\n⏳ Modeller yükleniyor (Lütfen bekleyin)...")
    start_load = time.time()
    try:
        pipeline = ReviewMindPipeline()
        load_time = time.time() - start_load
        print(f"✅ Sistem Hazır! (Yükleme süresi: {load_time:.2f}s)")
    except Exception as e:
        print(f"❌ HATA: Modeller yüklenemedi.\n{e}")
        return

    print("\n" + "-"*60)
    print("💡 Çıkmak için 'q' veya 'exit' yazın.")
    print("-"*60)

    # 2. Sonsuz Döngü (Chat Modu)
    while True:
        try:
            user_input = input("\n📝 Yorum Girin: ").strip()
            
            if user_input.lower() in ['q', 'exit', 'quit']:
                print("👋 Güle güle!")
                break
            
            if not user_input:
                continue

            # 3. Analiz ve Metrikler
            print("⚙️  Analiz ediliyor...", end="\r")
            
            start_process = time.time()
            result = pipeline.analyze(user_input)
            end_process = time.time()
            
            latency = end_process - start_process

            # 4. Sonuçları Göster
            print("\n" + "="*40)
            print("📊 ANALİZ RAPORU")
            print("="*40)
            print(f"⭐ Tahmin Edilen Puan: {result['rating']} / 5.0")
            print(f"⏱️  İşlem Süresi (Latency): {latency:.4f} sn")
            print(f"🛡️  Parsing Method: {result['parsing_method']}")
            
            # Opsiyonel: Input truncated uyarısı
            if result.get('input_truncated', False):
                print("⚠️  Girdi çok uzun olduğu için kısaltıldı.")
            
            print("\n🔍 Bulunan Aspectler:")
            if result['aspects']:
                print(json.dumps(result['aspects'], indent=2, ensure_ascii=False))
            else:
                print("   (Hiçbir aspect bulunamadı)")
            
            # Debug: Raw LLM output (opsiyonel)
            # print(f"\n🔧 Raw Output: {result.get('raw_llm_output', 'N/A')}")
            print("="*40)

        except KeyboardInterrupt:
            print("\n👋 İşlem iptal edildi.")
            break
        except Exception as e:
            print(f"\n❌ Bir hata oluştu: {e}")

if __name__ == "__main__":
    # Bellek temizliği ile başla
    gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()
    main()