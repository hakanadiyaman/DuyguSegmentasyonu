import pandas as pd

print("🔄 Veri seti küçültülüyor...")
print("=" * 50)

# Veriyi yükle
df = pd.read_csv('/Users/hakanadiyaman/PycharmProjects/DuyguSegmentasyonu/Reviews.csv')
print(f"✅ Veri yüklendi!")
print(f"📊 Toplam satır sayısı: {len(df):,}")
print(f"💾 Dosya boyutu: ~120 MB")

# Kaç satır almak istiyorsunuz?
sample_size = 15000  # Bu sayıyı değiştirebilirsiniz (5000, 10000, 20000 vb.)

print(f"\n🎯 {sample_size:,} satır örnek alınıyor...")

# Rastgele örnek al (her sınıftan dengeli almak için)
df_sample = df.sample(n=sample_size, random_state=42)

# Küçültülmüş veriyi kaydet
output_file = 'data/amazon_reviews_small.csv'
df_sample.to_csv(output_file, index=False)

print(f"✅ Yeni dosya kaydedildi: {output_file}")
print(f"📊 Yeni satır sayısı: {len(df_sample):,}")

# Dosya boyutunu kontrol et
import os
file_size = os.path.getsize(output_file) / (1024 * 1024)  # MB cinsinden
print(f"💾 Yeni dosya boyutu: {file_size:.2f} MB")

print("\n" + "=" * 50)
print("🎉 İşlem tamamlandı!")
print(f"👉 Artık '{output_file}' dosyasını kullanabilirsiniz")




