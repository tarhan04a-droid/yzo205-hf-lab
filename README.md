# Allomaze — YZO 205 dönem sonu projesi

Allomaze, Türkçe bir sohbet uygulamasıdır. Model: `merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF`, `Q4_K_M` (5,53 GB). TÜBİTAK BİLGEM'in Bilge-9B-base modeli üzerine geliştirilmiş topluluk sürümüdür.

**Built with Bilge — https://bilge.gov.tr/license**

- [Model kartı](https://huggingface.co/merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF)
- [Model lisansı](https://huggingface.co/merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF/blob/1640ee34fe7b5d24559142f9bcd945186270bce5/LICENSE) ve bildirimleri model imajında `/models/licenses/` dizininde bulunur.

## Mimari

Tarayıcı (HTTP 80) → Apache → Streamlit (8501) → llama.cpp model sunucusu (8080).

Model dosyası Docker imajının parçasıdır. Streamlit ve model portları yalnızca Docker Compose ağı üzerinden kullanılır. Her konteynerde `restart: unless-stopped` ayarı vardır.

## Yerel kullanım

Docker Engine ve Docker Compose v2 gerekir. Model imajı yaklaşık 6 GB. 16 GiB RAM önerilir, 8 GiB sınıfındaki EC2 için sınırlı bağlam ayarları mevcuttur.

```bash
docker compose build
docker compose up -d
```

Tarayıcıda `http://localhost` adresine git. Yerel port 80 doluysa `HTTP_PORT=8500 docker compose up -d` komutuyla geçici olarak 8500 kullanabilirsin. EC2 tesliminde port 80 kullanılmalıdır.

## Docker Hub

Docker Hub hesabınla terminalden oturum aç. `.env` dosyası Git tarafından dışlanır.

```bash
cp .env.example .env
# .env: MODEL_IMAGE=pollmek12/yzo205-allomaze:1.0
docker login
docker compose build model
docker compose push model
```

`Dockerfile.model` sabit Hugging Face revizyonundan GGUF'yi indirir ve SHA-256 doğrulaması yapar. Hugging Face token'ına gerek yoktur. `token.txt`, PEM ve diğer kimlik bilgileri Git ve Docker build context dışında tutulur.

## AWS EC2 üzerinde yayınlama

Ücretsiz AWS planında kullanılabilen `m7i-flex.large` (2 vCPU, 8 GiB RAM), Ubuntu 24.04 LTS x86_64 ve 40 GiB gp3 EBS hedeflenir. `.env.example` düşük RAM için 16.384 token bağlam, 128 token yanıt ve 2 CPU iş parçacığı kullanır. Q8 KV önbelleği, Flash Attention, repack kapalı ve düşük batch boyutları RAM kullanımını sınırlar. 16.384 token kapasitesinde 738 token giriş ve 7 token yanıt, Whisper base bellekteyken AWS üzerinde 46,4 saniyede tamamlandı; bu ölçüm tam dolu 16K bağlam performansı değildir. Daha güçlü bir sunucuda bağlam ve bellek sınırları artırılabilir. Modelin CPU'daki gerçek yanıt süresi canlı gösterimden önce ölçülmelidir. Bölgenin ücretini, öğrenci kredisi bakiyesini ve izinli sunucu türlerini AWS konsolundan kontrol et.

Security Group: TCP 22 yalnızca kendi IP adresinden, TCP 80 öğretim elemanının erişebileceği kaynaktan. 8080 ve 8501 için dış erişim kuralı ekleme.

Ubuntu'da Docker Engine ve Compose eklentisini [resmî Docker yönergesi](https://docs.docker.com/engine/install/ubuntu/) ile kur. Ardından GitHub'a yüklenen kaynak kodu EC2 üzerinde klonla.

```bash
git clone https://github.com/tarhan04a-droid/yzo205-hf-lab.git
cd yzo205-hf-lab
cp .env.example .env
# .env: MODEL_IMAGE=pollmek12/yzo205-allomaze:1.0
# Gerekiyorsa Docker Hub hesabıyla: docker login
docker compose pull model
docker compose build web apache
docker compose up -d --no-build
docker compose ps
```

Yerel Docker soketine erişimin yoksa model imajını EC2 üzerinde doğrudan derleyip Docker Hub'a yükleyebilirsin. Bu durumda `.env` ayarını yaptıktan sonra yukarıdaki `pull` ve `build web apache` komutları yerine bir kez aşağıdakileri çalıştır:

```bash
docker login
docker compose build model web apache
docker compose push model
docker compose up -d --no-build
```

`http://EC2_PUBLIC_IPV4` ile aç. `docker compose logs -f model` komutunda ilk yüklemeyi takip et. `Ctrl+C` yalnızca günlük takibini kapatır, konteynerler çalışmayı sürdürür. SSH kapandığında sistem `restart: unless-stopped` ile çalışmaya devam eder.

## Bağlam yönetimi ve doğruluk

Allomaze, llama.cpp sohbet şablonunu ve modelin token sayacını kullanarak son soruyu korur, eski konuşma turlarını sunucunun `/props` üzerinden bildirdiği gerçek bağlam kapasitesi içinde tutar. Yanıt tokenları ve 64 token güvenlik payı ayrılır; sabit geçmiş veya soru karakter sınırı uygulanmaz. Düşük sıcaklık ve DRY tekrar kontrolü gereksiz üretimi azaltır. Modelin yanıtları kesin doğruluk garantisi taşımaz.

## Bonus özellikleri

1. Yerel Whisper base, iki dakikaya kadar ses dosyasından Türkçe metin çıkarır. Ses dosyasını yükle, **Sesi yazıya çevir** düğmesine bas, metni inceleyip **Sesli soruyu gönder** ile sohbete gönder. Mikrofon kaydı `localhost` veya HTTPS gerektiğinden düz `http://IP` üzerinden dosya yükleme kullanılabilir.
2. Her model yanıtındaki **Yanıtı sesli oku** düğmesi eSpeak NG ile Türkçe WAV üretir. Ses tanıma ve sesli okuma dış API gerektirmez.

## Canlı gösterim ve rapor

- 30 Aralık 2026 Çarşamba ders saatinde güncel EC2 IPv4 adresi, GitHub kaynak kodu ve Docker Hub model deposu hazır olmalı.
- Öğretim elemanının tarayıcısında port yazmadan sohbet açılmalı ve en az iki soru cevaplanabilmeli.
- Raporun tek sayfalık orijinal ekine isim, öğrenci numarası, güncel IP, kullanılan model, Docker Hub deposu, bonus özellikler ve yapım özetini yaz. Adres çubuğu görünecek biçimde iki soru-cevap içeren gerçek ekran görüntüsü ekle. Çıktıyı imzala.
- AWS sunucusunda çalışmadığın zaman `Stop instance` kullan. Demo sonrasında öğretim elemanından onay alıp ücret doğurabilecek kaynakları temizle.

## Komutlar hakkında

`docker compose build`: Docker imajlarını hazırlar. `docker compose push model`: model imajını Docker Hub'a yükler. `docker compose pull model`: yayınlanan imajı EC2'ye indirir. `docker compose up -d`: servisleri arka planda başlatır. Apache, reverse proxy aracılığıyla 80 numaralı porttan Streamlit'e yönlendirir.


### Yerel bilgi araması (RAG)

Allomaze, `knowledge/` dizinindeki Markdown belgelerini ve oturumda yüklenen UTF-8 TXT/MD dosyalarını BM25 ile arar. En fazla iki ilgili metin parçası, her biri 80 kelimeyle sınırlanarak gerçek model bağlam bütçesine sığdığı ölçüde modele iletilir. Harici arama, API veya ek model gerekmez. Son sorgunun kaynakları yan panelden görülebilir. Yeni kalıcı belgeler `knowledge/` dizinine eklenip web imajı yeniden oluşturulabilir. İlk iki belge resmi kültür ve turizm müdürlüklerinin coğrafya bilgilerine dayanır; kapsam belge koleksiyonuyla sınırlıdır.


#### Genel Türkçe bilgi koleksiyonu

Kaggle: [Turkish Wikipedia in JSON (2023-07-21)](https://www.kaggle.com/datasets/caganatan/turkish-wikipedia-in-json-2023-07-21), caganatan. Kaynak Türkçe Vikipedi ve katkıda bulunan yazarlarıdır. Veri seti CC BY-SA 3.0 lisanslıdır; [lisans metni](https://creativecommons.org/licenses/by-sa/3.0/). Makaleler metin parçalarına ayrılır ve SQLite FTS5 ile yerel olarak aranır. Kaynak başlığı, Vikipedi bağlantısı, arşiv tarihi ve lisansı yan panelin kaynak bölümünde gösterilir.

Arşivi indirip indekslemek için (Python 3, standart kütüphane ve SQLite FTS5 yeterlidir):

```sh
mkdir -p data
curl -fL https://www.kaggle.com/api/v1/datasets/download/caganatan/turkish-wikipedia-in-json-2023-07-21 -o data/wiki.zip
python3 build_wikipedia_index.py data/wiki.zip data/wiki.sqlite
docker compose up -d --build web
```

AWS'de `WIKIPEDIA_DATA_DIR` ortam değişkeniyle indeksin bulunduğu dizin seçilebilir. Veri seti ve büyük indeks Git deposuna eklenmez. Genel bilgi araması HTTP isteği göndermeden çalışır. Sesli soru, sohbet kutusundaki mikrofon düğmesiyle kaydedilip Whisper ile yazıya çevrilir.
