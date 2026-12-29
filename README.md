# Allomaze — YZO 205 dönem sonu projesi

Allomaze, Türkçe bir sohbet uygulamasıdır. Model: `merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF`, `Q4_K_M` (5,53 GB). TÜBİTAK BİLGEM'in Bilge-9B-base modeli üzerine geliştirilmiş topluluk sürümüdür.

**Built with Bilge — https://bilge.gov.tr/license**

- [Model kartı](https://huggingface.co/merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF)
- [Model lisansı](https://huggingface.co/merterbak/Kivilcim-Bilge-9B-Instruct-TR-GGUF/blob/1640ee34fe7b5d24559142f9bcd945186270bce5/LICENSE) ve bildirimleri model imajında `/models/licenses/` dizininde bulunur.

## Mimari

Tarayıcı (HTTP 80 / HTTPS 443) → Apache → Streamlit (8501) → llama.cpp model sunucusu (8080).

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

Allomaze, llama.cpp sohbet şablonunu ve modelin token sayacını kullanarak son soruyu korur, eski konuşma turlarını sunucunun `/props` üzerinden bildirdiği gerçek bağlam kapasitesi içinde tutar. Yanıt tokenları ve 64 token güvenlik payı ayrılır; sabit geçmiş veya soru karakter sınırı uygulanmaz. Düşük sıcaklık ve DRY tekrar kontrolü gereksiz üretimi azaltır. Modelin yanıtları kesin doğruluk garantisi taşımaz. Sekiz basamağa kadar basit aritmetik ifadeleri güvenli yerel hesaplayıcıyla sonuçlandırır; bu durumda A* araması ve Bilge çağrısı yapılmaz.

## Bonus özellikleri

1. Whisper Small Q5, ses kaydının Türkçe veya İngilizce olduğunu belirler. Türkçe kayıtlar Bitig Large 1.0 Q8, İngilizce kayıtlar Whisper Small Q5 ile yerel olarak yazıya çevrilir. Her süreç tamamlanınca model belleği serbest kalır.
2. **Sesli oku** düğmesiyle, yanıtın Türkçe veya İngilizce dilinde VoxCPM2'nin Q8_0 GGUF ve BF16 akustik ağırlıklarını CPU'da kullanır. Her istek ayrı llama-tts sürecinde çalışır. VoxCPM2’nin aynı Q8/BF16 ağırlıklarını kullanarak 10 yerine 7 diffusion adımı ve giriş uzunluğuna göre bağlam kapasitesi uygulanır. Derleme sabit b13368 kaynak kodundan yalnız mtmd modülünü yeniler. 2 vCPU'da üretim süresi uzun olabilir. Ağırlıklar disk üzerinde kalır ve ses tanıma, ses sentezi ve Bilge üretimi arasında kilit ile eşzamanlı yüksek bellek kullanımı sınırlandırılır.
3. Mikrofon HTTPS veya localhost üzerinden çalışır. HTTP üzerinden yüklenen ses dosyaları kullanılabilir.

## Canlı gösterim ve rapor

- 30 Aralık 2026 Çarşamba ders saatinde güncel EC2 IPv4 adresi, GitHub kaynak kodu ve Docker Hub model deposu hazır olmalı.
- Öğretim elemanının tarayıcısında port yazmadan sohbet açılmalı ve en az iki soru cevaplanabilmeli.
- Raporun tek sayfalık orijinal ekine isim, öğrenci numarası, güncel IP, kullanılan model, Docker Hub deposu, bonus özellikler ve yapım özetini yaz. Adres çubuğu görünecek biçimde iki soru-cevap içeren gerçek ekran görüntüsü ekle. Çıktıyı imzala.
- AWS sunucusunda çalışmadığın zaman `Stop instance` kullan. Demo sonrasında öğretim elemanından onay alıp ücret doğurabilecek kaynakları temizle.

## Komutlar hakkında

`docker compose build`: Docker imajlarını hazırlar. `docker compose push model`: model imajını Docker Hub'a yükler. `docker compose pull model`: yayınlanan imajı EC2'ye indirir. `docker compose up -d`: servisleri arka planda başlatır. Apache, reverse proxy aracılığıyla 80 numaralı porttan Streamlit'e yönlendirir.


## Multi-Route + A* RAG

`build_index.py` Hugging Face [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) veri setinin `20231101.tr` bölümünü `streaming=True` ile okur. Başlık ve ilk 300 karakterdeki anahtar kelimeler makaleleri coğrafya, tarih ve bilim tablolarına yönlendirir. Genel tablo tüm makaleleri kapsar; konu tablolarıyla çoklu üyelik mümkündür. Her FTS5 satırı başlık ve ilk 1500 karakterden oluşturulur, 1.000 makalede bir batch commit yapılır. Veri setinin lisansı [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) ve GFDL olarak veri seti kartında belirtilmiştir. Vikipedi yazarlarına atıf gerekir.

`rag.py` soruya göre en fazla iki FTS5 tablosu seçer. Anahtar kelime eşleşmesi yoksa genel tablo kullanılır. SQLite BM25 skorunu pozitif maliyete çevirir, başlıktaki adaşlık/belirsizlik, sorgu kapsamı ve kategori uyumuna göre cezalar ekler. A* araması `heapq` öncelik kuyruğunda f=g+h alt sınırını kullanır. g BM25 maliyetidir, h başlık/adaşlık cezasıdır; kapsama ve kategori cezaları aday genişletildiğinde hesaplanır. İki benzersiz nihai aday çıkarıldığında arama durur. SQLite rank sütunu BM25 sıralamasını LIMIT ile verimli kullanır. Yer adlarında tam ifade eşleştirmesi, yanlış adaşlıkları azaltır. Sonuç rotalar, makale başlıkları, milisaniye cinsinden süre ve temiz metinleri içerir. `extra_docs/*.md` dosyaları aynı dört FTS5 tablosuna eklenir, indeks satırları ayrı bir `extra_records` metadata tablosunda işaretlenir ve A* sıralamasında öncelik alır. Dosya ekleme, güncelleme ve silme içeriğin özeti değiştiğinde uygulama tarafından otomatik olarak eşitlenir. İsteğe bağlı elle eşitleme: `python build_index.py --extras-only --output data/allomaze_wiki.db`. İlk `# Başlık` satırı başlık, devamındaki ilk 1500 karakter metindir. Streamlit her cevabın altında rota izini gösterir. Bilge'ye bağlam bütçesine göre en fazla iki kısa alıntı verilir.

### Veri ve ses modellerini hazırlama

```sh
python -m venv .venv
. .venv/bin/activate
pip install datasets==3.6.0
python build_index.py --output data/allomaze_wiki.db
python prepare_voice_models.py --output voice-models
docker compose build web
docker compose up -d
```

`WIKI_DB_PATH` konteyner içindeki indeks yoludur (varsayılan `/data/allomaze_wiki.db`). `WIKIPEDIA_DATA_DIR` ve `VOICE_DATA_DIR` sunucudaki volume dizinlerini belirler. Ses ağırlıkları salt okunur, veritabanı ek belge eşitlemesi için yazılabilir olarak bağlanır. `extra_docs/` uygulamaya salt okunur bağlanır. İndeks ve ağırlıklar Git veya Docker imajına dahil edilmez. Başlangıçta hazırlanan dosyalar haricinde çalışma zamanı internet gerektirmez.

- [Bitig Large 1.0](https://huggingface.co/turkish-sa-asr/bitig-large-v1.0) · Apache 2.0, Q8 GGML; whisper.cpp v1.9.6. Makine tarafından üretilen transkriptler etiketlenir.
- [Whisper Small GGML](https://huggingface.co/ggerganov/whisper.cpp) · İngilizce konuşma tanıma ve dil belirleme.
- [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) · Apache 2.0; [ggml-org/VoxCPM2-GGUF](https://huggingface.co/ggml-org/VoxCPM2-GGUF), llama.cpp b13368 CPU.

## Yerel dal · White Edition

Bu bölüm yalnızca local/personal-assistant dalına aittir. 8 GB AWS teslimi için main dalını kullan.
Görsel sistem DESIGN.md içinde açıklanmıştır. Streamlit'in web imajını bu dalın kaynaklarından yeniden derle.
Sohbet araması, düzenleme ve yeniden üretme aynı tarayıcı oturumunda çalışır.
Son 20 geçmiş sohbet bellekte tutulur. Düzenleme ve yeniden üretme yeni sürüm açar.
Ses ağırlıklarını başlangıçta önceden okuma kapalıdır.

| Mesaj | İşlem |
| --- | --- |
| 200! veya 200 faktöriyel | Python math.factorial ile tam sonuç (0–10000) |
| hesapla (3,5+2)^2 | Kesirlerle Python aritmetiği |
| grafik sin(x) | Radyan cinsinden fonksiyon |
| x^2 grafiğini çiz | Sabit aralıkta SVG grafiği |
| daire çiz | Doğrudan yerel şekil |
| çiz bir yelkenli | Bilge tarafından önerilen basit şekillerin doğrulanması ve SVG üretimi |

Aritmetikte sayı başına 8 basamak, 128 karakter, tam sayı üslerinde ±32 ve ara sonuçlarda
4096 bit sınırı vardır. Faktöriyel içeren ifadelerde ara sonuç sınırı 120.000 bittir. Üs alma için 4096 bit sınırı korunur. 512 karakteri aşan sonuçlarda sohbet yalnızca önizlemeyi içerir. Tam değer oturum boyunca TXT olarak indirilebilir. Grafikler x için ±10, y için ±12 aralığında örneklenir.
Çarpma işaretini açıkça yaz. sin, cos, log, exp, sqrt, abs ve pi kullanılabilir.
Grafik örneklemesi çok hızlı değişimleri ve süreksizlikleri kaçırabilir.
Python serbest kod çalıştırmaz. Şematik çizimlerin doğruluğu modelin önerdiği koordinatlara bağlıdır.
Teknik paneldeki sistem belleği Linux /proc/meminfo verisidir, tek başına model tüketimini göstermez.

### Saat ve bellek göstergeleri

Saat ve tarih tarayıcıdaki cihazdan alınır. Saat bilgisini sunucuya gönderen bir zamanlayıcı yoktur.
Yan menüdeki bağlam, son Bilge isteğinin girdi ve çıktı tokenlarını içerir.
Toplam token, açık sohbetin her turunda Bilge tarafından bildirilen girdi ve çıktı toplamıdır.
Yeniden gönderilen bağlam her istekte sayılır. Kullanımı raporlanmayan kesintiler ve salt Python işlemleri eklenmez.
Yeni sohbet sıfırdan başlar. Düzenleme ve yeniden üretmede önceki sürüm kendi sayacını korur.
Kısa selamlaşmalar ve hâl hatır mesajları doğrudan sohbet modeline gider.
