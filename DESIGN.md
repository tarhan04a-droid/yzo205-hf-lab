# Allomaze · White Edition

Yerel çalışma alanı, bağımsız Allomaze imzası taşır.
İlk kullanıcı görseli yerleşim, ikinci görsel metal ve ışık referansıdır.
Odak, uzun metin ve matematik okuyabilen orta sütundur.
Kırmızı, eylemleri ve sekiz kollu labirentin kırık yüzlerini bağlar.
Sohbet uzadıkça dekor geri çekilir.

## Kimlik ve malzeme

Allomaze solda kalın sözcük imzası ve açık köşeli labirentle yer alır.
Sağdaki Bilge 9B motoru tanıtır. Q4_K_M ağırlık nicemlemesidir.
Resmî ortaklık, kurum logosu, ekran görüntüsü, sahte sayaç veya pencere düğmesi kullanılmaz.
Bilge lisansı model bilgisinden erişilir. Dağıtımdan önce model ve marka izinleri ayrıca kontrol edilmeli.

| Rol | Açık | Koyu |
| --- | --- | --- |
| Zemin ve çalışma yüzeyi | #F5F2EF / #FFFFFF | #141516 / #202123 |
| Metin ve açıklama | #141516 / #585351 | #FAF7F4 / #CDC6C2 |
| Çizgi | #D9D1CD | #494647 |
| Düğme ve uyarı | #B80010 / #98000D | #B80010 / #FF918C |
| Odak ve vurgu | #98000D / #E60012 | #FF918C / #FF474B |

Krom #B9B7B5, keskin beyaz yansıma ve koyu kızıl gölgeyle kesilir.
Basamaklı bantlar yalnız kenarlarda kullanılır. Cam, neon, mavi, kart matrisi ve sürekli hareket yok.
Sistem sans, başlık 34–62 px / 800 / -0.055em, gövde 16–18 px / 1.6,
etiket 13–14 px, kod sistem monospace. Aralıklar 4, 8, 12, 16, 24, 32, 48 px.

## Düzen ve etkileşim

Streamlit yan menüsünde yeni sohbet, oturum geçmişi ve arama, model, araçlar,
belgeler ve ayarlar bulunur. Teknik ayrıntılar kapalı başlar. Kullanıcı istediğinde
sunucuyu sorgula. Yanıt sürelerini işlem bazında, sistem belleğini kaynak adıyla göster.
Eksik veriyi sıfırla doldurma. Ortada en fazla 820 px metin, altta sabit çok satırlı
giriş, ses, dosya ve yerleşik gönder/durdur. Kullanıcı mesajı tonlu, asistan metni
açık yüzeyde ince vurgu çizgili. Markdown, tablo, formül ve kod korunur.
Kopyalama için kaynak metin açılır. Son soruyu düzenleme ve yeniden üretme önceki
sürümü geçmişte korur. Geçmiş oturumla sınırlıdır. Uzun akışta eski turlar isteğe bağlı açılır.
Dar ekranlarda yan menü kapanabilir. 1100 px altında sağ simge başlığa taşınır.
Klavye odağı 2 px, görünür etiket, en az 4.5:1 normal yazı kontrastı hedeflenir.

## Durumlar ve bütçe

Yeni sohbette sağda büyük parçalı metal yıldız, aktif sohbette daha küçük imza,
uzun okumada kompakt simge kullan. İlk girişte 0.6 s birleşme, sinematikte 1.2 s,
üretimde sınırlı hareket, boşta sabit. Uyarlanabilir mod dar ekranda hareketi kapatır.
Azaltılmış hareket ve işletim sistemi tercihi her zaman öncelikli.
Model beklerken durum yazısı, kesintide kısmi metin ve uyarı, çevrimdışı durumda
yeniden deneme sun. Yerel Python işlemleri model bağlantısından bağımsız kalır.
16 GB RAM / 4 GB VRAM yerel hedef, 8 GB AWS ayrı main dalında kalır.
WebGL, harici yazı tipi, zamanlayıcıyla sunucu sorgusu ve yeni model indirmesi yok.

## Varlık envanteri

| Kaynak | Biçim ve ölçü | Amaç ve hak durumu |
| --- | --- | --- |
| ui/mark.svg | SVG 64×64 | Özgün tek renk simge, favicon ve imza, proje içi |
| ui/metal.svg | SVG 480×480 | Özgün fasetler, iki temada ortak, hareket CSS ile, proje içi |
| ui/theme.css | CSS, akışkan | Özgün ışık bantları, temalar ve nokta dokusu |
| Kullanıcı referansları | PNG 1672×941 ve 710×1536 | Yalnız yönlendirme, dağıtılmaz |

KAAN (860×553) ve KIZILELMA (860×573) kullanıcı PNG fotoğrafları 1 ve 7, ui/aircraft altında yalnız yerel kullanım içindir. Git dışında kalır. Yerel web imajını yayımlama.
Yayın lisansı belirlenmeden özgün dosyalar için üçüncü taraf kullanım izni varsayma.

## Kabul

İzin verildiğinde 390, 1024 ve 1440 px genişliklerde iki temayı, klavye gezinmesini,
azaltılmış hareketi, geçmiş geçişini, akışı durdurmayı, ses ve belge işlemlerini,
Python çizim indirmeyi ve sunucu kesintisini doğrula. Ölçüm öncesi bellek veya hız sözü verme.
