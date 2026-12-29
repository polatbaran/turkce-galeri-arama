# Deneyler ve Sonuçlar

Ölçümler 5–29 Aralık 2026 tarihleri arasında yapılmıştır. Yüzde olarak verilen değerler R@1, R@5, R@10 ve MRR'dir.

**Donanım:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), Intel Core i5-13500H, 16 GB RAM, Windows 11
**Yazılım:** Python 3.12.10, torch 2.11.0, sentence-transformers 6.3.0, transformers 5.26.0, onnxruntime 1.32.0

## 1. Deney düzeni

| Test kümesi | Fotoğraf | Türkçe sorgu | Özellik |
|---|---:|---:|---|
| Flickr8k-Turkish test | 1.000 | 2.000 | Alan içi: ilk eğitim denemeleri aynı veri setinin eğitim bölümünü kullanır |
| Crossmodal-3600 (XM3600) test | 2.600 | 5.225 | Alan dışı: eğitimde ve model seçiminde kullanılmaz |

- **Sorgular** insanlar tarafından yazılmış Türkçe açıklamalardır. Her sorgunun tek bir doğru fotoğrafı vardır.
- **XM3600 bölmesi** görüntü bazında ve sabit tohumla yapılmıştır: 1.000 fotoğraf doğrulama, 2.600 fotoğraf test
  (`ml/xm3600.py`). İlk deneme modeli bu bölme yapılmadan önce 3.600 fotoğrafın tamamında da ölçülmüştür; bu ölçüm
  model seçiminde kullanılmamış, ancak eğitim verisinin genişletilmesi kararına yol açmıştır.
- **Veri sızıntısı denetimi:** Flickr8k test fotoğrafları eğitim ve doğrulama bölümlerinde MD5 özetleriyle aranmış,
  eşleşme bulunmamıştır. XM3600 fotoğrafları ile Flickr8k eğitim fotoğrafları arasında 0,95 ve üzeri kosinüs
  benzerliğine sahip bir çift yoktur.
- **Anlamlılık testi:** eşleştirilmiş bootstrap, görüntü bazında 10.000 yeniden örnekleme, %95 güven aralığı.

## 2. Hazır modellerin karşılaştırılması

Flickr8k-Turkish test, 1.000 fotoğraf. Görüntü modeli bütün satırlarda CLIP ViT-B/32'dir (`ml/eval_retrieval.py`).

| Metin tarafı | Sorgu | R@1 | R@5 | R@10 | MRR |
|---|---|---:|---:|---:|---:|
| Hazır çok dilli model | Türkçe | 25,80 | 52,25 | 62,65 | 38,49 |
| Türkçe→İngilizce çeviri + CLIP | Türkçe | 44,55 | 72,80 | 82,10 | 57,14 |
| Hazır çok dilli model | İngilizce | 48,90 | 76,76 | 85,84 | 61,47 |
| CLIP metin modeli | İngilizce | 53,76 | 80,80 | 88,86 | 65,90 |

Hazır çok dilli model İngilizce sorgularda CLIP metin modeline yaklaşırken Türkçe sorgularda belirgin biçimde geride
kalmaktadır. Bu fark, modelin Türkçe için yeniden eğitilmesinin gerekçesidir. İngilizce ve Türkçe açıklamalar
birbirinin çevirisi olmadığından iki dilin satırları doğrudan karşılaştırılamaz.

## 3. Birinci eğitim turu: Flickr8k

Öğrenci model `clip-ViT-B-32-multilingual-v1`, öğretmen model CLIP ViT-B/32 metin modelidir (`ml/finetune_tr.py`).

- **Öğretmen–öğrenci kaybı:** öğrencinin Türkçe ve İngilizce cümleye verdiği vektörlerin, öğretmenin İngilizce cümleye
  verdiği vektöre kosinüs uzaklığı (30.000 cümle çifti).
- **Kontrastif kayıp:** Türkçe açıklama ile fotoğraf vektörü arasında simetrik InfoNCE, sıcaklık 0,05 (6.000 fotoğraf).
- **Eğitim ayarları:** AdamW, öğrenme oranı 2e-5, ağırlık azaltma 0,01, yığın boyutu 64, tohum 42.

| Eğitim | Doğrulama R@1 | Test R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|---:|
| Eğitimsiz | 27,35 | 25,80 | 52,25 | 62,65 | 38,49 |
| Öğretmen–öğrenci, 10 epoch | 36,90 | 36,30 | 66,05 | 78,05 | 50,25 |
| Kontrastif, 10 epoch | 43,70 | 44,00 | 74,60 | 84,95 | 57,84 |
| İkisi birlikte, 10 epoch | 45,25 | 45,75 | 75,15 | 86,55 | 59,14 |
| **İkisi birlikte, 20 epoch** | **46,10** | 45,50 | 76,05 | 86,95 | 59,27 |

Seçim doğrulama sonucuna göre yapılmıştır. Seçilen model Flickr8k'de çeviri tabanlı yöntemle R@1'de eşdeğerdir
(+0,95 puan, p = 0,49). XM3600'ün tamamında (3.600 fotoğraf) ise R@1 27,65'te kalmış, çeviri tabanlı yöntem 41,44'e
ulaşmıştır. Kazancın büyük bölümü Flickr8k'nin konu ve anlatım biçimine özgüdür.

## 4. İkinci eğitim turu: genişletilmiş cümle derlemi

Konu çeşitliliğini artırmak için MS-COCO ve Conceptual Captions'tan 100.000'er İngilizce açıklama Türkçeye çevrilmiş
(`ml/build_tr_corpus.py`), toplam 230.000 cümle çiftiyle üç model eğitilmiştir. Model seçimi XM3600 doğrulama
bölümünde yapılmıştır.

| Eğitim (10 epoch × 500 adım) | XM3600 doğrulama R@1 | Flickr8k doğrulama R@1 | Süre |
|---|---:|---:|---:|
| **Öğretmen–öğrenci (seçilen)** | **51,39** | 39,00 | 753 s |
| Kontrastif + öğretmen–öğrenci, λ = 1 | 43,82 | 45,60 | 972 s |
| Kontrastif + öğretmen–öğrenci, λ = 3 | 46,41 | 46,20 | 989 s |

Doğrulama galerisi 1.000, test galerisi 2.600 fotoğraf içerdiğinden iki bölümün değerleri birbiriyle karşılaştırılmaz.

### XM3600 test

| Yöntem | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| Hazır çok dilli model | 23,81 | 46,83 | 57,72 | 34,86 |
| Birinci turun modeli | 30,97 | 56,13 | 66,87 | 42,76 |
| Kontrastif + öğretmen–öğrenci, λ = 3 | 33,55 | 59,02 | 69,44 | 45,46 |
| **Seçilen model** | **36,48** | **63,50** | **73,76** | **48,84** |
| Türkçe→İngilizce çeviri + CLIP | 44,88 | 72,46 | 80,67 | 57,29 |
| Seçilen model, İngilizce sorgular | 37,37 | 66,54 | 76,63 | 50,62 |
| CLIP metin modeli, İngilizce sorgular | 43,21 | 70,54 | 80,06 | 55,85 |

| R@1 farkı | Puan [%95 güven aralığı] | p |
|---|---|---|
| Seçilen model − hazır model | +12,67 [+11,48, +13,89] | ≤ 0,0001 |
| Seçilen model − birinci turun modeli | +5,51 [+4,17, +6,88] | ≤ 0,0001 |
| Seçilen model − çeviri tabanlı yöntem | −8,40 [−9,71, −7,06] | ≤ 0,0001 |

### Flickr8k-Turkish test

| Yöntem | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| Birinci turun modeli | 45,50 | 76,05 | 86,95 | 59,27 |
| Kontrastif + öğretmen–öğrenci, λ = 3 | 45,55 | 76,40 | 86,90 | 59,51 |
| Seçilen model | 39,55 | 70,15 | 80,95 | 53,37 |
| Türkçe→İngilizce çeviri + CLIP | 44,55 | 72,80 | 82,10 | 57,14 |

Genişletilmiş derlem alan dışındaki başarıyı artırmış, Flickr8k'deki başarıyı düşürmüştür. Uygulamanın hedefi çeşitli
konularda fotoğraf içeren bir telefon galerisi olduğundan seçimde XM3600 doğrulama sonucu esas alınmıştır.

## 5. ONNX dönüşümü ve int8

Betikler: `ml/export_onnx.py`, `ml/quantize.py`, `ml/verify_parity.py`. Dinamik kuantizasyon uygulanmış, ağırlıklar
kanal başına int8 olarak saklanmıştır.

| Model | float32 | int8 |
|---|---:|---:|
| Metin | 515,6 MiB | 129,4 MiB |
| Görüntü | 335,3 MiB | 91,7 MiB |

| XM3600 test | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| PyTorch | 36,48 | 63,50 | 73,76 | 48,84 |
| ONNX float32 | 36,44 | 63,48 | 73,82 | 48,82 |
| ONNX int8 | 36,10 | 62,24 | 72,92 | 48,31 |

int8 ile PyTorch arasındaki R@1 farkı −0,38 puandır [−1,15, +0,36], p = 0,32. R@5'teki −1,26 (p = 0,001) ve
R@10'daki −0,84 (p = 0,010) puanlık kayıplar anlamlıdır.

## 6. Android uygulaması

Ölçümler Android emülatöründe yapılmıştır (API 36, x86_64, 4 GB RAM). Süreler bilgisayarın işlemcisine aittir ve
telefon başarımını göstermez.

| Ölçüm | Değer |
|---|---:|
| İndeksleme, fotoğraf başına (500 fotoğraf ortalaması) | çözme 7 ms, ön işleme 19 ms, model 16 ms |
| Metin kodlama, sorgu başına (5.225 sorgu ortalaması) | 4,1 ms |
| Telefon APK'si (arm64-v8a) | 280,6 MiB |

XM3600 test fotoğrafları uygulamanın kendisiyle indekslenmiş ve 5.225 sorgu cihaz üzerinde kodlanmıştır
(`OnDeviceRetrievalTest`). R@1 35,81, R@5 62,51, R@10 73,42 ve MRR 48,21 bulunmuştur. Aynı int8 modellerin
bilgisayardaki sonuçlarından farkı bütün ölçütlerde 0,5 puan veya altındadır.

## 7. Benzerlik değerleri

XM3600 test, seçilen model (`ml/similarity_stats.py`).

| Kosinüs benzerliği | Ortalama | %5 | %95 |
|---|---:|---:|---:|
| Sorgunun kendi fotoğrafı | 0,286 | 0,228 | 0,339 |
| Rastgele başka bir fotoğraf | 0,151 | 0,085 | 0,218 |
| İlk sıradaki fotoğraf doğruysa | 0,315 | 0,280 | 0,359 |
| İlk sıradaki fotoğraf yanlışsa | 0,301 | 0,272 | 0,333 |

Uygulamanın gösterdiği 30 sonuç için Recall@30 değeri 86,26'dır.
