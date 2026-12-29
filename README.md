# Türkçe İstemle Galeride Fotoğraf Arama

Android galerisindeki fotoğrafları Türkçe cümlelerle arayan, tamamen cihaz üzerinde çalışan bir uygulama.
Fotoğraflar bir kez vektöre dönüştürülür; arama sırasında yalnızca sorgu cümlesi kodlanır. Uygulamanın internet izni yoktur.

![Kotlin](https://img.shields.io/badge/Kotlin-Jetpack%20Compose-7F52FF?logo=kotlin&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-int8-005CED?logo=onnx&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-e%C4%9Fitim-EE4C2C?logo=pytorch&logoColor=white)
![Android](https://img.shields.io/badge/Android-10%2B-34A853?logo=android&logoColor=white)

| "denizde tekne" | "masada yemek" | "ormanda yol" |
|:---:|:---:|:---:|
| <img src="docs/images/arama_denizde_tekne.png" width="250" alt="denizde tekne sorgusunun sonuçları"> | <img src="docs/images/arama_masada_yemek.png" width="250" alt="masada yemek sorgusunun sonuçları"> | <img src="docs/images/arama_ormanda_yol.png" width="250" alt="ormanda yol sorgusunun sonuçları"> |

<sub>152 fotoğraflık örnek albüm, Android emülatörü. Fotoğrafların üzerindeki değer kosinüs benzerliğidir. Fotoğraf kaynakları: [docs/gorsel_kaynaklari.md](docs/gorsel_kaynaklari.md)</sub>

**English summary.** An offline Android app that searches the photo gallery with Turkish sentences. Photos are indexed once with
the CLIP ViT-B/32 image encoder; queries are encoded by a multilingual DistilBERT text encoder fine-tuned for Turkish.
Both models run on the device as int8 ONNX. On the Crossmodal-3600 test part (2,600 photos, 5,225 Turkish queries),
Recall@1 rises from 23.81 with the pretrained multilingual model to 36.48 after fine-tuning.

## İçindekiler

- [Yöntem](#yöntem)
- [Sonuçlar](#sonuçlar)
- [Uygulama mimarisi](#uygulama-mimarisi)
- [Kurulum](#kurulum)
- [Doğrulama](#doğrulama)
- [Sınırlılıklar](#sınırlılıklar)
- [Veri setleri ve lisanslar](#veri-setleri-ve-lisanslar)
- [Kaynaklar](#kaynaklar)

## Yöntem

CLIP [1], görüntüleri ve İngilizce metinleri aynı vektör uzayına yerleştirir. Projede CLIP ViT-B/32 görüntü modeli
değiştirilmeden kullanılmış, metin tarafında ise aynı uzaya vektör üreten çok dilli bir model [2, 3] Türkçe için
yeniden eğitilmiştir. Böylece Türkçe sorgu, İngilizceye çevrilmeden doğrudan fotoğraflarla karşılaştırılır.

```mermaid
flowchart LR
  subgraph I["İndeksleme (fotoğraf başına bir kez)"]
    A[Fotoğraf] --> B[Ön işleme<br/>224×224] --> C[CLIP ViT-B/32<br/>görüntü modeli] --> D[(512 boyutlu vektör<br/>Room)]
  end
  subgraph S["Arama"]
    E[Türkçe cümle] --> F[WordPiece<br/>tokenizer] --> G[Türkçe için eğitilen<br/>metin modeli] --> H[512 boyutlu vektör]
  end
  H --> K[İç çarpım]
  D --> K
  K --> L[En benzer 30 fotoğraf]
```

**Eğitim.** Öğretmen model CLIP'in İngilizce metin modeli, öğrenci model çok dilli DistilBERT tabanlı metin modelidir.
Öğrenci, Türkçe bir cümle için öğretmenin aynı cümlenin İngilizcesine verdiği vektörü üretmeyi öğrenir. Eğitimde
230.000 Türkçe–İngilizce cümle çifti kullanılmıştır: 30.000 Flickr8k, 100.000 MS-COCO ve 100.000 Conceptual Captions.
MS-COCO ve Conceptual Captions açıklamaları açık kaynaklı bir çeviri modeliyle Türkçeye çevrilmiştir. Çeviri modeli
yalnızca eğitim verisinin hazırlanmasında kullanılmıştır, uygulamada yer almaz.

**Mobil ortama aktarma.** İki model ONNX biçimine aktarılmış ve ağırlıkları int8'e dönüştürülmüştür. Metin modeli
515,6 MiB'tan 129,4 MiB'a, görüntü modeli 335,3 MiB'tan 91,7 MiB'a inmiştir.

## Sonuçlar

Recall@K (R@K), doğru fotoğrafın ilk K sonuç içinde bulunduğu sorguların yüzdesidir. MRR, doğru fotoğrafın sırasının
tersinin ortalamasıdır. Aşağıdaki ölçümler Crossmodal-3600 [4] veri setinin test için ayrılan 2.600 fotoğrafı ve
5.225 Türkçe sorgusuyla yapılmıştır. Bu fotoğraflar eğitimde ve model seçiminde kullanılmamıştır.

| Yöntem | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| İngilizce CLIP, çevrilmemiş Türkçe sorgu | 2,03 | 4,48 | 6,01 | 3,55 |
| Hazır çok dilli model | 23,81 | 46,83 | 57,72 | 34,86 |
| **Türkçe için eğitilen model** | **36,48** | **63,50** | **73,76** | **48,84** |
| Aynı model, int8 ONNX | 36,10 | 62,24 | 72,92 | 48,31 |
| Aynı model, uygulama içinde (emülatör) | 35,81 | 62,51 | 73,42 | 48,21 |
| Türkçe→İngilizce çeviri + CLIP (karşılaştırma) | 44,88 | 72,46 | 80,67 | 57,29 |

- Eğitim, hazır modele göre R@1'i 12,67 puan artırmıştır (%95 güven aralığı 11,48–13,89).
- Çeviri tabanlı yöntem R@1'de 8,40 puan öndedir. Bu yöntem cihazda ikinci bir model olarak bir çevirmen çalıştırmayı
  gerektirdiği için uygulamada kullanılmamış, karşılaştırma ölçütü olarak alınmıştır.
- int8 dönüşümünün R@1 üzerindeki etkisi istatistiksel olarak anlamlı değildir (p = 0,32). R@5'te 1,26, R@10'da 0,84
  puanlık küçük ama anlamlı bir kayıp vardır.

Deney düzeni, eğitim denemeleri, Flickr8k sonuçları ve güven aralıkları: [docs/sonuclar.md](docs/sonuclar.md)

## Uygulama mimarisi

![Bileşen çizeneği](docs/diagrams/component.png)

| Katman | Teknoloji | Görev |
|---|---|---|
| Arayüz | Kotlin, Jetpack Compose, Coil | İzin, albüm seçimi, sorgu ve sonuç ızgarası |
| İndeksleme | WorkManager, MediaStore | Yalnızca yeni ya da değişmiş fotoğrafların kodlanması |
| Modeller | ONNX Runtime Android | Görüntü ve metin modellerinin cihazda çalıştırılması |
| Veri | Room (SQLite) | L2 normalize edilmiş 512 boyutlu vektörlerin saklanması |
| Arama | Kotlin | İç çarpımla tam tarama ve en iyi K sonucun seçilmesi |

ONNX Runtime kütüphanesinin eklediği `INTERNET` izni uygulama bildiriminden çıkarılmıştır. Bu izin olmadan Android,
uygulamanın ağ bağlantısı açmasına izin vermez. Kullanım durumu çizeneği: [docs/diagrams/use_case.png](docs/diagrams/use_case.png)

```text
ml/        Eğitim, değerlendirme, ONNX dışa aktarma, int8 dönüşümü ve doğrulama (Python)
android/   Android uygulaması ve testleri (Kotlin)
docs/      Ölçüm sonuçları, çizenekler ve görseller
```

## Kurulum

Model dosyaları boyutları nedeniyle depoda yer almaz; `ml/` klasöründeki betiklerle üretilir. Eğitim 8 GB belleğe
sahip bir NVIDIA RTX 4060 Laptop GPU ile yapılmıştır.

**1. Python ortamı** (Python 3.12)

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r ml/requirements.txt
```

**2. Eğitim verisinin hazırlanması ve eğitim**

```bash
python ml/build_tr_corpus.py --source coco --n 100000
python ml/build_tr_corpus.py --source cc --n 100000
python ml/finetune_tr.py --loss distill --steps-per-epoch 500 --select-on xm --corpus ml/cache/corpus_coco_100000.jsonl ml/cache/corpus_cc_100000.jsonl
```

**3. Modellerin mobil biçime dönüştürülmesi**

```bash
python ml/export_onnx.py
python ml/quantize.py
python ml/make_android_fixtures.py
python ml/verify_parity.py
```

**4. Android uygulaması** (Android Studio, Android SDK 37)

```bash
cd android
./gradlew assembleDebug testDebugUnitTest
```

Modeller derleme sırasında `models/` klasöründen uygulamaya kopyalanır. APK, `android/app/build/outputs/apk/debug`
klasöründe oluşur. İlk açılışta galeri izni verildikten sonra **İndeksle** düğmesiyle fotoğraflar işlenir.

## Doğrulama

Android tarafında yeniden yazılan adımların Python'daki karşılıklarıyla aynı sonucu verdiği testlerle denetlenmiştir.

| Denetlenen adım | Karşılaştırma | Sonuç |
|---|---|---|
| WordPiece tokenizer (Kotlin) | 15 cümlede Python tokenizer'ının ürettiği kimlikler | Birebir aynı |
| Görüntü ön işleme (Kotlin) | 3 görüntüde Pillow tabanlı ön işleme çıktısı | En büyük fark 0,0 |
| Metin modeli, float32 ONNX | PyTorch modeliyle kosinüs benzerliği | En düşük 1,000000 |
| Metin modeli, int8 ONNX | PyTorch modeliyle kosinüs benzerliği, 5.225 sorgu | Ortalama 0,9977 |
| Görüntü modeli, int8 ONNX | PyTorch modeliyle kosinüs benzerliği, 2.600 fotoğraf | Ortalama 0,9862 |

## Sınırlılıklar

- Uygulama Android emülatöründe denenmiştir. Gerçek bir telefonda süre ve bellek ölçümü yapılmamıştır.
- Çeviri tabanlı yöntemle aradaki fark kapanmamıştır.
- Benzerlik değeri tek başına bir sonucun doğru olup olmadığını göstermez; doğru ve yanlış ilk sonuçların değerleri
  büyük ölçüde örtüşür. Uygulama bu nedenle bir eşik uygulamaz, en benzer 30 fotoğrafı sıralar.
- Eğitim tek bir rastgele tohumla yapılmıştır; farklı tohumlar arasındaki değişkenlik ölçülmemiştir.

## Veri setleri ve lisanslar

Bu depodaki kaynak kod [MIT lisansı](LICENSE) ile sunulmaktadır. Ekran görüntülerindeki fotoğraflar, veri setleri ve
hazır modeller kendi lisanslarına tabidir. Depoda veri seti veya eğitilmiş model dağıtılmaz. Betikler, verileri ve hazır modelleri kaynaklarından indirir.

| Kaynak | Kullanım | Lisans |
|---|---|---|
| [CLIP ViT-B/32](https://github.com/openai/CLIP) | Görüntü modeli, öğretmen metin modeli | MIT |
| [clip-ViT-B-32-multilingual-v1](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1) | Eğitimin başlangıç modeli | Apache-2.0 |
| [opus-mt-tr-en](https://huggingface.co/Helsinki-NLP/opus-mt-tr-en) | Karşılaştırma yöntemi | Apache-2.0 |
| [opus-mt-tc-big-en-tr](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-tr) | Eğitim cümlelerinin çevirisi | CC BY 4.0 |
| [Crossmodal-3600](https://google.github.io/crossmodal-3600/) | Doğrulama ve test | Açıklamalar CC BY 4.0 |
| [MS-COCO](https://cocodataset.org) açıklamaları | Eğitim | CC BY 4.0 |
| [Conceptual Captions](https://github.com/google-research-datasets/conceptual-captions) | Eğitim | Serbest kullanım, kaynak gösterilmesi rica edilir |
| [Flickr8k-Turkish](https://huggingface.co/datasets/atasoglu/flickr8k-turkish) (TasvirEt) | Eğitim denemeleri, doğrulama, test | Kartta CC0-1.0; görüntülerin telif durumu belirsiz |
| [Flickr8k-Turkish-MT](https://huggingface.co/datasets/atasoglu/flickr8k-turkish-mt) | Eğitim, karşılaştırma | Belirtilmemiş |

## Kaynaklar

1. A. Radford vd., "Learning Transferable Visual Models From Natural Language Supervision", *ICML*, 2021.
2. N. Reimers ve I. Gurevych, "Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation", *EMNLP*, 2020.
3. V. Sanh vd., "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter", *NeurIPS EMC² Workshop*, 2019.
4. A. V. Thapliyal vd., "Crossmodal-3600: A Massively Multilingual Multimodal Evaluation Dataset", *EMNLP*, 2022.
5. M. E. Unal vd., "TasvirEt: A benchmark dataset for automatic Turkish description generation from images", *SIU*, 2016.
6. M. Hodosh, P. Young ve J. Hockenmaier, "Framing Image Description as a Ranking Task: Data, Models and Evaluation Metrics", *JAIR*, 2013.
7. T.-Y. Lin vd., "Microsoft COCO: Common Objects in Context", *ECCV*, 2014.
8. P. Sharma vd., "Conceptual Captions: A Cleaned, Hypernymed, Image Alt-text Dataset For Automatic Image Captioning", *ACL*, 2018.
9. J. Tiedemann ve S. Thottingal, "OPUS-MT – Building open translation services for the World", *EAMT*, 2020.
10. B. Efron ve R. J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993.

Benzer uygulamalar: [PicQuery](https://github.com/greyovo/PicQuery), [Queryable](https://github.com/mazzzystar/Queryable)
