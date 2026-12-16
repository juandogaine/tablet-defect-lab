# Tablet Defect Lab

[![Test](https://github.com/juandogaine/sentez_veri_seti_2/actions/workflows/test.yml/badge.svg)](https://github.com/juandogaine/sentez_veri_seti_2/actions/workflows/test.yml)
[![Lisans: MIT](https://img.shields.io/badge/Lisans-MIT-blue.svg)](LICENSE)

*[English](README.md)*

Görüntü sınıflandırma için küçük bir eğitim ve araştırma aracı:

- Beş tür yüzey kusuru olan ilaç tabletlerinin sentetik görsellerini, kontrollü rastgelelikle **üretir**.
- Aynı CNN'i farklı giriş çözünürlüklerinde **eğitir** ve çözünürlüğün hangi kusurları görünür kıldığını **karşılaştırır**.
- Kaydedilmiş bir modelle yeni görsellerin sınıfını **tahmin eder**.

| Sınıf | Açıklama |
|---|---|
| Normal | Kusursuz tablet |
| Cracked | Yüzeyde çatlak çizgisi |
| Chipped | Kenardan kopmuş parça |
| Discolored | Sarımsı renk bozulması |
| Speckled | Yüzeyde küçük koyu lekeler |

![Örnek görseller](docs/results/sample_images.png)

> **Gerçek kalite kontrol için değildir.** Buradaki modeller yalnızca sentetik görsellerle eğitilmiştir. Öğrenme ve deney amaçlıdır, gerçek ürünlerin denetimi için kullanılmamalıdır.

## Kurulum

```bash
git clone https://github.com/juandogaine/sentez_veri_seti_2.git
cd sentez_veri_seti_2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # aşağıdaki sonuçların alındığı sürümler
pip install .
```

Python 3.14.3 ile macOS ve Linux'ta test edildi.

## Hızlı başlangıç

```bash
# ./dataset klasörüne sentetik veri seti üret (sınıf başına 200 görsel)
tablet-defect-lab generate

# 224x224 ve 64x64'ü eğitip karşılaştır (dizüstü bilgisayar işlemcisinde ~15 dakika)
tablet-defect-lab train

# Eğitilen 224x224 modeliyle görsel sınıflandır
tablet-defect-lab predict tabletim.png
```

`./dataset` yoksa `train` veri setini kendisi üretir, yani ilk adım isteğe bağlıdır. Araç `python -m tablet_defect_lab` olarak da çalıştırılabilir.

## Komutlar

### `tablet-defect-lab generate`

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--out` | `dataset` | Çıktı klasörü |
| `--images-per-class` | `200` | Sınıf başına görsel sayısı |
| `--seed` | `42` | Rastgele tohum (aynı tohum, aynı görseller) |
| `--overwrite` | | Bu aracın oluşturmadığı bir klasörü de değiştir |

Araç, kendi oluşturmadığı boş olmayan bir klasörü `--overwrite` verilmedikçe asla silmez.

### `tablet-defect-lab train`

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--sizes` | `224 64` | Karşılaştırılacak giriş çözünürlükleri |
| `--epochs` | `150` | En fazla epoch; erken durdurma genelde daha önce bitirir |
| `--batch-size` | `16` | Yığın boyutu |
| `--seed` | `42` | Rastgele tohum |
| `--data-dir` | `dataset` | Veri seti klasörü |
| `--images-per-class` | `200` | Sentetik veri üretilirse sınıf başına görsel sayısı |
| `--out-dir` | `outputs` | Grafiklerin ve modellerin kaydedileceği klasör |
| `--show` | | Her grafiği ayrıca bir pencerede aç |
| `--no-save-model` | | Eğitilen modelleri kaydetme |
| `--use-saved` | | Kaydedilmiş model varsa eğitmek yerine onu değerlendir |

`--out-dir` içindeki çıktılar:

- `sample_images.png`: her sınıftan altı görsel
- `confusion_matrix_<boyut>.png`: test kümesindeki karmaşıklık matrisi
- `misclassified_<boyut>.png`: yanlış sınıflandırılan test görselleri
- `models/cnn_<boyut>.keras`: eğitilen modeller

Örnek: daha ayrıntılı bir çözünürlük taraması

```bash
tablet-defect-lab train --sizes 32 48 64 96 128 224
```

### `tablet-defect-lab predict`

```bash
tablet-defect-lab predict gorsel1.png gorsel2.png
tablet-defect-lab predict --model outputs/models/cnn_64.keras gorsel.png
```

Görseller, modelin eğitildiği çözünürlüğe otomatik olarak getirilir.

## Python API

```python
from tablet_defect_lab import generate_dataset, run_experiment, predict_images

generate_dataset("dataset", images_per_class=200, seed=42)
result = run_experiment(64, data_dir="dataset", out_dir="outputs")
print(result["accuracy"], result["macro_f1"])

for path, cls, prob in predict_images("outputs/models/cnn_64.keras", ["gorsel.png"]):
    print(path, cls, prob)
```

Diğer yapı taşları: `generate_tablet_image`, `dataset_status`, `ensure_dataset`, `load_images`, `load_split`, `build_cnn`, `CLASSES`.

## Kendi görsellerinizle kullanmak

Görselleri her sınıf için ayrı bir klasöre koyun:

```
verilerim/
  Normal/
  Cracked/
  Chipped/
  Discolored/
  Speckled/
```

ve onlarla eğitin:

```bash
tablet-defect-lab train --data-dir verilerim
```

Klasörde gerçek veri varsa sentetik veri üretilmez.

## Sonuçlar

Sentetik veri seti, sınıf başına 200 görsel, sınıf dengesi korunarak 700 eğitim / 150 doğrulama / 150 test görseline bölündü (test kümesinde sınıf başına 30), tohum 42.

| Çözünürlük | Doğruluk | Macro F1 | Yanlış tahmin |
|---|---|---|---|
| 224x224 | %100 | 1,000 | 0 / 150 |
| 64x64 | %98,67 | 0,987 | 2 / 150 |

| 224x224 | 64x64 |
|---|---|
| ![224x224 karmaşıklık matrisi](docs/results/confusion_matrix_224.png) | ![64x64 karmaşıklık matrisi](docs/results/confusion_matrix_64.png) |

64x64'teki iki hata da **Normal** olarak tahmin edilen **Chipped** tabletler. Aynı görseller 224x224'te doğru sınıflandırılıyor, yani hatalar düşük çözünürlükten kaynaklanıyor.

![64x64'te yanlış tahminler](docs/results/misclassified_64.png)

Ayarlar yalnızca doğrulama kümesine göre seçildi; test kümesi en sonda bir kez kullanıldı. 64x64'teki %1,3 hata, test kümesine bakarak ayar yapılıp sıfırlanmadı, olduğu gibi bırakıldı.

## Model

- 4 evrişim bloğu (128x128 ve üstü girişlerde 5), her blokta Conv2D + ReLU + MaxPooling
- Küçük, yerel kusurlar ortalamada kaybolmasın diye global ortalama ve global maksimum havuzlama birlikte
- Dropout 0,3, Dense 128, softmax çıkış
- Adam (öğrenme oranı 1e-3), en fazla 150 epoch
- EarlyStopping (sabır 20, en iyi ağırlıklar geri yüklenir) ve ReduceLROnPlateau

### Bilinen sorun: BatchNormalization

TensorFlow 2.22, Keras 3.16 ve Python 3.14 ile bu modelin BatchNormalization'lı bir sürümü, eğitim görsellerinde eğitim modunda yaklaşık %83, aynı görsellerde tahmin modunda ise yalnızca yaklaşık %32 doğruluk verdi. Rastgele veri artırma katmanları (çevirme, döndürme, yakınlaştırma) da modelin Normal / Cracked / Chipped ayrımını öğrenmesini engelledi. Bu yüzden ikisi de kullanılmıyor. Sorun bu kuruluma özgü olabilir.

## Geçmiş

Proje, modeli her test görseline “Normal” diyen tek bir betik olarak başladı (iki çözünürlükte de %7,1 doğruluk). Bulunan ve düzeltilen sorunlar:

| Sorun | Etkisi | Çözüm |
|---|---|---|
| Veri artırma bloğu ilk kullanımda 224x224'e kilitleniyordu | 64x64 deneyi çöküyordu | Her model için yeniden oluşturuldu, sonra kaldırıldı |
| Veri `take`/`skip` öncesinde her epoch yeniden karıştırılıyordu | Eğitim, doğrulama ve test kümeleri karışıyordu | Tek, sabit, sınıf dengeli bölme |
| Dört sınıf tek bir görselin 60 kopyasıydı | Test görselleri eğitim görsellerinin kopyasıydı | Her görseli farklı üreten yeni üreteç |
| BatchNormalization tahmin modunda çöküyordu | Sonuçlar çalıştırmadan çalıştırmaya değişiyordu | BatchNormalization kaldırıldı |

Commit geçmişi her adımı gösteriyor.

## Sınırlar

Tüm sonuçlar sentetik veri üzerindedir. Gerçek tablet fotoğraflarında doğruluk büyük ihtimalle daha düşük olur.

## Lisans

[MIT](LICENSE)
