# Tablet kusur sınıflandırma: 224x224 ve 64x64 karşılaştırması

[![Test](https://github.com/juandogaine/sentez_veri_seti_2/actions/workflows/test.yml/badge.svg)](https://github.com/juandogaine/sentez_veri_seti_2/actions/workflows/test.yml)
[![Lisans: MIT](https://img.shields.io/badge/Lisans-MIT-blue.svg)](LICENSE)

Sentetik tablet görsellerini beş sınıfa ayıran bir CNN modeli. Aynı model iki farklı giriş çözünürlüğünde (224x224 ve 64x64) eğitilir ve test kümesinde karşılaştırılır.

| Sınıf | Açıklama |
|---|---|
| Normal | Kusursuz tablet |
| Cracked | Yüzeyde çatlak çizgisi |
| Chipped | Kenardan kopmuş parça |
| Discolored | Sarımsı renk bozulması |
| Speckled | Yüzeyde koyu lekeler |

## Sonuçlar

Test kümesi: 150 görsel, sınıf başına 30.

| Çözünürlük | Doğruluk | Macro F1 | Yanlış tahmin |
|---|---|---|---|
| 224x224 | %100 | 1,000 | 0 / 150 |
| 64x64 | %98,67 | 0,987 | 2 / 150 |

| 224x224 | 64x64 |
|---|---|
| ![224x224 karmaşıklık matrisi](wahrheitsmatrix_224.png) | ![64x64 karmaşıklık matrisi](wahrheitsmatrix_64.png) |

64x64’teki iki hata da gerçekte **Chipped** olan tabletlerin **Normal** sanılması. Aynı görseller 224x224’te doğru biliniyor; hata düşük çözünürlükten kaynaklanıyor.

![64x64 yanlış tahminler](yanlis_tahminler_64.png)

Hata payı bilerek %1,3’te bırakıldı. Ayarlar yalnızca doğrulama kümesine göre yapıldı; test kümesi en sonda bir kez kullanıldı.

## Veri seti

Kod, `dataset/` klasöründe gerçek veri bulamazsa sınıf başına 200 sentetik görsel üretir. Tabletin konumu, boyutu ve rengi, ışık ve gürültü, çatlağın şekli, kırığın yeri ve leke sayısı her görselde farklıdır.

![Örnek görseller](ornek_gorseller.png)

Veri, sınıf dengesi korunarak bölünür: 700 eğitim, 150 doğrulama, 150 test görseli.

### Gerçek veriyle kullanmak

Görselleri sınıf adlarıyla klasörlere koyun:

```
dataset/
  Normal/
  Cracked/
  Chipped/
  Discolored/
  Speckled/
```

Kod bu klasörleri bulursa sentetik veri üretmez, gerçek veriyi kullanır.

## Kurulum ve çalıştırma

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python sentez_veri_seti_2.py
```

Python 3.14.3 ile test edildi. Toplam süre bir dizüstü bilgisayarda yaklaşık 15 dakika (224x224 kısmı ~12 dakika).

Kod her karmaşıklık matrisinden sonra bir grafik penceresi açar; bir sonraki deneyin başlaması için pencereyi kapatın. Pencere açmadan çalıştırmak için `--no-show` kullanın.

### Seçenekler

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--sizes` | `224 64` | Denenecek giriş çözünürlükleri |
| `--epochs` | `150` | En fazla epoch sayısı (erken durdurma daha önce bitirebilir) |
| `--batch-size` | `16` | Yığın boyutu |
| `--images-per-class` | `200` | Sentetik veri üretilirse sınıf başına görsel sayısı |
| `--seed` | `42` | Rastgele tohum |
| `--data-dir` | `./dataset` | Veri klasörü |
| `--out-dir` | betiğin klasörü | Görsellerin ve modellerin kaydedileceği klasör |
| `--no-show` | | Grafik penceresi açma, yalnızca PNG kaydet |
| `--no-save-model` | | Eğitilen modelleri kaydetme |
| `--use-saved` | | Kaydedilmiş model varsa eğitmek yerine onu kullan |

Örnekler:

```bash
# Daha fazla çözünürlüğü karşılaştır, pencere açma
python sentez_veri_seti_2.py --sizes 32 64 128 224 --no-show

# Kaydedilmiş modellerle yalnızca değerlendirme yap (eğitim yok)
python sentez_veri_seti_2.py --use-saved
```

### Çıktılar

- `wahrheitsmatrix_<boyut>.png`: karmaşıklık matrisleri
- `yanlis_tahminler_<boyut>.png`: yanlış tahmin edilen test görselleri
- `ornek_gorseller.png`: her sınıftan örnek görseller
- `models/cnn_<boyut>.keras`: eğitilen modeller (repoya eklenmez)

### Tek görsel için tahmin

Eğitilen modelle kendi görsellerinizi sınıflandırabilirsiniz:

```bash
python tahmin_et.py tablet1.png tablet2.png
python tahmin_et.py --model models/cnn_64.keras tablet.png
```

Model, eğitildiği çözünürlüğü kendisi bilir; görsel otomatik olarak o boyuta getirilir.

### Otomatik test

Her gönderimde GitHub Actions kodu kısa bir denemeyle çalıştırır (32x32, 1 epoch, küçük veri seti) ve tahmin betiğini dener. Bu test yalnızca kodun hatasız çalıştığını kontrol eder; doğruluk ölçmez.

## Model

- 4 evrişim bloğu (224x224’te 5), her blokta Conv2D + ReLU + MaxPooling
- Global ortalama ve global maksimum havuzlama birlikte (küçük, yerel kusurlar ortalamada kaybolmasın diye)
- Dropout 0,3, Dense 128, softmax çıkış
- Adam (öğrenme oranı 1e-3), en fazla 150 epoch
- EarlyStopping (sabır 20, en iyi ağırlıklar geri yüklenir) ve ReduceLROnPlateau

## Orijinal koddan değişiklikler

İlk sürüm iki çözünürlükte de %7,1 doğruluk veriyordu; model her test görseline “Normal” diyordu. Bulunan sorunlar:

| Sorun | Etkisi | Çözüm |
|---|---|---|
| Veri artırma bloğu ilk kullanımda 224x224’e kilitleniyordu | 64x64 deneyi hata verip duruyordu | Blok her model için yeniden oluşturuldu, sonra kaldırıldı |
| Veri her epoch’ta yeniden karıştırılıyordu | Eğitim, doğrulama ve test kümeleri birbirine karışıyordu | Tek seferlik, sınıf dengeli bölme |
| 4 sınıfta aynı görsel 60 kez üretiliyordu | Test görselleri eğitim görsellerinin kopyasıydı | Her görseli farklı üreten yeni veri üreteci |
| BatchNormalization tahmin modunda çöküyordu | Aynı veride eğitim modunda %83, tahmin modunda %32 doğruluk | BatchNormalization kaldırıldı |

Veri artırma (flip, döndürme, yakınlaştırma) da bu kurulumda tahmin modunu bozduğu için kaldırıldı. BatchNormalization sorunu bu kuruluma (TensorFlow 2.22, Keras 3.16, Python 3.14) özgü olabilir.

Değişikliklerin adım adım geçmişi commit’lerde.

## Sınırlar

Sonuçlar sentetik veri üzerindedir. Gerçek tablet fotoğraflarında doğruluk büyük ihtimalle daha düşük olur.

## Lisans

[MIT](LICENSE)
