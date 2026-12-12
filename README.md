# Drug Classification Web App (PyTorch + FastAPI)

Kaggle [Drug Classification](https://www.kaggle.com/datasets/prathamtripathi/drug-classification) veri seti üzerinde eğitilmiş bir PyTorch yapay sinir ağı (`DrugClassifier`) modelini **FastAPI** backend ve **HTML / CSS / JavaScript** arayüzü ile sunan web uygulaması.

## Özellikler

- **PyTorch MLP Modeli (`DrugClassifier`)**: 5 klinik özellikten (`Age`, `Sex`, `BP`, `Cholesterol`, `Na_to_K`) 5 ilaç sınıfını (`DrugY`, `drugA`, `drugB`, `drugC`, `drugX`) tahmin eder.
- **FastAPI REST API**: Pydantic giriş doğrulaması, sağlık kontrolü (`/health`) ve otomatik Swagger dokümantasyonu (`/docs`).
- **Modern Web Arayüzü**: Hızlı test profilleri, kaydırıcı/sayı senkronizasyonlu girişler, güven skoru ve tüm sınıflar için olasılık dağılımı grafiği.

## Proje Yapısı

```text
.
├── drug_classification_model.pth   # Eğitilmiş PyTorch model state_dict dosyası
├── main.py                         # FastAPI uygulaması ve API uç noktaları
├── model.py                        # DrugClassifier mimarisi, önişleme ve tahmin mantığı
├── requirements.txt                # Python bağımlılıkları
├── .gitignore
├── README.md
└── static/
    ├── index.html                  # Kullanıcı arayüzü
    ├── style.css                   # Arayüz stilleri
    └── app.js                      # API iletişimi ve etkileşimler
```

## Model Mimarisi ve Önişleme

Model 3 tam bağlantılı katmandan (`Linear(5, 18) -> ReLU -> Linear(18, 18) -> ReLU -> Linear(18, 5)`) oluşmaktadır.

- **Girdi sırası:** `[Age (ölçekli), Na_to_K (ölçekli), Sex, BP, Cholesterol]`
- **Kategorik eşlemeler:**
  - `Sex`: `F -> 0`, `M -> 1`
  - `BP`: `LOW -> 0`, `NORMAL -> 1`, `HIGH -> 2`
  - `Cholesterol`: `NORMAL -> 0`, `HIGH -> 1`
- **Hedef sınıflar:** `0: DrugY`, `1: drugA`, `2: drugB`, `3: drugC`, `4: drugX`

## Kurulum ve Çalıştırma

### 1. Sanal ortam oluşturma ve bağımlılıkları yükleme

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Sunucuyu başlatma

```powershell
uvicorn main:app --reload
```

Uygulama varsayılan olarak `http://127.0.0.1:8000` adresinde çalışır. İnteraktif API dokümantasyonuna `http://127.0.0.1:8000/docs` üzerinden ulaşabilirsiniz.

## API Kullanımı

### `GET /health`

Sunucu ve modelin hazır olup olmadığını döner:

```json
{
  "status": "ok",
  "model_loaded": true
}
```

### `POST /api/predict`

**Örnek İstek:**

```json
{
  "age": 34,
  "sex": "M",
  "bp": "HIGH",
  "cholesterol": "HIGH",
  "na_to_k": 8.5
}
```

**Örnek Yanıt:**

```json
{
  "input": {
    "age": 34,
    "sex": "M",
    "bp": "HIGH",
    "cholesterol": "HIGH",
    "na_to_k": 8.5
  },
  "predicted_drug": "drugA",
  "confidence": 99.99,
  "probabilities": {
    "DrugY": 0.0,
    "drugA": 99.99,
    "drugB": 0.01,
    "drugC": 0.0,
    "drugX": 0.0
  },
  "drug_info": {
    "title": "DrugA (Genç / Orta Yaş + Yüksek Tansiyon)",
    "summary": "Na/K oranı düşük-normal seyreden, tansiyonu yüksek (HIGH) ve yaşı 50 ve altı olan profillerle eşleşir.",
    "accent": "indigo"
  }
}
```

## Uyarı

Bu proje yalnızca eğitim ve makine öğrenmesi gösterimi amaçlıdır; tıbbi tanı veya reçete yerine geçmez.
