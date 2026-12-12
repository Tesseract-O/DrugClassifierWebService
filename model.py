"""PyTorch drug classification model definition, preprocessing, and inference helpers."""

from pathlib import Path
from typing import Dict

import torch
from torch import nn

# Class order produced by LabelEncoder on drug200.csv ("DrugY" < "drugA" in ASCII)
CLASS_LABELS = ["DrugY", "drugA", "drugB", "drugC", "drugX"]

# Categorical mappings matching the trained state_dict boundaries
SEX_MAP: Dict[str, float] = {"F": 0.0, "M": 1.0}
BP_MAP: Dict[str, float] = {"LOW": 0.0, "NORMAL": 1.0, "HIGH": 2.0}
CHOLESTEROL_MAP: Dict[str, float] = {"NORMAL": 0.0, "HIGH": 1.0}

# StandardScaler statistics from the Kaggle drug200.csv numeric features (Age, Na_to_K)
AGE_MEAN = 44.315
AGE_STD = 16.502
NA_TO_K_MEAN = 16.084
NA_TO_K_STD = 7.224

DRUG_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    "DrugY": {
        "title": "DrugY (Yüksek Na/K Oranı)",
        "summary": "Sodyum-potasyum oranı yüksek (> ~15) olan hastalarda yaş, tansiyon ve kolesterolden bağımsız olarak en sık önerilen sınıftır.",
        "accent": "teal",
    },
    "drugA": {
        "title": "DrugA (Genç / Orta Yaş + Yüksek Tansiyon)",
        "summary": "Na/K oranı düşük-normal seyreden, tansiyonu yüksek (HIGH) ve yaşı 50 ve altı olan profillerle eşleşir.",
        "accent": "indigo",
    },
    "drugB": {
        "title": "DrugB (İleri Yaş + Yüksek Tansiyon)",
        "summary": "Na/K oranı düşük-normal seyreden, tansiyonu yüksek (HIGH) ve yaşı 50'nin üzerindeki profillerle eşleşir.",
        "accent": "amber",
    },
    "drugC": {
        "title": "DrugC (Düşük Tansiyon + Yüksek Kolesterol)",
        "summary": "Na/K oranı düşük-normal olup tansiyonu düşük (LOW) ve kolesterolü yüksek (HIGH) olan hastalarda öngörülür.",
        "accent": "rose",
    },
    "drugX": {
        "title": "DrugX (Normal Tansiyon veya Düşük Risk Profili)",
        "summary": "Na/K oranı düşük-normal olup tansiyonu normal olan veya düşük tansiyonla birlikte normal kolesterole sahip profillerde öngörülür.",
        "accent": "emerald",
    },
}


class DrugClassifier(nn.Module):
    """Three-layer MLP matching the saved drug_classification_model.pth state_dict."""

    def __init__(self) -> None:
        super().__init__()
        self.layer_1 = nn.Linear(5, 18)  # 5 features
        self.layer_2 = nn.Linear(18, 18)
        self.layer_3 = nn.Linear(18, 5)  # 5 classes
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer_3(self.relu(self.layer_2(self.relu(self.layer_1(x)))))


def load_model(model_path: Path) -> DrugClassifier:
    """Instantiate DrugClassifier and load weights from a .pth state_dict file."""
    model = DrugClassifier()
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def preprocess_features(
    age: float,
    sex: str,
    bp: str,
    cholesterol: str,
    na_to_k: float,
) -> torch.Tensor:
    """Convert raw patient inputs into the 5-feature tensor expected by the model."""
    age_scaled = (float(age) - AGE_MEAN) / AGE_STD
    na_to_k_scaled = (float(na_to_k) - NA_TO_K_MEAN) / NA_TO_K_STD
    sex_encoded = SEX_MAP[sex.upper()]
    bp_encoded = BP_MAP[bp.upper()]
    chol_encoded = CHOLESTEROL_MAP[cholesterol.upper()]

    # Feature order: [Age (scaled), Na_to_K (scaled), Sex, BP, Cholesterol]
    features = [age_scaled, na_to_k_scaled, sex_encoded, bp_encoded, chol_encoded]
    return torch.tensor([features], dtype=torch.float32)


def predict_drug(
    model: DrugClassifier,
    age: float,
    sex: str,
    bp: str,
    cholesterol: str,
    na_to_k: float,
) -> dict:
    """Run model inference and return predicted class, confidence, and all probabilities."""
    input_tensor = preprocess_features(age, sex, bp, cholesterol, na_to_k)
    with torch.inference_mode():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()

    probabilities = {
        label: round(prob * 100.0, 2) for label, prob in zip(CLASS_LABELS, probs)
    }
    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    predicted_drug = CLASS_LABELS[best_idx]

    return {
        "predicted_drug": predicted_drug,
        "confidence": round(probs[best_idx] * 100.0, 2),
        "probabilities": probabilities,
        "drug_info": DRUG_DESCRIPTIONS[predicted_drug],
    }
