const PRESETS = {
  drugy: { age: 23, sex: "F", bp: "HIGH", cholesterol: "HIGH", na_to_k: 25.36 },
  druga: { age: 34, sex: "M", bp: "HIGH", cholesterol: "HIGH", na_to_k: 8.50 },
  drugb: { age: 62, sex: "M", bp: "HIGH", cholesterol: "HIGH", na_to_k: 11.20 },
  drugc: { age: 47, sex: "M", bp: "LOW", cholesterol: "HIGH", na_to_k: 13.09 },
  drugx: { age: 28, sex: "F", bp: "NORMAL", cholesterol: "NORMAL", na_to_k: 9.80 },
};

const form = document.getElementById("predict-form");
const ageRange = document.getElementById("age-range");
const ageInput = document.getElementById("age-input");
const nakRange = document.getElementById("nak-range");
const nakInput = document.getElementById("nak-input");
const submitBtn = document.getElementById("submit-btn");
const btnText = submitBtn.querySelector(".btn-text");
const btnSpinner = submitBtn.querySelector(".btn-spinner");
const formError = document.getElementById("form-error");
const apiStatus = document.getElementById("api-status");

const placeholder = document.getElementById("result-placeholder");
const resultContent = document.getElementById("result-content");
const predictionHero = document.getElementById("prediction-hero");
const predictedDrugEl = document.getElementById("predicted-drug");
const confidenceValueEl = document.getElementById("confidence-value");
const drugTitleEl = document.getElementById("drug-title");
const drugDescEl = document.getElementById("drug-desc");
const probsListEl = document.getElementById("probs-list");
const presetChips = document.querySelectorAll(".chip[data-preset]");

function syncRangeAndNumber(rangeEl, numberEl, minVal, maxVal) {
  rangeEl.addEventListener("input", () => {
    numberEl.value = rangeEl.value;
  });
  numberEl.addEventListener("input", () => {
    const val = parseFloat(numberEl.value);
    if (!Number.isNaN(val)) {
      rangeEl.value = Math.min(maxVal, Math.max(minVal, val));
    }
  });
}

syncRangeAndNumber(ageRange, ageInput, 1, 100);
syncRangeAndNumber(nakRange, nakInput, 1, 45);

function setRadioValue(name, value) {
  const radio = form.querySelector(`input[name="${name}"][value="${value}"]`);
  if (radio) radio.checked = true;
}

function getFormPayload() {
  const formData = new FormData(form);
  return {
    age: parseInt(formData.get("age"), 10),
    sex: formData.get("sex"),
    bp: formData.get("bp"),
    cholesterol: formData.get("cholesterol"),
    na_to_k: parseFloat(formData.get("na_to_k")),
  };
}

function setLoading(isLoading) {
  submitBtn.disabled = isLoading;
  btnSpinner.hidden = !isLoading;
  btnText.textContent = isLoading ? "Hesaplanıyor..." : "Tahmin Et";
}

function renderResult(data) {
  placeholder.hidden = true;
  resultContent.hidden = false;

  predictedDrugEl.textContent = data.predicted_drug;
  confidenceValueEl.textContent = `%${data.confidence.toFixed(1)}`;

  const accent = data.drug_info?.accent || "teal";
  predictionHero.className = `prediction-hero accent-${accent}`;

  drugTitleEl.textContent = data.drug_info?.title || data.predicted_drug;
  drugDescEl.textContent = data.drug_info?.summary || "";

  const sortedProbs = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
  probsListEl.innerHTML = "";

  sortedProbs.forEach(([label, pct]) => {
    const row = document.createElement("div");
    row.className = "prob-row" + (label === data.predicted_drug ? " is-top" : "");

    const labelSpan = document.createElement("span");
    labelSpan.className = "prob-label";
    labelSpan.textContent = label;

    const track = document.createElement("div");
    track.className = "prob-track";

    const fill = document.createElement("div");
    fill.className = "prob-fill";
    fill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    track.appendChild(fill);

    const pctSpan = document.createElement("span");
    pctSpan.className = "prob-pct";
    pctSpan.textContent = `%${pct.toFixed(1)}`;

    row.appendChild(labelSpan);
    row.appendChild(track);
    row.appendChild(pctSpan);
    probsListEl.appendChild(row);
  });
}

async function runPrediction() {
  formError.hidden = true;
  const payload = getFormPayload();

  if (Number.isNaN(payload.age) || payload.age < 1 || payload.age > 120) {
    formError.textContent = "Lütfen 1 ile 120 arasında geçerli bir yaş girin.";
    formError.hidden = false;
    return;
  }
  if (Number.isNaN(payload.na_to_k) || payload.na_to_k <= 0 || payload.na_to_k > 100) {
    formError.textContent = "Lütfen 0'dan büyük geçerli bir Na_to_K oranı girin.";
    formError.hidden = false;
    return;
  }

  setLoading(true);
  apiStatus.textContent = "Tahmin ediliyor";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const errBody = await response.json().catch(() => ({}));
      throw new Error(errBody.detail || `Sunucu hatası (${response.status})`);
    }

    const data = await response.json();
    renderResult(data);
    apiStatus.textContent = "Tamamlandı";
  } catch (err) {
    formError.textContent = err.message || "Tahmin isteği sırasında hata oluştu.";
    formError.hidden = false;
    apiStatus.textContent = "Hata";
  } finally {
    setLoading(false);
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  runPrediction();
});

presetChips.forEach((chip) => {
  chip.addEventListener("click", () => {
    const preset = PRESETS[chip.dataset.preset];
    if (!preset) return;

    presetChips.forEach((c) => c.classList.remove("active"));
    chip.classList.add("active");

    ageInput.value = preset.age;
    ageRange.value = preset.age;
    nakInput.value = preset.na_to_k;
    nakRange.value = preset.na_to_k;
    setRadioValue("sex", preset.sex);
    setRadioValue("bp", preset.bp);
    setRadioValue("cholesterol", preset.cholesterol);

    runPrediction();
  });
});

// Check API readiness on load and run initial prediction
window.addEventListener("DOMContentLoaded", async () => {
  try {
    const res = await fetch("/health");
    if (res.ok) {
      const status = await res.json();
      apiStatus.textContent = status.model_loaded ? "Model Hazır" : "Model Yüklenmedi";
    }
  } catch {
    apiStatus.textContent = "Bağlantı Yok";
  }
  runPrediction();
});
