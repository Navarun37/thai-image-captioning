# 🇹🇭 Thai Image Captioning — BLIP + Google Translate

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)

**สร้าง Caption ภาษาไทยจากภาพโดยอัตโนมัติ**  
ด้วย BLIP (Vision-Language Model) + Google Translate  
Super AI Engineer SS6 — Thai Image Captioning Competition

[📊 Pipeline](#-pipeline) • [🚀 Quick Start](#-quick-start) • [📁 Structure](#-project-structure) • [💡 Improvements](#-tips-to-improve-score)

</div>

---

## 📌 About

โปรเจกต์นี้ใช้ **2-stage pipeline** เพื่อสร้าง caption ภาษาไทย:

```
Image → BLIP (English caption) → Google Translate → Thai caption
```

| Stage | Model / Tool | Detail |
|-------|-------------|--------|
| 1️⃣ Image → EN | `Salesforce/blip-image-captioning-large` | Vision-Language Model บน GPU |
| 2️⃣ EN → TH | `deep-translator` (Google Translate API) | พร้อม retry + fallback |

---

## 📊 Pipeline

```
sample_submission.csv
        ↓
  Index Test Images (jpg/png)
        ↓
  BLIP Batch Inference (GPU, batch_size=16)
  └── Checkpoint ทุก 200 ภาพ → submission_blip_en.csv
        ↓
  Google Translate EN → TH
  └── Checkpoint ทุก 200 ภาพ → submission_blip_th.csv
        ↓
  Validate + Submit
```

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Navarun37/thai-image-captioning.git
cd thai-image-captioning
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. วางข้อมูล Kaggle
```
data/
├── test/test/          ← รูปภาพ test
└── sample_submission.csv
```

### 3. รัน Pipeline
```bash
# รัน pipeline ทั้งหมด
python src/pipeline.py --test-path data/test/test --sample-sub data/sample_submission.csv

# หรือรันแยก stage
python src/pipeline.py --stage caption   # BLIP inference เท่านั้น
python src/pipeline.py --stage translate # แปลจาก EN checkpoint
```

ผลลัพธ์จะอยู่ที่ `outputs/submissions/submission_blip_th.csv`

---

## 📁 Project Structure

```
thai-image-captioning/
│
├── 📓 notebooks/
│   └── thai_captioning.ipynb          # Notebook ต้นฉบับ
│
├── 🐍 src/
│   ├── __init__.py
│   ├── pipeline.py      # Entry point — รันทั้ง 2 stages
│   ├── caption.py       # BLIP model loading + batch inference
│   ├── translate.py     # Google Translate EN→TH + retry logic
│   └── validate.py      # BLEU score evaluation + submission check
│
├── 📂 data/             # ข้อมูล Kaggle (ไม่ commit)
│
├── 🖼️ outputs/
│   ├── submissions/     # submission_blip_en.csv, submission_blip_th.csv
│   └── figures/         # sample captions visualization
│
├── 📄 docs/
│   └── improvement_tips.md
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🔧 Key Features

**BLIP Inference**
- ใช้ `blip-image-captioning-large` (400M params) บน GPU
- Batch processing (batch_size=16) เพื่อความเร็ว
- Beam search (num_beams=4) เพื่อ caption คุณภาพสูง
- Auto-resume จาก checkpoint ถ้า interrupt กลางคัน

**Translation**
- Google Translate ผ่าน `deep-translator` (ฟรี ไม่ต้อง API key)
- Retry 3 ครั้ง + fallback text ถ้า translate ล้มเหลว
- Checkpoint ทุก 200 ภาพ

---

## 💡 Tips to Improve Score

| วิธี | คาดว่าเพิ่มได้ |
|------|-------------|
| ใช้ `blip2-opt-2.7b` แทน blip-large | +5–8% BLEU |
| Fine-tune BLIP บน Thai image-caption dataset | +10–15% |
| ใช้ Thai-dedicated translation model (NLLB-200) | +3–5% |
| Ensemble หลาย captioning models | +3–5% |
| Prompt engineering ใน BLIP | +1–2% |

---

## ✨ Portfolio Highlights

- 🤖 **Vision-Language Model** — ใช้ BLIP (Bootstrapping Language-Image Pretraining)
- 🌐 **Cross-lingual Pipeline** — EN → TH via Neural Machine Translation
- ⚡ **GPU-optimized** — float16, batching, beam search
- 🔄 **Fault-tolerant** — checkpoint + resume + retry logic
- 📊 **BLEU Evaluation** — ประเมินด้วย sacrebleu + flores101 tokenizer

---

## 📬 Contact

**Pavarun (Navarun37)**  
🐙 [@Navarun37](https://github.com/Navarun37)

---

<div align="center">
<sub>Competition: Super AI Engineer SS6 — Thai Image Captioning</sub>
</div>
