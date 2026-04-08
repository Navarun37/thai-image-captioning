# 💡 Tips to Improve Thai Image Captioning Score

---

## ทำไม BLIP + Google Translate ถึงมี ceiling?

Pipeline นี้มีข้อจำกัด 2 ชั้น:
1. **BLIP generate EN caption** — อาจ miss cultural context หรือ Thai-specific objects
2. **Google Translate** — อาจแปลผิด context หรือ informal ไม่พอ

---

## 1. 🤖 Upgrade Vision-Language Model

### BLIP-2 (แนะนำสุด)
```python
# ใช้ BLIP-2 แทน BLIP-large
from transformers import Blip2Processor, Blip2ForConditionalGeneration

processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b",
    torch_dtype=torch.float16
).to("cuda")
```
คาดว่าเพิ่ม BLEU ได้ **+5–8%**

---

## 2. 🌐 Upgrade Translation Model

### NLLB-200 (Meta) — Thai-specific
```python
from transformers import pipeline

translator = pipeline(
    "translation",
    model="facebook/nllb-200-distilled-600M",
    src_lang="eng_Latn",
    tgt_lang="tha_Thai",
    device=0,
)
result = translator("a dog playing in the park", max_length=100)
```
ดีกว่า Google Translate สำหรับภาษาไทยโดยเฉพาะ

---

## 3. 🎯 Fine-tune บน Thai Captions

ถ้ามี dataset ภาษาไทย เช่น MSCOCO-TH หรือ Thai Flickr:
```bash
# Fine-tune BLIP บน Thai image-caption pairs
python scripts/finetune_blip.py \
    --train-json data/thai_captions.json \
    --epochs 5
```

---

## 4. 📐 Prompt Engineering

```python
# แทนที่ generate แบบ unconditional
# เพิ่ม conditional prompt ให้ BLIP
inputs = processor(
    images=image,
    text="a photograph showing",   # ← prompt
    return_tensors="pt"
).to(device)
```

---

## 5. 🔀 Ensemble Captions

```python
# สร้าง N captions แล้วเลือกที่ดีที่สุด
out = model.generate(
    **inputs,
    num_beams=5,
    num_return_sequences=3,    # ← return 3 candidates
    max_new_tokens=60,
)
# เลือก caption ที่มี avg log-prob สูงสุด
```

---

## Priority Roadmap

| Priority | วิธี | Effort | Expected BLEU Gain |
|----------|------|--------|--------------------|
| 🥇 | BLIP-2 แทน BLIP-large | ต่ำ | +5–8% |
| 🥇 | NLLB-200 แทน Google Translate | ต่ำ | +3–5% |
| 🥈 | Prompt engineering | ต่ำ | +1–2% |
| 🥈 | Ensemble 3 captions | กลาง | +2–3% |
| 🥉 | Fine-tune บน Thai captions | สูง | +10–15% |
