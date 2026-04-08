"""
caption.py
----------
BLIP model loading และ batch inference สำหรับ image captioning
"""

import os
import re
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import BlipForConditionalGeneration, BlipProcessor

MODEL_NAME = "Salesforce/blip-image-captioning-large"
BATCH_SIZE = 16   # ลดเป็น 8 ถ้า VRAM ไม่พอ


def get_device() -> str:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"✅ Device: {device}")
    if device == "cuda":
        print(f"   GPU  : {torch.cuda.get_device_name(0)}")
        print(f"   VRAM : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    return device


def load_model(device: str) -> tuple:
    """โหลด BLIP processor + model"""
    print(f"Loading {MODEL_NAME}... (~1–2 นาที ครั้งแรก)")
    processor = BlipProcessor.from_pretrained(MODEL_NAME)
    model = BlipForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    print("✅ BLIP model loaded!")
    return processor, model


def build_image_index(test_path: str) -> dict[int, str]:
    """
    สร้าง index: image_id (int) → file_path

    Args:
        test_path: โฟลเดอร์ที่มีรูปภาพ

    Returns:
        dict เช่น {1001: '/path/to/1001.jpg', ...}
    """
    idx: dict[int, str] = {}
    for p in Path(test_path).rglob("*"):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            m = re.search(r"(\d+)\.", p.name)
            if m:
                idx[int(m.group(1))] = str(p)
    return idx


def run_blip_inference(
    processor,
    model,
    device: str,
    image_idx: dict[int, str],
    sample_sub_path: str,
    output_en_path: str,
    batch_size: int = BATCH_SIZE,
) -> pd.DataFrame:
    """
    รัน BLIP inference ทุกภาพ พร้อม checkpoint และ resume

    Args:
        processor:        BlipProcessor
        model:            BlipForConditionalGeneration
        device:           'cuda' or 'cpu'
        image_idx:        image_id → file path mapping
        sample_sub_path:  path ไฟล์ sample_submission.csv
        output_en_path:   path บันทึก checkpoint CSV (EN captions)
        batch_size:       จำนวนภาพต่อ batch

    Returns:
        DataFrame ที่มี image_id + caption_en
    """
    df = pd.read_csv(sample_sub_path)

    # Resume จาก checkpoint ถ้ามี
    if os.path.exists(output_en_path):
        done_df = pd.read_csv(output_en_path)
        results_en = done_df.set_index("image_id")["caption_en"].to_dict()
        print(f"▶️  Resuming: {len(results_en)} already done")
    else:
        results_en = {}

    ids_todo = [
        int(i) for i in df["image_id"].tolist()
        if int(i) not in results_en
        or str(results_en.get(int(i), "")) in ("", "nan")
    ]
    print(f"To process: {len(ids_todo)} images")

    for i in tqdm(range(0, len(ids_todo), batch_size), desc="BLIP Captioning"):
        batch_ids = ids_todo[i : i + batch_size]
        images, valid_ids = [], []

        for img_id in batch_ids:
            path = image_idx.get(img_id)
            if path:
                try:
                    images.append(Image.open(path).convert("RGB"))
                    valid_ids.append(img_id)
                except Exception as e:
                    print(f"  ⚠️ Cannot open {path}: {e}")

        if not images:
            continue

        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=60,
                num_beams=4,
                early_stopping=True,
            )
        captions = processor.batch_decode(out, skip_special_tokens=True)

        for img_id, cap in zip(valid_ids, captions):
            results_en[img_id] = cap

        # Checkpoint ทุก 200 ภาพ
        if (i // batch_size) % max(1, 200 // batch_size) == 0:
            _save_checkpoint(df, results_en, output_en_path, col="caption_en")

    # Final save
    df_en = df.copy()
    df_en["caption_en"] = df_en["image_id"].map(results_en).fillna("a photo")
    df_en.to_csv(output_en_path, index=False)
    print(f"\n✅ BLIP done! → {output_en_path}")
    return df_en


def _save_checkpoint(df, results, path, col):
    ck = df.copy()
    ck[col] = ck["image_id"].map(results).fillna("")
    ck.to_csv(path, index=False)
