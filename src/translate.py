"""
translate.py
------------
แปล English captions → Thai ด้วย Google Translate
พร้อม retry logic, checkpoint และ resume
"""

import os
import time

import pandas as pd
from deep_translator import GoogleTranslator
from tqdm import tqdm

FALLBACK_TH = "ภาพถ่ายแสดงวัตถุหรือสถานที่"
MAX_RETRIES = 3
RETRY_DELAY = 1.0   # วินาที


def translate_en_to_th(
    en_csv_path: str,
    output_th_path: str,
    sample_sub_path: str,
) -> pd.DataFrame:
    """
    แปล caption EN → TH จาก checkpoint CSV พร้อม resume

    Args:
        en_csv_path:     path ไฟล์ CSV ที่มี caption_en (จาก BLIP)
        output_th_path:  path บันทึกผลลัพธ์ TH
        sample_sub_path: path ไฟล์ sample_submission.csv (สำหรับ image_id ครบชุด)

    Returns:
        DataFrame ที่มี image_id + caption (ภาษาไทย)
    """
    df_sample = pd.read_csv(sample_sub_path)
    df_en     = pd.read_csv(en_csv_path)

    # Resume ถ้ามี checkpoint
    if os.path.exists(output_th_path):
        done_df     = pd.read_csv(output_th_path)
        results_th  = done_df.set_index("image_id")["caption"].to_dict()
        done_th_ids = {k for k, v in results_th.items() if str(v) not in ("", "nan")}
        print(f"▶️  Resuming translation: {len(done_th_ids)} done")
    else:
        results_th  = {}
        done_th_ids = set()

    translator = GoogleTranslator(source="en", target="th")

    for _, row in tqdm(df_en.iterrows(), total=len(df_en), desc="Translating EN→TH"):
        img_id = int(row["image_id"])
        if img_id in done_th_ids:
            continue

        en_cap = str(row.get("caption_en", "")).strip()
        if not en_cap or en_cap == "nan":
            results_th[img_id] = FALLBACK_TH
            continue

        results_th[img_id] = _translate_with_retry(translator, en_cap, img_id)

        # Checkpoint ทุก 200 ภาพ
        if len(results_th) % 200 == 0:
            _save_th_checkpoint(df_sample, results_th, output_th_path)

    # Final save
    df_out = df_sample[["image_id"]].copy()
    df_out["caption"] = df_out["image_id"].map(results_th).fillna(FALLBACK_TH)
    df_out.to_csv(output_th_path, index=False)

    print(f"\n✅ Translation done! → {output_th_path}")
    print(f"   Empty captions: {(df_out['caption'] == '').sum()}")
    return df_out


def _translate_with_retry(
    translator: GoogleTranslator,
    text: str,
    img_id: int,
) -> str:
    """แปลข้อความ พร้อม retry 3 ครั้งถ้า error"""
    for attempt in range(MAX_RETRIES):
        try:
            result = translator.translate(text)
            return result if result else FALLBACK_TH
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                print(f"  ⚠️ id={img_id} failed after {MAX_RETRIES} retries: {e}")
                return FALLBACK_TH
            time.sleep(RETRY_DELAY)
    return FALLBACK_TH


def _save_th_checkpoint(df_sample, results_th, path):
    ck = df_sample[["image_id"]].copy()
    ck["caption"] = ck["image_id"].map(results_th).fillna(FALLBACK_TH)
    ck.to_csv(path, index=False)
