"""
validate.py
-----------
ตรวจสอบ submission และคำนวณ BLEU score บน val set
"""

import json

import pandas as pd
from sacrebleu.metrics import BLEU


def check_submission(csv_path: str) -> None:
    """ตรวจสอบความถูกต้องของ submission CSV"""
    df = pd.read_csv(csv_path)

    print("=" * 50)
    print(f"Shape           : {df.shape}")
    print(f"Columns         : {df.columns.tolist()}")
    empty = df["caption"].isna().sum() + (df["caption"] == "").sum()
    print(f"Empty captions  : {empty}")
    print(f"Total rows      : {len(df)}")
    print("=" * 50)
    print("\nSample output:")
    print(df.sample(min(5, len(df))).to_string(index=False))


def evaluate_bleu(val_json_path: str, predictions: dict[str, str]) -> float:
    """
    คำนวณ BLEU score บน validation set

    Args:
        val_json_path: path ไฟล์ capgen_v1_0_val.json
        predictions:   dict ของ image_id → predicted thai caption

    Returns:
        BLEU score (0–100)
    """
    with open(val_json_path) as f:
        ann = json.load(f)

    hyps: list[str] = []
    refs: list[list[str]] = [[], []]

    for k, caps in ann.items():
        if "val" in k and len(caps) >= 3:
            img_id = k.split("/")[-1].split(".")[0]
            pred   = predictions.get(img_id, "")
            if pred:
                hyps.append(pred)
                refs[0].append(caps[0])
                refs[1].append(caps[1])

    if not hyps:
        print("⚠️  No matching val predictions found")
        return 0.0

    bleu   = BLEU(tokenize="flores101")
    result = bleu.corpus_score(hyps, refs)
    print(f"🎯 BLEU score: {result}")
    return result.score


def bleu_upper_bound(val_json_path: str) -> None:
    """
    คำนวณ BLEU upper bound โดยใช้ reference ตัวหนึ่งเป็น prediction
    เพื่อใช้เป็น benchmark ว่า max ที่เป็นไปได้คือเท่าไหร่
    """
    with open(val_json_path) as f:
        ann = json.load(f)

    hyps: list[str] = []
    refs: list[list[str]] = [[], []]

    for k, caps in ann.items():
        if "val" in k and len(caps) >= 3:
            hyps.append(caps[0])
            refs[0].append(caps[1])
            refs[1].append(caps[2])

    bleu   = BLEU(tokenize="flores101")
    result = bleu.corpus_score(hyps, refs)
    print(f"🎯 Upper bound BLEU (ref vs ref): {result}")
    print("   (คะแนนจริงของคุณจะต่ำกว่านี้ — ใช้เป็น benchmark)")
