"""
pipeline.py
-----------
Entry point — รัน Thai Image Captioning pipeline ทั้งหมด

Usage:
    # รัน 2 stages ครบ
    python src/pipeline.py

    # รัน BLIP inference เท่านั้น
    python src/pipeline.py --stage caption

    # รันแค่ translate (มี EN checkpoint แล้ว)
    python src/pipeline.py --stage translate

    # custom paths
    python src/pipeline.py --test-path /path/to/images --sample-sub /path/to/sample.csv
"""

import argparse
import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Default Kaggle paths ──────────────────────────────────────────────────────
KAGGLE_BASE = "/kaggle/input/competitions/super-ai-engineer-ss-6-word-segmentation"
TEST_PATH   = f"{KAGGLE_BASE}/test/test"
SAMPLE_SUB  = f"{KAGGLE_BASE}/sample_submission.csv"
OUTPUT_EN   = "outputs/submissions/submission_blip_en.csv"
OUTPUT_TH   = "outputs/submissions/submission_blip_th.csv"


def run_caption_stage(test_path: str, sample_sub: str) -> None:
    from caption import get_device, load_model, build_image_index, run_blip_inference

    device     = get_device()
    processor, model = load_model(device)
    image_idx  = build_image_index(test_path)

    logger.info(f"Found {len(image_idx)} test images")

    run_blip_inference(
        processor=processor,
        model=model,
        device=device,
        image_idx=image_idx,
        sample_sub_path=sample_sub,
        output_en_path=OUTPUT_EN,
    )


def run_translate_stage(sample_sub: str) -> None:
    from translate import translate_en_to_th

    if not os.path.exists(OUTPUT_EN):
        raise FileNotFoundError(f"EN checkpoint not found: {OUTPUT_EN}\nRun --stage caption first")

    translate_en_to_th(
        en_csv_path=OUTPUT_EN,
        output_th_path=OUTPUT_TH,
        sample_sub_path=sample_sub,
    )


def run_validate(output_th: str = OUTPUT_TH) -> None:
    from validate import check_submission
    check_submission(output_th)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Thai Image Captioning Pipeline")
    parser.add_argument("--stage", choices=["caption", "translate", "all"], default="all")
    parser.add_argument("--test-path",  default=TEST_PATH,  help="โฟลเดอร์รูปภาพ test")
    parser.add_argument("--sample-sub", default=SAMPLE_SUB, help="path sample_submission.csv")
    args = parser.parse_args()

    os.makedirs("outputs/submissions", exist_ok=True)
    os.makedirs("outputs/figures",     exist_ok=True)

    if args.stage in ("caption", "all"):
        logger.info("🖼️  Stage 1: BLIP Image Captioning...")
        run_caption_stage(args.test_path, args.sample_sub)

    if args.stage in ("translate", "all"):
        logger.info("🌐 Stage 2: Translating EN → TH...")
        run_translate_stage(args.sample_sub)

    logger.info("✅ Validating submission...")
    run_validate()

    logger.info(f"🏁 Done! Submit: {OUTPUT_TH}")
