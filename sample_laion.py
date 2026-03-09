import os
import json
import random
import csv
from PIL import Image
from tqdm import tqdm

# =========================
# ✅ 用户配置（按你的服务器路径适配）
# =========================

LAION_ROOT = "/nas/datasets/LAION400M/HR1000/"
SPLIT = "imgs"          # 推荐只用 val2017 做测试
NUM_SAMPLES = 100
TARGET_RES = 1024           # 512(v1.5) / 768(v2.1) / 1024(SDXL)
SEED = 42
MIN_SIZE = 1024 # ✅ 关键：原图宽 & 高都必须 > 512
OUTPUT_DIR = "/nas/datasets/zjw/Edit_inverse/Laion_1k_100imgs"

# =========================
# ✅ 自动拼接路径
# =========================

IMAGE_DIR = os.path.join(LAION_ROOT, SPLIT)
ANNOTATION_FILE = os.path.join(
    LAION_ROOT,
    "label.json",
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
IMAGE_OUT_DIR = os.path.join(OUTPUT_DIR, "images")
os.makedirs(IMAGE_OUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(OUTPUT_DIR, "metadata.csv")

# =========================
# ✅ 读取 COCO 标注
# =========================

with open(ANNOTATION_FILE, "r") as f:
    coco = json.load(f)

# id2imginfo = {img["id"]: img for img in coco["images"]}
# print(coco.items())
id2imginfo = {}
# 一个 image 可能多个 caption -> 随机取一个
imageid2captions = {}
for caption, ann in coco.items():
    image_id = ann["imgpath"]
    # caption = ann["caption"]
    imageid2captions.setdefault(image_id, []).append(caption)
    id2imginfo[image_id] = ann

# =========================
# ✅ 只保留：原图宽 & 高都 > 512 的 image_id
# =========================

qualified_ids = []
for image_id, info in id2imginfo.items():
    # w, h = info["width"], info["height"]
    img = Image.open(info['imgpath'])
    # print(img.height)
    h = img.height
    w = img.width
    if w > MIN_SIZE and h > MIN_SIZE and image_id in imageid2captions:
        qualified_ids.append(image_id)

print(f"✅ Images with both sides > {MIN_SIZE}: {len(qualified_ids)}")

if len(qualified_ids) < NUM_SAMPLES:
    raise ValueError(
        f"❌ Not enough qualified images! "
        f"Need {NUM_SAMPLES}, but only found {len(qualified_ids)}"
    )

# =========================
# ✅ 固定随机种子并采样
# =========================

random.seed(SEED)
sampled_ids = random.sample(qualified_ids, NUM_SAMPLES)

# =========================
# ✅ 预处理函数（等比例 + center crop）
# =========================

def resize_and_center_crop(img, target):
    w, h = img.size
    scale = target / min(w, h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    img = img.resize((new_w, new_h), Image.BICUBIC)

    left = (new_w - target) // 2
    top = (new_h - target) // 2
    right = left + target
    bottom = top + target

    return img.crop((left, top, right, bottom))

# =========================
# ✅ 主处理流程
# =========================

records = []

for idx, image_id in enumerate(tqdm(sampled_ids)):
    info = id2imginfo[image_id]
    filename = info["imgpath"]
    orig_w, orig_h = info["width"], info["height"]

    image_path = os.path.join(filename)
    img = Image.open(image_path).convert("RGB")

    img_proc = resize_and_center_crop(img, TARGET_RES)

    save_name = f"{idx:04d}.png"
    save_path = os.path.join(IMAGE_OUT_DIR, save_name)
    img_proc.save(save_path)

    caption = random.choice(imageid2captions[image_id])

    records.append({
        "index": idx,
        "image_id": image_id,
        "orig_filename": filename,
        "saved_filename": save_name,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "caption": caption
    })

# =========================
# ✅ 保存 CSV 元数据（给 inversion 用）
# =========================

with open(CSV_PATH, "w", newline="", encoding="utf-8") as csvfile:
    fieldnames = records[0].keys()
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    for row in records:
        writer.writerow(row)

print("✅ Done!")
print(f"Filtered images saved to: {IMAGE_OUT_DIR}")
print(f"Metadata saved to: {CSV_PATH}")
