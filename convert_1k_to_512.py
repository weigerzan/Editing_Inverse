import os
from PIL import Image


input_dir = "/nas/datasets/zjw/Edit_inverse/Laion_1k_100imgs/images"
output_dir = "/nas/datasets/zjw/Edit_inverse/Laion_1k_512_100imgs/images"
os.makedirs(output_dir, exist_ok=True)
for filename in os.listdir(input_dir):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)

        # 打开图像并调整大小
        with Image.open(input_path) as img:
            img_resized = img.resize((512, 512), Image.Resampling.LANCZOS)
            img_resized.save(output_path)