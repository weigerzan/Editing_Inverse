import os
import csv
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class LAION(Dataset):
    """
    PyTorch Dataset 封装：
    读取本地 LAION 数据集
    metadata.csv + images 文件夹
    """
    def __init__(self, data_root, target_res=1024, transform=None):
        """
        Args:
            data_root (str): 数据集根目录，例如 /nas/datasets/zjw/DP_tradeoff/coco_100_for_inversion_512
            target_res (int): 输出图像分辨率
            transform (callable, optional): torchvision transform，可覆盖默认
        """
        self.image_dir = os.path.join(data_root, "images")
        meta_path = os.path.join(data_root, "metadata.csv")

        # 读取 metadata
        self.samples = []
        with open(meta_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append(row)

        # 默认 transform
        if transform is None:
            self.transform = transforms.Compose([
                # transforms.Resize((target_res, target_res)),
                transforms.ToTensor(),          # 0-1
                # transforms.Normalize([0.5]*3, [0.5]*3)  # [-1,1]
            ])
        else:
            self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = os.path.join(self.image_dir, sample["saved_filename"])
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        caption = sample["caption"]
        metadata = {
            "image_id": sample["image_id"],
            "orig_filename": sample["orig_filename"],
            "saved_filename": sample["saved_filename"],
            "orig_width": int(float(sample["orig_width"])),
            "orig_height": int(float(sample["orig_height"])),
        }

        return {
            "image": image,
            "caption": caption,
            "metadata": metadata
        }


if __name__ == "__main__":
    dataset = LAION(data_root="/nas/datasets/zjw/Edit_inverse/Laion_1k_100imgs")
    print(dataset[0])
    image = dataset[0]["image"]
    image = Image.fromarray((image.permute(1, 2, 0).numpy() * 255).astype('uint8'))
    image.save('test.png')