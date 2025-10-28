import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import numpy as np


class TunnelCrackDataset(Dataset):
    """
    A custom dataset class for tunnel crack images and segmentation masks.
    This dataset class loads images and their corresponding segmentation masks,
    applies necessary transformations, and prepares them for training or evaluation.
    """
    def __init__(self, data_root, split='train', img_size=256, transform=None,
                 normalize_mean=[0.485, 0.456, 0.406], normalize_std=[0.229, 0.224, 0.225]):
        """
        Initialize the dataset with provided parameters.
        Args:
            data_root (str): Root directory of the dataset
            split (str): Dataset split ('train', 'val', or 'test')
            img_size (int): Target size for resizing images
            transform: Additional transformations to apply (for training data)
            normalize_mean (list): Mean values for image normalization
            normalize_std (list): Standard deviation values for image normalization
        """
        self.data_root = data_root
        self.split = split
        self.img_size = img_size
        self.transform = transform

        # 图像和掩码路径
        self.image_dir = os.path.join(data_root, 'JPEGImages')
        self.mask_dir = os.path.join(data_root, 'SegmentationClass')
        self.split_dir = os.path.join(data_root, 'ImageSets', 'Main')

        # 从txt文件读取文件名列表
        split_file = os.path.join(self.split_dir, f'{split}.txt')
        print(f"读取分割文件: {split_file}")

        with open(split_file, 'r') as f:
            self.file_names = [line.strip() for line in f.readlines()]

        print(f"{split}数据集: {len(self.file_names)} 个样本")

        # 标准化变换
        self.normalize = transforms.Normalize(mean=normalize_mean, std=normalize_std)

        # 基础变换
        self.base_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        file_name = self.file_names[idx]

        # 构建完整的文件路径
        img_path = os.path.join(self.image_dir, file_name + '.jpg')
        mask_path = os.path.join(self.mask_dir, file_name + '.png')

        # 加载图像和掩码
        try:
            image = Image.open(img_path).convert('RGB')
            mask = Image.open(mask_path)

            # 直接转换为numpy数组处理
            mask_array = np.array(mask)

            # 修正：值0是裂缝，值1是背景
            # 创建二值掩码：裂缝=1, 背景=0
            binary_mask = (mask_array == 0).astype(np.float32)  # 裂缝像素

            # 转换回PIL图像
            binary_mask_pil = Image.fromarray((binary_mask * 255).astype(np.uint8))

            # 调试信息
            '''if idx < 2:
                print(f"文件: {file_name}")
                print(f"原始掩码 - 值0(裂缝): {np.sum(mask_array == 0)} 像素")
                print(f"原始掩码 - 值1(背景): {np.sum(mask_array == 1)} 像素")
                print(f"处理后裂缝比例: {np.mean(binary_mask):.4f}")'''

        except Exception as e:
            print(f"加载图像失败: {img_path} 或 {mask_path}")
            print(f"错误: {e}")
            image = Image.new('RGB', (self.img_size, self.img_size), color='black')
            binary_mask_pil = Image.new('L', (self.img_size, self.img_size), color=0)
            return self.base_transform(image), self.base_transform(binary_mask_pil), file_name

        # 应用基础变换
        image_tensor = self.base_transform(image)
        mask_tensor = self.base_transform(binary_mask_pil)

        # 应用数据增强（仅对训练集）
        if self.transform and self.split == 'train':
            seed = torch.randint(0, 100000, (1,)).item()

            torch.manual_seed(seed)
            image_tensor = self.transform(image_tensor)

            torch.manual_seed(seed)
            mask_tensor = self.transform(mask_tensor)

        # 标准化图像
        image_tensor = self.normalize(image_tensor)

        # 确保掩码是二值的
        mask_tensor = (mask_tensor > 0.5).float()

        return image_tensor, mask_tensor, file_name