import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from UNet_v2 import UNetV2

# 加载训练好的模型
model_path = r"C:\Users\lying\Desktop\隧道\UCBAM\U-Net_v2-master\unet_v2\checkpoints\best_model.pth"
model = UNetV2(n_classes=1, deep_supervision=False, pretrained_path=None)

# 加载训练好的权重
checkpoint = torch.load(model_path, map_location='cpu')
if 'model_state_dict' in checkpoint:
    model.load_state_dict(checkpoint['model_state_dict'])
else:
    model.load_state_dict(checkpoint)

model.eval()
print(f"成功加载训练好的模型: {model_path}")

# 加载测试图像
image_path = r"C:\Users\lying\Desktop\隧道\归档\JPEGImages\1-06282021165948-9135.jpg"
image = Image.open(image_path).convert('RGB')
original_size = image.size
print(f"原始图像尺寸: {original_size}")

# 调整尺寸并转换为tensor
image_resized = image.resize((256, 256))
x = torch.from_numpy(np.array(image_resized)).permute(2,0,1).float() / 255.0
x = x.unsqueeze(0)

# 模型推理
with torch.no_grad():
    out = model(x)
    if isinstance(out, list):
        out = out[-1]
    prob = torch.sigmoid(out)

# 获取预测结果
probability_map = prob.squeeze().numpy()
binary_mask = (probability_map > 0.5).astype(np.float32)

print(f"概率图范围: [{probability_map.min():.3f}, {probability_map.max():.3f}]")
print(f"预测的裂缝像素比例: {binary_mask.mean():.3f}")

# 显示结果
plt.figure(figsize=(15, 5))

# 原始图像
plt.subplot(1, 3, 1)
plt.imshow(image_resized)
plt.title('原始隧道图像')
plt.axis('off')

# 概率图
plt.subplot(1, 3, 2)
plt.imshow(probability_map, cmap='hot')
plt.title('训练后模型 - 概率图')
plt.colorbar()
plt.axis('off')

# 二值分割结果
plt.subplot(1, 3, 3)
plt.imshow(binary_mask, cmap='gray')
plt.title(f'二值分割 (阈值=0.5)\n裂缝像素: {binary_mask.mean():.1%}')
plt.axis('off')

plt.tight_layout()
plt.show()

# 可选：保存预测结果
output_path = r"C:\Users\lying\Desktop\隧道\UCBAM\U-Net_v2-master\unet_v2\prediction_result.png"
plt.imsave(output_path, probability_map, cmap='hot')
print(f"预测结果已保存到: {output_path}")