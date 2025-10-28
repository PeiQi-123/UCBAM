import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os
import time
from tqdm import tqdm
import numpy as np
import torchvision.transforms as transforms
import torch.nn.functional as F
import pandas as pd
from datetime import datetime
import random
import logging
from sklearn.metrics import precision_score, recall_score, f1_score
import shutil

# 从其他文件导入
from dataset import TunnelCrackDataset
from UNet_v2 import UNetV2
from postprocess import CrackPostProcessor


# 配置参数
class Config:
    data_root = r"/root/UCBAM/U-Net_v2-master/unet_v2/归档"
    batch_size = 16
    num_epochs = 200
    learning_rate = 2e-4
    img_size = 256
    num_workers = 4
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    save_dir = './checkpoints6-cbam-small'

    # 配置
    base_channels = 16  # 使用更小的基础通道数
    use_data_augmentation = True
    use_structure_loss = False
    use_multi_scale_output = True
    use_cbam = True
    use_postprocess = False  # 暂时禁用后处理，避免验证错误
    normalize_mean = [0.485, 0.456, 0.406]
    normalize_std = [0.229, 0.224, 0.225]

    # 后处理参数
    postprocess_params = {
        'opening_kernel_size': 2,
        'min_area': 3,
        'max_connect_distance': 15,
        'max_angle_diff': 45
    }

    # 调整早停机制
    patience = 50
    min_delta = 5e-5
    # 结果保存配置
    save_interval_metrics = 20
    save_interval_visualization = 20
    num_visualization_samples = 16
    log_level = logging.INFO
    resume_from_checkpoint = None  # 设置为None从头开始


# 设置随机种子确保可复现性
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


config = Config()
set_seed()  # 初始化随机种子


# 改进的结构损失函数
def improved_structure_loss(pred, mask):
    """
    改进的结构损失函数，更适合小目标
    """
    # 确保pred和mask尺寸一致
    if mask.shape[-1] != pred.shape[-1]:
        pred = F.interpolate(pred, size=mask.shape[-2:], mode='bilinear', align_corners=False)

    # 更温和的权重图
    weit = 1 + 3 * torch.abs(F.avg_pool2d(mask, kernel_size=15, stride=1, padding=7) - mask)

    # 加权BCE损失
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    # Dice损失替代IoU损失（对小目标更友好）
    pred_sigmoid = torch.sigmoid(pred)
    smooth = 1e-6
    intersection = (pred_sigmoid * mask * weit).sum(dim=(2, 3))
    union = (pred_sigmoid * weit).sum(dim=(2, 3)) + (mask * weit).sum(dim=(2, 3))
    dice_loss = 1 - (2. * intersection + smooth) / (union + smooth)

    return wbce.mean() + dice_loss.mean()


class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, smooth=1e-6):
        super().__init__()
        self.alpha = alpha  # FP权重（假阳性惩罚）
        self.beta = beta  # FN权重（假阴性惩罚）
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)

        # 计算TP, FP, FN
        tp = (pred * target).sum()
        fp = (pred * (1 - target)).sum()
        fn = ((1 - pred) * target).sum()

        # Tversky系数
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)

        return 1 - tversky


# 改进的混合损失函数（备用）
class ImprovedMixedLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.4, gamma=0.3, focal_gamma=2.0, pos_weight=30.0):
        super().__init__()
        self.alpha = alpha  # BCE权重
        self.beta = beta  # Dice权重
        self.gamma = gamma  # Focal权重
        self.focal_gamma = focal_gamma
        self.pos_weight = pos_weight  # 正样本权重

    def dice_loss(self, pred, target):
        """带平滑项的Dice Loss"""
        pred = torch.sigmoid(pred)
        smooth = 1e-6
        intersection = (pred * target).sum()
        dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
        return 1 - dice

    def focal_loss(self, pred, target):
        """改进的Focal Loss，更关注难样本"""
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pred_prob = torch.sigmoid(pred)
        p_t = pred_prob * target + (1 - pred_prob) * (1 - target)
        focal_loss = ((1 - p_t) ** self.focal_gamma) * bce_loss
        return focal_loss.mean()

    def forward(self, pred, target):
        # 确保pos_weight在正确设备上
        bce = F.binary_cross_entropy_with_logits(
            pred, target,
            pos_weight=torch.tensor([self.pos_weight], device=pred.device)
        )
        dice = self.dice_loss(pred, target)
        focal = self.focal_loss(pred, target)
        return self.alpha * bce + self.beta * dice + self.gamma * focal


# 改进的评估指标计算（支持后处理）
def calculate_metrics_accumulative(pred, target, metrics_dict, apply_postprocess=False, postprocessor=None):
    """累积计算多批次指标，支持后处理"""
    if apply_postprocess and postprocessor is not None:
        # 应用后处理
        binary_pred = (torch.sigmoid(pred) > 0.5).float()
        processed_pred = postprocessor.postprocess(binary_pred)
        pred_binary = processed_pred.to(pred.device)
    else:
        pred_prob = torch.sigmoid(pred)
        pred_binary = (pred_prob > 0.5).float()

    # 计算像素级指标
    tp = (pred_binary * target).sum()
    fp = (pred_binary * (1 - target)).sum()
    fn = ((1 - pred_binary) * target).sum()
    tn = ((1 - pred_binary) * (1 - target)).sum()

    # 计算图像级指标（展平为一维）
    pred_flat = pred_binary.view(-1).cpu().numpy()
    target_flat = target.view(-1).cpu().numpy()

    # 累积指标
    metrics_dict['tp'] += tp.item()
    metrics_dict['fp'] += fp.item()
    metrics_dict['fn'] += fn.item()
    metrics_dict['tn'] += tn.item()
    metrics_dict['pred_flat'].extend(pred_flat)
    metrics_dict['target_flat'].extend(target_flat)


def get_final_metrics(metrics_dict):
    """计算最终评估指标（IoU、Dice、Precision、Recall、F1）"""
    tp = metrics_dict['tp']
    fp = metrics_dict['fp']
    fn = metrics_dict['fn']
    tn = metrics_dict['tn']

    # 像素级指标
    iou = tp / (tp + fp + fn + 1e-6)
    dice = 2 * tp / (2 * tp + fp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn + 1e-6) if (tp + fn) > 0 else 0

    # 样本级指标（使用sklearn计算）
    if len(metrics_dict['target_flat']) > 0:
        f1 = f1_score(
            metrics_dict['target_flat'],
            metrics_dict['pred_flat'],
            zero_division=0
        )
    else:
        f1 = 0

    return {
        'iou': iou,
        'dice': dice,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def check_label_distribution(dataset):
    """检查并分析标签分布"""
    total_pixels = 0
    crack_pixels = 0
    crack_samples = 0  # 包含裂缝的样本数

    print("检查标签分布...")
    for i in range(min(10, len(dataset))):  # 检查前10个样本
        _, mask, filename = dataset[i]
        mask_np = mask.squeeze().numpy()

        has_crack = np.any(mask_np == 1)
        if has_crack:
            crack_samples += 1

        unique, counts = np.unique(mask_np, return_counts=True)
        total = mask_np.size
        crack_ratio = counts[1] / total if len(unique) > 1 else 0

        print(f"  {filename}: 背景{counts[0] / total:.3f}, 裂缝{crack_ratio:.3f}")

        total_pixels += total
        crack_pixels += counts[1] if len(unique) > 1 else 0

    overall_ratio = crack_pixels / total_pixels
    sample_ratio = crack_samples / min(10, len(dataset))
    print(f"总体裂缝像素比例: {overall_ratio:.4f} ({overall_ratio * 100:.2f}%)")
    print(f"含裂缝样本比例 (前10个): {sample_ratio:.2f}")
    return overall_ratio


def save_training_metrics(train_losses, val_losses, val_metrics_list, save_dir, epoch):
    """保存训练指标到CSV并生成可视化图表"""
    # 提取各类指标
    val_ious = [m['iou'] for m in val_metrics_list]
    val_dices = [m['dice'] for m in val_metrics_list]
    val_precisions = [m['precision'] for m in val_metrics_list]
    val_recalls = [m['recall'] for m in val_metrics_list]
    val_f1s = [m['f1'] for m in val_metrics_list]

    # 保存到CSV
    metrics_df = pd.DataFrame({
        'epoch': range(1, len(train_losses) + 1),
        'train_loss': train_losses,
        'val_loss': val_losses,
        'val_iou': val_ious,
        'val_dice': val_dices,
        'val_precision': val_precisions,
        'val_recall': val_recalls,
        'val_f1': val_f1s
    })

    metrics_path = os.path.join(save_dir, 'training_metrics.csv')
    metrics_df.to_csv(metrics_path, index=False)
    logging.info(f"训练指标已保存到: {metrics_path}")

    # 生成可视化图表
    plt.figure(figsize=(18, 10))

    # 损失曲线
    plt.subplot(2, 3, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Loss Curve')
    plt.grid(True)

    # IoU曲线
    plt.subplot(2, 3, 2)
    plt.plot(val_ious, marker='o', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('IoU')
    plt.title('Validation IoU')
    plt.grid(True)

    # Dice曲线
    plt.subplot(2, 3, 3)
    plt.plot(val_dices, marker='o', color='blue')
    plt.xlabel('Epoch')
    plt.ylabel('Dice')
    plt.title('Validation Dice')
    plt.grid(True)

    # Precision曲线
    plt.subplot(2, 3, 4)
    plt.plot(val_precisions, marker='o', color='purple')
    plt.xlabel('Epoch')
    plt.ylabel('Precision')
    plt.title('Validation Precision')
    plt.grid(True)

    # Recall曲线
    plt.subplot(2, 3, 5)
    plt.plot(val_recalls, marker='o', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Recall')
    plt.title('Validation Recall')
    plt.grid(True)

    # F1曲线
    plt.subplot(2, 3, 6)
    plt.plot(val_f1s, marker='o', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.title('Validation F1')
    plt.grid(True)

    plt.tight_layout()

    # 保存图表
    chart_path = os.path.join(save_dir, 'training_metrics.png')
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"训练图表已更新: {chart_path}")


def visualize_validation_results(model, val_loader, device, save_dir, epoch, num_samples=16, postprocessor=None):
    """可视化验证结果，支持后处理"""
    model.eval()

    # 收集样本
    images_list, masks_list, preds_list, postprocessed_list, names_list = [], [], [], [], []

    with torch.no_grad():
        for images, masks, names in val_loader:
            if len(images_list) >= num_samples:
                break

            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images, apply_postprocess=False)  # 先获取原始输出
            # 多尺度输出处理：使用最后一个输出进行可视化
            if isinstance(outputs, list):
                pred_output = outputs[-1]  # 使用最深层的输出进行可视化
            else:
                pred_output = outputs

            preds = torch.sigmoid(pred_output)

            # 应用后处理 - 暂时禁用，避免错误
            # if postprocessor is not None:
            #     binary_preds = (preds > 0.5).float()
            #     postprocessed = []
            #     for i in range(binary_preds.shape[0]):
            #         processed = postprocessor.postprocess(binary_preds[i])
            #         postprocessed.append(processed)
            #     postprocessed = torch.stack(postprocessed)
            # else:
            postprocessed = preds  # 直接使用原始预测

            # 添加到列表
            for i in range(min(len(images), num_samples - len(images_list))):
                images_list.append(images[i].cpu())
                masks_list.append(masks[i].cpu())
                preds_list.append(preds[i].cpu())
                postprocessed_list.append(postprocessed[i].cpu())
                names_list.append(names[i])

    # 创建可视化图表（增加后处理结果列）
    n_cols = 4
    n_rows = (num_samples + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols * 4, figsize=(8 * n_cols, 2.5 * n_rows))

    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for idx in range(num_samples):
        if idx >= len(images_list):
            break

        row = idx // n_cols
        col_start = (idx % n_cols) * 4

        # 原始图像
        img = images_list[idx].permute(1, 2, 0).numpy()
        img = (img - img.min()) / (img.max() - img.min())  # 反归一化
        axes[row, col_start].imshow(img)
        axes[row, col_start].set_title(f'{names_list[idx]}\nOriginal')
        axes[row, col_start].axis('off')

        # 真实掩码
        mask = masks_list[idx].squeeze().numpy()
        axes[row, col_start + 1].imshow(mask, cmap='gray')
        axes[row, col_start + 1].set_title('Ground Truth')
        axes[row, col_start + 1].axis('off')

        # 原始预测结果
        pred = preds_list[idx].squeeze().numpy()
        pred_binary = pred > 0.5
        axes[row, col_start + 2].imshow(pred, cmap='hot', vmin=0, vmax=1)
        axes[row, col_start + 2].set_title(
            f'Raw Prediction\n(IoU: {calculate_iou(mask, pred_binary):.3f})'
        )
        axes[row, col_start + 2].axis('off')

        # 后处理结果（暂时显示原始预测）
        postprocessed = postprocessed_list[idx].squeeze().numpy()
        postprocessed_binary = postprocessed > 0.5
        axes[row, col_start + 3].imshow(postprocessed, cmap='hot', vmin=0, vmax=1)
        axes[row, col_start + 3].set_title(
            f'Postprocessed\n(IoU: {calculate_iou(mask, postprocessed_binary):.3f})'
        )
        axes[row, col_start + 3].axis('off')

    # 隐藏多余子图
    for idx in range(len(images_list), n_rows * n_cols):
        row = idx // n_cols
        col_start = (idx % n_cols) * 4
        for j in range(4):
            axes[row, col_start + j].axis('off')

    plt.suptitle(f'Validation Results - Epoch {epoch}', fontsize=16, y=0.98)
    plt.tight_layout()

    # 保存可视化结果
    vis_path = os.path.join(save_dir, f'validation_results_epoch_{epoch}.png')
    plt.savefig(vis_path, dpi=150, bbox_inches='tight')
    plt.close()
    logging.info(f"验证结果可视化已保存: {vis_path}")


def calculate_iou(mask_true, mask_pred):
    """计算单个样本的IoU"""
    intersection = np.logical_and(mask_true, mask_pred).sum()
    union = np.logical_or(mask_true, mask_pred).sum()
    return intersection / (union + 1e-6)


def init_logging(save_dir):
    """初始化日志系统"""
    log_path = os.path.join(save_dir, 'training.log')
    logging.basicConfig(
        level=config.log_level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )
    return log_path


def check_dataset_structure():
    """检查数据集结构"""
    paths_to_check = [
        config.data_root,
        os.path.join(config.data_root, 'JPEGImages'),
        os.path.join(config.data_root, 'SegmentationClass'),
        os.path.join(config.data_root, 'ImageSets', 'Main'),
        os.path.join(config.data_root, 'ImageSets', 'Main', 'train.txt'),
        os.path.join(config.data_root, 'ImageSets', 'Main', 'val.txt')
    ]

    logging.info("检查数据集结构:")
    all_exists = True
    for path in paths_to_check:
        exists = os.path.exists(path)
        if not exists:
            all_exists = False
        file_type = "文件" if os.path.isfile(path) else "目录" if exists else "未知"
        logging.info(f"  {path} - {file_type} - 存在: {exists}")

        if exists and os.path.isdir(path):
            files = [f for f in os.listdir(path) if not f.startswith('.')]
            logging.info(f"    包含 {len(files)} 个文件/文件夹")

    return all_exists


def train_model():
    # 设置检查点路径
    config.resume_from_checkpoint = '/root/UCBAM/U-Net_v2-master/unet_v2/checkpoints6-cbam-small/best_model.pth'

    # 初始化保存目录和日志
    os.makedirs(config.save_dir, exist_ok=True)
    log_path = init_logging(config.save_dir)
    logging.info("=== 开始训练 ===")
    logging.info(f"设备: {config.device}")
    logging.info(f"数据根目录: {config.data_root}")
    logging.info(f"日志文件: {log_path}")
    logging.info(f"保存目录: {config.save_dir}")
    logging.info(f"使用后处理: {config.use_postprocess}")

    # 在模型初始化之前检查检查点
    start_epoch = 0
    best_val_iou = 0.0
    best_val_iou_postprocessed = 0.0

    # 如果有检查点，先加载状态
    checkpoint = None
    if config.resume_from_checkpoint and os.path.exists(config.resume_from_checkpoint):
        checkpoint = torch.load(config.resume_from_checkpoint, map_location=config.device)
        logging.info(f"✅ 找到检查点: {config.resume_from_checkpoint}")
        logging.info(f"检查点中的epoch: {checkpoint['epoch']}")
        logging.info(f"检查点中的最佳IoU: {checkpoint['metrics']['iou']:.4f}")
        if 'metrics_postprocessed' in checkpoint and checkpoint['metrics_postprocessed'] is not None:
            logging.info(f"检查点中的最佳后处理IoU: {checkpoint['metrics_postprocessed']['iou']:.4f}")

    # 检查数据集结构
    if not check_dataset_structure():
        logging.error("❌ 数据集结构不完整！")
        return

    # 准备数据加载器
    logging.info("准备数据加载器...")

    # 增强的数据增强
    def get_train_transforms():
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # 降低增强强度
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        ])

    try:
        train_dataset = TunnelCrackDataset(
            config.data_root,
            split='train',
            img_size=config.img_size,
            transform=get_train_transforms() if config.use_data_augmentation else None,
            normalize_mean=config.normalize_mean,
            normalize_std=config.normalize_std
        )

        val_dataset = TunnelCrackDataset(
            config.data_root,
            split='val',
            img_size=config.img_size,
            transform=None,
            normalize_mean=config.normalize_mean,
            normalize_std=config.normalize_std
        )

        logging.info(f"训练集样本数: {len(train_dataset)}")
        logging.info(f"验证集样本数: {len(val_dataset)}")

        # 为验证集禁用多进程加载以避免潜在问题
        val_num_workers = 0 if os.name == 'nt' else config.num_workers

        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=True,
            drop_last=True  # 丢弃最后一个不完整批次
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=val_num_workers,
            pin_memory=True
        )

    except Exception as e:
        logging.error(f"❌ 数据加载失败: {e}", exc_info=True)
        return

    # 检查标签分布
    crack_ratio = check_label_distribution(train_dataset)

    # 标签分布异常警告
    if crack_ratio > 0.8 or crack_ratio < 0.001:
        logging.warning(f"⚠️ 警告: 裂缝像素比例异常 ({crack_ratio:.4f})，可能标签存在问题")
        logging.warning("建议检查标注图像是否正确")

    # 初始化模型
    logging.info("初始化轻量级模型...")
    try:
        model = UNetV2(
            n_classes=1,
            base_channels=config.base_channels,  # 使用配置的基础通道数
            deep_supervision=config.use_multi_scale_output,
            pretrained_path=None,
            use_cbam=config.use_cbam,
            use_postprocess=config.use_postprocess
        )
        model = model.to(config.device)

        # 加载模型状态
        if checkpoint is not None:
            model.load_state_dict(checkpoint['model_state_dict'])
            start_epoch = checkpoint['epoch'] + 1  # 从下一轮开始
            best_val_iou = checkpoint['metrics']['iou']
            if 'metrics_postprocessed' in checkpoint and checkpoint['metrics_postprocessed'] is not None:
                best_val_iou_postprocessed = checkpoint['metrics_postprocessed']['iou']
            logging.info(f"✅ 成功加载检查点，从 epoch {start_epoch} 继续训练")
            logging.info(f"之前最佳 IoU: {best_val_iou:.4f}")
            logging.info(f"之前最佳后处理 IoU: {best_val_iou_postprocessed:.4f}")

        # 打印模型参数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logging.info(f"模型参数量: 总参数 {total_params:,}, 可训练参数 {trainable_params:,}")

    except Exception as e:
        logging.error(f"❌ 模型初始化失败: {e}", exc_info=True)
        return

    # 初始化后处理器
    postprocessor = None
    if config.use_postprocess:
        postprocessor = CrackPostProcessor(**config.postprocess_params)
        logging.info("后处理器已初始化")

    # 损失函数选择 - 使用改进的结构损失
    if config.use_structure_loss:
        criterion = TverskyLoss(alpha=0.6, beta=0.4)
        logging.info("使用Tversky损失函数 (alpha=0.6, beta=0.4)")
        logging.info(f"当前裂缝比例: {crack_ratio * 100:.2f}%")
    else:
        # 根据裂缝比例动态调整损失权重
        if crack_ratio < 0.02:  # 裂缝比例极低
            criterion = TverskyLoss(alpha=0.5, beta=0.5)
            logging.info("使用Tversky损失函数 (alpha=0.4, beta=0.6)")
            logging.info(f"当前裂缝比例: {crack_ratio * 100:.2f}%")
        else:
            criterion = ImprovedMixedLoss(alpha=0.3, beta=0.4, gamma=0.3, focal_gamma=2.0, pos_weight=30.0)
            logging.info("使用改进的混合损失函数 (BCE + Dice + Focal + Pos_Weight)")

    # 使用更稳定的优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=1e-4,
        betas=(0.9, 0.999)
    )

    # 加载优化器状态
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logging.info("✅ 优化器状态已恢复")

    # 使用基于性能的学习率调度
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        patience=25,
        factor=0.7,
        min_lr=1e-5,
        verbose=True
    )

    # 训练记录
    train_losses = []
    val_losses = []
    val_metrics_list = []
    val_metrics_postprocessed_list = []  # 新增：后处理后的指标

    # 如果从检查点恢复，加载之前的训练记录
    if checkpoint is not None:
        if 'train_losses' in checkpoint:
            train_losses = checkpoint['train_losses']
            val_losses = checkpoint['val_losses']
            val_metrics_list = checkpoint['val_metrics_list']
            if 'val_metrics_postprocessed_list' in checkpoint:
                val_metrics_postprocessed_list = checkpoint['val_metrics_postprocessed_list']
            logging.info(f"✅ 训练历史已恢复: {len(train_losses)} 个epoch记录")

    no_improve_epochs = 0  # 早停计数器

    # 记录训练开始时间
    start_time = time.time()
    logging.info(f"开始训练... 从epoch {start_epoch}开始")

    for epoch in range(start_epoch, config.num_epochs):
        # 训练阶段
        model.train()
        epoch_train_loss = 0
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{config.num_epochs} [Train]')

        for images, masks, _ in train_bar:
            images = images.to(config.device, non_blocking=True)
            masks = masks.to(config.device, non_blocking=True)

            # 前向传播（训练时不使用后处理）
            outputs = model(images, apply_postprocess=False)

            # 多尺度输出处理
            if config.use_multi_scale_output and isinstance(outputs, list):
                # 对多个输出计算损失
                total_loss = 0
                for output in outputs:
                    # 调整输出尺寸以匹配真值mask
                    if output.shape[-2:] != masks.shape[-2:]:
                        output_resized = F.interpolate(output, size=masks.shape[-2:], mode='bilinear',
                                                       align_corners=False)
                        total_loss += criterion(output_resized, masks)
                    else:
                        total_loss += criterion(output, masks)
                loss = total_loss / len(outputs)
            else:
                # 单输出
                loss = criterion(outputs, masks)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪
            optimizer.step()

            epoch_train_loss += loss.item()
            train_bar.set_postfix(loss=loss.item())

        avg_train_loss = epoch_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # 验证阶段
        model.eval()
        epoch_val_loss = 0
        val_metrics = {
            'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0,
            'pred_flat': [], 'target_flat': []
        }
        val_metrics_postprocessed = {
            'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0,
            'pred_flat': [], 'target_flat': []
        }
        val_bar = tqdm(val_loader, desc=f'Epoch {epoch + 1}/{config.num_epochs} [Val]')

        with torch.no_grad():
            for images, masks, _ in val_bar:
                images = images.to(config.device, non_blocking=True)
                masks = masks.to(config.device, non_blocking=True)

                outputs = model(images, apply_postprocess=False)

                # 多尺度输出处理：验证时使用最后一个输出
                if isinstance(outputs, list):
                    val_output = outputs[-1]
                else:
                    val_output = outputs

                loss = criterion(val_output, masks)
                epoch_val_loss += loss.item()

                # 累积计算原始指标
                calculate_metrics_accumulative(val_output, masks, val_metrics,
                                               apply_postprocess=False, postprocessor=None)

                # 暂时禁用后处理指标计算，避免错误
                # if config.use_postprocess:
                #     calculate_metrics_accumulative(val_output, masks, val_metrics_postprocessed,
                #                                    apply_postprocess=True, postprocessor=postprocessor)

                val_bar.set_postfix(loss=loss.item())

        # 计算最终指标
        avg_val_loss = epoch_val_loss / len(val_loader)
        val_metrics = get_final_metrics(val_metrics)

        # 暂时禁用后处理指标，使用原始指标
        val_metrics_postprocessed = val_metrics.copy()

        val_losses.append(avg_val_loss)
        val_metrics_list.append(val_metrics)
        val_metrics_postprocessed_list.append(val_metrics_postprocessed)

        # 学习率调整 - 基于最佳IoU
        current_iou = val_metrics['iou']  # 使用原始IoU
        scheduler.step(current_iou)
        current_lr = optimizer.param_groups[0]['lr']

        # 打印 epoch 信息
        log_message = (
            f'Epoch {epoch + 1}/{config.num_epochs}: '
            f'Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, '
            f'Raw IoU: {val_metrics["iou"]:.4f}, Raw Dice: {val_metrics["dice"]:.4f}, '
            f'LR: {current_lr:.2e}, Best IoU: {best_val_iou:.4f}'
        )

        if config.use_postprocess:
            log_message += (
                f', Post IoU: {val_metrics_postprocessed["iou"]:.4f}, '
                f'Post Dice: {val_metrics_postprocessed["dice"]:.4f}, '
                f'Best Post IoU: {best_val_iou_postprocessed:.4f}'
            )

        logging.info(log_message)

        # 每20轮保存指标和图表
        if (epoch + 1) % config.save_interval_metrics == 0 or (epoch + 1) == config.num_epochs:
            save_training_metrics(train_losses, val_losses, val_metrics_list, config.save_dir, epoch + 1)

        # 每20轮保存可视化结果
        if (epoch + 1) % config.save_interval_visualization == 0 or (epoch + 1) == config.num_epochs:
            visualize_validation_results(
                model, val_loader, config.device,
                config.save_dir, epoch + 1,
                config.num_visualization_samples,
                postprocessor if config.use_postprocess else None
            )

        # 保存最佳模型（基于原始IoU，避免后处理问题）
        current_iou = val_metrics['iou']
        if current_iou > best_val_iou + config.min_delta:
            best_val_iou = current_iou
            best_val_iou_postprocessed = current_iou  # 同步更新
            no_improve_epochs = 0  # 重置早停计数器

            # 删除之前的最佳模型（如果存在）
            best_model_path = os.path.join(config.save_dir, 'best_model.pth')
            if os.path.exists(best_model_path):
                os.remove(best_model_path)
                logging.info("删除之前的最佳模型")

            # 保存新的最佳模型（包含训练历史）
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_val_loss,
                'metrics': val_metrics,
                'metrics_postprocessed': val_metrics_postprocessed,
                'train_losses': train_losses,  # 新增：保存训练历史
                'val_losses': val_losses,  # 新增：保存验证历史
                'val_metrics_list': val_metrics_list,  # 新增：保存指标历史
                'val_metrics_postprocessed_list': val_metrics_postprocessed_list,  # 新增
                'config': config.__dict__
            }, best_model_path)
            logging.info(f"🚀 保存最佳模型，验证IoU: {best_val_iou:.4f}")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= config.patience:
                logging.info(f"早停机制触发: {no_improve_epochs}个epoch未改善")
                logging.info(f"最终最佳验证IoU: {best_val_iou:.4f}")
                break  # 终止训练

        # 每50轮输出训练状态
        if (epoch + 1) % 50 == 0:
            logging.info(
                f"训练进度: {epoch + 1}/{config.num_epochs}, 当前最佳验证IoU: {best_val_iou:.4f}")

    # 计算总训练时间
    total_time = time.time() - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    logging.info(f"训练总时间: {int(hours)}h {int(minutes)}m {int(seconds)}s")

    # 最终保存训练指标
    save_training_metrics(train_losses, val_losses, val_metrics_list, config.save_dir, config.num_epochs)

    logging.info(f"训练完成! 最佳原始验证IoU: {best_val_iou:.4f}")
    if config.use_postprocess:
        logging.info(f"训练完成! 最佳后处理验证IoU: {best_val_iou_postprocessed:.4f}")


if __name__ == "__main__":
    train_model()