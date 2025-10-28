import torch
import torch.nn as nn
import torch.nn.functional as F
from UNet_v2 import UNetV2
# 改进的损失函数 - 针对类别不平衡调整权重
class MixedLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.2, gamma=0.1, focal_gamma=2.0):
        super().__init__()
        self.alpha = alpha  # BCE权重
        self.beta = beta  # Dice权重
        self.gamma = gamma  # Focal权重
        self.focal_gamma = focal_gamma
        self.bce = nn.BCEWithLogitsLoss()

    def dice_loss(self, pred, target):
        """Dice Loss"""
        pred = torch.sigmoid(pred)
        smooth = 1e-6
        intersection = (pred * target).sum()
        dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
        return 1 - dice

    def focal_loss(self, pred, target):
        """Focal Loss for class imbalance"""
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pred_prob = torch.sigmoid(pred)
        p_t = pred_prob * target + (1 - pred_prob) * (1 - target)
        focal_loss = ((1 - p_t) ** self.focal_gamma) * bce_loss
        return focal_loss.mean()

    def forward(self, pred, target):
        bce = self.bce(pred, target)
        dice = self.dice_loss(pred, target)
        focal = self.focal_loss(pred, target)
        return self.alpha * bce + self.beta * dice + self.gamma * focal
