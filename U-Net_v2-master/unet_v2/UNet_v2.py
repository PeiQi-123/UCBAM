import torch
import torch.nn as nn
import torch.nn.functional as F
from postprocess import CrackPostProcessor, default_postprocessor


class LightweightCBAM(nn.Module):
    """轻量级CBAM模块 - 使用1x1卷积替代全连接层"""

    def __init__(self, channels, reduction=16):
        super().__init__()

        # 通道注意力 - 使用1x1卷积替代全连接层
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(channels // reduction, 4), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channels // reduction, 4), channels, 1, bias=False),
            nn.Sigmoid()
        )

        # 空间注意力 - 保持轻量
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 通道注意力
        ca = self.channel_attention(x)
        x = x * ca

        # 空间注意力
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_attention(sa_input)
        x = x * sa

        return x


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels

        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """下采样块"""

    def __init__(self, in_channels, out_channels, use_cbam=False):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
        self.cbam = LightweightCBAM(out_channels) if use_cbam else None

    def forward(self, x):
        x = self.maxpool_conv(x)
        if self.cbam:
            x = self.cbam(x)
        return x


class Up(nn.Module):
    """上采样块 - 修复通道数不匹配问题"""

    def __init__(self, in_channels, out_channels, use_cbam=False, bilinear=True):
        super().__init__()

        self.bilinear = bilinear

        if bilinear:
            # 双线性插值上采样，输入通道数减半
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            # 注意：这里输入通道数是 in_channels + out_channels，因为要拼接
            self.conv = DoubleConv(in_channels + out_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

        self.cbam = LightweightCBAM(out_channels) if use_cbam else None

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # 处理尺寸不匹配
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        # 拼接特征图
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)

        if self.cbam:
            x = self.cbam(x)
        return x


class OutConv(nn.Module):
    """输出卷积"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNetV2(nn.Module):
    """轻量级U-Net V2 - 集成后处理功能"""

    def __init__(self, n_classes=1, base_channels=16, deep_supervision=False,
                 pretrained_path=None, use_cbam=True, use_postprocess=True):
        super().__init__()

        self.n_channels = 3
        self.n_classes = n_classes
        self.deep_supervision = deep_supervision
        self.bilinear = True
        self.use_postprocess = use_postprocess

        # 编码器 - 进一步减小通道数
        self.inc = DoubleConv(3, base_channels)
        self.down1 = Down(base_channels, base_channels * 2, use_cbam)
        self.down2 = Down(base_channels * 2, base_channels * 4, use_cbam)
        self.down3 = Down(base_channels * 4, base_channels * 8, use_cbam)
        self.down4 = Down(base_channels * 8, base_channels * 16, use_cbam)

        # 解码器 - 修复通道数
        self.up1 = Up(base_channels * 16, base_channels * 8, use_cbam, self.bilinear)
        self.up2 = Up(base_channels * 8, base_channels * 4, use_cbam, self.bilinear)
        self.up3 = Up(base_channels * 4, base_channels * 2, use_cbam, self.bilinear)
        self.up4 = Up(base_channels * 2, base_channels, use_cbam, self.bilinear)
        self.outc = OutConv(base_channels, n_classes)

        # 多尺度输出
        if deep_supervision:
            self.ds1 = OutConv(base_channels * 8, n_classes)
            self.ds2 = OutConv(base_channels * 4, n_classes)
            self.ds3 = OutConv(base_channels * 2, n_classes)

        # 后处理器
        self.postprocessor = CrackPostProcessor() if use_postprocess else None

    def forward(self, x, apply_postprocess=None):
        # 编码器路径
        x1 = self.inc(x)  # base_channels
        x2 = self.down1(x1)  # base_channels * 2
        x3 = self.down2(x2)  # base_channels * 4
        x4 = self.down3(x3)  # base_channels * 8
        x5 = self.down4(x4)  # base_channels * 16

        # 解码器路径
        x = self.up1(x5, x4)  # base_channels * 8
        if self.deep_supervision:
            out1 = self.ds1(x)

        x = self.up2(x, x3)  # base_channels * 4
        if self.deep_supervision:
            out2 = self.ds2(x)

        x = self.up3(x, x2)  # base_channels * 2
        if self.deep_supervision:
            out3 = self.ds3(x)

        x = self.up4(x, x1)  # base_channels
        logits = self.outc(x)  # n_classes

        # 应用后处理（仅在推理时）
        if apply_postprocess is None:
            apply_postprocess = not self.training and self.use_postprocess

        if apply_postprocess:
            if isinstance(logits, list):
                # 多尺度输出：只对最后一个输出进行后处理
                processed_logits = []
                for i, output in enumerate(logits):
                    if i == len(logits) - 1:  # 最后一个输出
                        binary_pred = (torch.sigmoid(output) > 0.5).float()
                        processed = self.postprocessor.postprocess(binary_pred)
                        processed_logits.append(processed)  # ✅ 直接返回，不添加额外维度
                    else:
                        processed_logits.append(output)

                if apply_postprocess:
                    print(f"✅ 后处理输出形状: {processed_logits.shape}")
                    return processed_logits
            else:
                # 单输出
                binary_pred = (torch.sigmoid(logits) > 0.5).float()
                processed_logits = self.postprocessor.postprocess(binary_pred)
                if apply_postprocess:
                    print(f"✅ 后处理输出形状: {processed_logits.shape}")
                    return processed_logits

        if self.deep_supervision:
            return [out1, out2, out3, logits]
        else:
            return logits

    def enable_postprocess(self):
        """启用后处理"""
        self.use_postprocess = True

    def disable_postprocess(self):
        """禁用后处理"""
        self.use_postprocess = False


def count_parameters(model):
    """计算模型参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"模型参数统计:")
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"模型大小: {total_params * 4 / (1024 ** 2):.2f} MB (FP32)")

    # 详细分析
    conv_params = bn_params = linear_params = other_params = 0

    for name, param in model.named_parameters():
        if 'conv' in name:
            conv_params += param.numel()
        elif 'bn' in name:
            bn_params += param.numel()
        elif 'linear' in name or 'fc' in name:
            linear_params += param.numel()
        else:
            other_params += param.numel()

    print(f"\n参数分布:")
    print(f"卷积层: {conv_params:,} ({conv_params / total_params * 100:.1f}%)")
    print(f"BN层: {bn_params:,} ({bn_params / total_params * 100:.1f}%)")
    print(f"全连接层: {linear_params:,} ({linear_params / total_params * 100:.1f}%)")
    print(f"其他: {other_params:,} ({other_params / total_params * 100:.1f}%)")

    return total_params


# 测试代码
if __name__ == "__main__":
    # 测试不同配置
    configs = [
        {"base_channels": 16, "use_cbam": True, "deep_supervision": True, "name": "超轻量配置"},
        {"base_channels": 8, "use_cbam": True, "deep_supervision": False, "name": "最小配置"},
    ]

    for config in configs:
        print(f"\n{'=' * 50}")
        print(f"测试配置: {config['name']}")
        model = UNetV2(
            n_classes=1,
            base_channels=config['base_channels'],
            deep_supervision=config['deep_supervision'],
            use_cbam=config['use_cbam']
        )
        count_parameters(model)

        # 测试前向传播
        x = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            output = model(x)
            if isinstance(output, list):
                print(f"输出尺度: {[o.shape for o in output]}")
            else:
                print(f"输出尺度: {output.shape}")