import cv2
import numpy as np
import torch
from skimage import morphology, measure
from skimage.morphology import skeletonize
import math
from scipy import spatial
from typing import Tuple, List


class CrackPostProcessor:
    def __init__(self,
                 opening_kernel_size=3,
                 min_area=5,
                 max_connect_distance=8,
                 max_angle_diff=30):
        self.opening_kernel_size = opening_kernel_size
        self.min_area = min_area
        self.max_connect_distance = max_connect_distance
        self.max_angle_diff = max_angle_diff

    def remove_false_positives(self, binary_mask):
        """第一步：去除假阳性 - 输入应为2D数组"""
        # 确保输入是2D
        if binary_mask.ndim > 2:
            # 如果是多通道，取第一个通道
            binary_mask = binary_mask.squeeze()
            if binary_mask.ndim > 2:
                binary_mask = binary_mask[0]  # 取第一个通道

        # 形态学开运算消除小亮点
        kernel = np.ones((self.opening_kernel_size, self.opening_kernel_size), np.uint8)
        opened = morphology.opening(binary_mask, kernel)

        # 面积过滤删除小连通区域
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            opened.astype(np.uint8), connectivity=8
        )

        cleaned_mask = np.zeros_like(opened)
        for label in range(1, num_labels):  # 跳过背景
            area = stats[label, cv2.CC_STAT_AREA]
            if area >= self.min_area:
                cleaned_mask[labels == label] = 1

        return cleaned_mask

    def bresenham_line(self, start: Tuple[int, int], end: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Bresenham直线算法"""
        x1, y1 = start
        x2, y2 = end
        points = []

        dx = abs(x2 - x1)
        dy = abs(y2 - y1)

        x, y = x1, y1

        x_step = 1 if x2 > x1 else -1
        y_step = 1 if y2 > y1 else -1

        if dx > dy:
            err = dx / 2.0
            while x != x2:
                points.append((x, y))
                err -= dy
                if err < 0:
                    y += y_step
                    err += dx
                x += x_step
        else:
            err = dy / 2.0
            while y != y2:
                points.append((x, y))
                err -= dx
                if err < 0:
                    x += x_step
                    err += dy
                y += y_step

        points.append((x, y))
        return points

    def find_endpoints(self, skeleton):
        """在骨架中查找端点"""
        endpoints = []
        h, w = skeleton.shape

        # 8邻域坐标偏移
        neighbors = [(-1, -1), (-1, 0), (-1, 1),
                     (0, -1), (0, 1),
                     (1, -1), (1, 0), (1, 1)]

        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if skeleton[y, x] == 1:  # 骨架点
                    # 计算8邻域内骨架点数量
                    neighbor_count = 0
                    for dy, dx in neighbors:
                        if skeleton[y + dy, x + dx] == 1:
                            neighbor_count += 1

                    # 端点：邻域内骨架点 ≤ 1
                    if neighbor_count <= 1:
                        endpoints.append((x, y))

        return endpoints

    def calculate_angle(self, pt1, pt2):
        """计算两点连线与水平方向的夹角"""
        dx = pt2[0] - pt1[0]
        dy = pt2[1] - pt1[1]
        angle = math.degrees(math.atan2(dy, dx))
        return angle % 180  # 归一化到0-180度

    def should_connect_endpoints(self, pt1, pt2, skeleton):
        """判断两个端点是否应该连接"""
        distance = np.linalg.norm(np.array(pt1) - np.array(pt2))
        if distance > self.max_connect_distance:
            return False

        # 检查连接路径上是否已有骨架点（避免重复连接）
        line_points = self.bresenham_line(pt1, pt2)
        existing_points = sum(1 for p in line_points
                              if 0 <= p[1] < skeleton.shape[0] and
                              0 <= p[0] < skeleton.shape[1] and
                              skeleton[p[1], p[0]] > 0)

        # 如果路径上已有较多骨架点，则不连接
        if existing_points > len(line_points) * 0.3:
            return False

        # 检查方向角差异
        angle1 = self.calculate_angle(pt1, pt2)
        angle2 = self.calculate_angle(pt2, pt1)
        angle_diff = min(abs(angle1 - angle2), 180 - abs(angle1 - angle2))

        return angle_diff <= self.max_angle_diff

    def repair_crack_breaks(self, cleaned_mask):
        """第二步：修复裂缝断裂 - 输入应为2D数组"""
        # 确保输入是2D
        if cleaned_mask.ndim > 2:
            cleaned_mask = cleaned_mask.squeeze()

        # 骨架提取
        skeleton = skeletonize(cleaned_mask.astype(bool))

        # 端点检测
        endpoints = self.find_endpoints(skeleton)

        # 创建修复后的掩码
        repaired_mask = cleaned_mask.copy()

        # 端点连接
        connected_pairs = []
        for i, pt1 in enumerate(endpoints):
            for j, pt2 in enumerate(endpoints[i + 1:], i + 1):
                if self.should_connect_endpoints(pt1, pt2, skeleton):
                    # 使用Bresenham算法连接端点
                    line_points = self.bresenham_line(pt1, pt2)
                    for x, y in line_points:
                        if 0 <= y < repaired_mask.shape[0] and 0 <= x < repaired_mask.shape[1]:
                            repaired_mask[y, x] = 1
                    connected_pairs.append((pt1, pt2))

        return repaired_mask

    def postprocess(self, binary_mask):
        """完整的后处理流程"""
        if isinstance(binary_mask, torch.Tensor):
            binary_mask = binary_mask.cpu().numpy()

        # 确保是二值图像
        if binary_mask.dtype != np.uint8:
            binary_mask = (binary_mask > 0.5).astype(np.uint8)

        # 处理批量数据
        if binary_mask.ndim == 4:  # (batch, channel, height, width)
            processed_masks = []
            for i in range(binary_mask.shape[0]):
                # 处理每个样本
                single_mask = binary_mask[i, 0]  # 取第一个通道，形状 (height, width)
                cleaned_mask = self.remove_false_positives(single_mask)
                repaired_mask = self.repair_crack_breaks(cleaned_mask)
                processed_masks.append(repaired_mask)

            # 堆叠回批量格式
            result_array = np.stack(processed_masks, axis=0)
            result_array = np.expand_dims(result_array, axis=1)  # 添加通道维度
            result_tensor = torch.from_numpy(result_array.astype(np.float32))

        elif binary_mask.ndim == 3:  # (channel, height, width) 或 (height, width, channel)
            if binary_mask.shape[0] == 1:  # (1, height, width)
                single_mask = binary_mask[0]  # 形状 (height, width)
            elif binary_mask.shape[2] == 1:  # (height, width, 1)
                single_mask = binary_mask[:, :, 0]  # 形状 (height, width)
            else:
                single_mask = binary_mask  # 直接使用

            cleaned_mask = self.remove_false_positives(single_mask)
            repaired_mask = self.repair_crack_breaks(cleaned_mask)
            result_tensor = torch.from_numpy(repaired_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)

        else:  # 2D图像 (height, width)
            cleaned_mask = self.remove_false_positives(binary_mask)
            repaired_mask = self.repair_crack_breaks(cleaned_mask)
            result_tensor = torch.from_numpy(repaired_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)

        return result_tensor


# 全局后处理器实例
default_postprocessor = CrackPostProcessor()