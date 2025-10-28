# test_postprocess.py
import numpy as np
from postprocess import CrackPostProcessor

# 创建后处理器
postprocessor = CrackPostProcessor(
    opening_kernel_size=1,
    min_area=1,
    max_connect_distance=20,
    max_angle_diff=45
)

# 测试1：创建简单的测试数据
print("=== 测试后处理器 ===")
test_input = np.random.rand(256, 256).astype(np.float32)
test_input = (test_input > 0.5).astype(np.float32)  # 二值化

print(f"输入类型: {type(test_input)}")
print(f"输入形状: {test_input.shape}")
print(f"输入数据类型: {test_input.dtype}")
print(f"输入值范围: [{test_input.min()}, {test_input.max()}]")

try:
    # 测试后处理
    output = postprocessor.postprocess(test_input)
    print(f"输出类型: {type(output)}")
    print(f"输出形状: {output.shape}")
    print(f"输出数据类型: {output.dtype}")
    print(f"输出值范围: [{output.min()}, {output.max()}]")
    print("✅ 后处理器测试成功")
except Exception as e:
    print(f"❌ 后处理器测试失败: {e}")
    import traceback
    traceback.print_exc()