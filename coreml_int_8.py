from ultralytics import YOLO
import coremltools as ct
from coremltools.optimize.coreml import quantize



# 加载导出的CoreML模型
mlmodel = ct.models.MLModel("poker_detection/checkpoints/poker_54_s.mlpackage")



# 校准图像地址 poker_detection/data/images/train

# 准备校准数据用于INT8量化
# 这里需要提供一些代表性的图像作为校准数据
def create_calibration_data(num_samples=50):
    import numpy as np
    # 生成随机图像数据 (实际应用中应使用真实图像)
    # 图像尺寸应与模型输入尺寸一致
    calibration_data = [
        {"image": np.random.rand(640, 640, 3).astype(np.float32) * 255}
        for _ in range(num_samples)
    ]
    return calibration_data

# 创建校准数据集
calibration_data = create_calibration_data()

# 进行INT8量化
quantized_model = quantize(
    mlmodel,
    bits=8,
    calibration_data=calibration_data,
    dataset_preparation_function=lambda x: x  # 数据预处理函数
)

# 保存量化后的模型
quantized_model.save("poker_54_s_int8.mlmodel")

print("模型已成功导出为CoreML格式并进行INT8量化")
