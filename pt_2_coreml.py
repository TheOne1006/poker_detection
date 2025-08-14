#!/usr/bin/env python3
"""
Convert PyTorch YOLO model to CoreML format
"""

import torch
from ultralytics import YOLO
import ultralytics.nn.tasks
from poker.headers.PokerDetect import PokerDetect
# 执行猴子补丁
ultralytics.nn.tasks.Detect = PokerDetect


model = YOLO('/Users/theone/Programme/my-project/poker-projects/poker_detection/checkpoints/pokers.pt')


# model.export(format="coreml", nms=True)


# 导出为CoreML格式并启用量化
# 支持的量化选项:
# - half=True: 使用float16量化
# - int8=True: 使用int8量化（需要提供校准数据集）
# - 对于pfloat18，可以尝试使用coremltools的转换选项

# 基础导出配置
export_args = {
    "format": "coreml",
    "nms": True,
    "half": True,  # 启用float16量化（与pfloat18类似的低精度选项）
    # "int8": True,  # 启用int8量化，需要校准数据
    # "dataset": "data/images/val",  # int8量化时需要的校准数据集
    "optimize": True,  # 启用CoreML优化
}

# 执行导出
model.export(**export_args)

# # 如果需要更精细的CoreML量化控制，可以使用coremltools进一步处理
# try:
#     import coremltools as ct
#     from coremltools.models.neural_network import quantization_utils
    
#     # 加载导出的CoreML模型
#     coreml_model = ct.models.MLModel('pokern.mlpackage')
    
#     # 应用pfloat18量化（如果支持）
#     quantized_model = quantization_utils.quantize_weights(
#         coreml_model, 
#         nbits=18,  # 指定18位量化
#         quantization_mode='pfloat'  # 使用pfloat模式
#     )
    
#     # 保存量化后的模型
#     quantized_model.save('pokern_quantized.mlpackage')
#     print("成功应用pfloat18量化并保存模型")
    
# except ImportError:
#     print("coremltools未安装，无法进行高级量化")
# except Exception as e:
#     print(f"高级量化过程中出错: {e}")

