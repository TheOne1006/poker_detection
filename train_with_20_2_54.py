#!/usr/bin/env python3
import os
import torch
from ultralytics import YOLO
from ultralytics.utils import SETTINGS

# 覆盖原有 Detect
import ultralytics.nn.tasks
# from poker.nn.parse_model import custom_parse_model
from poker.headers.PokerDetect import PokerDetect


# 执行猴子补丁
ultralytics.nn.tasks.Detect = PokerDetect

# 设置环境变量
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

# 检查是否有可用的GPU
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
print(f"使用设备: {device}")

if __name__ == '__main__':
    # 设置数据集目录
    SETTINGS.update({'datasets_dir': '/home/theone/share/datasets/poker/boxes'})
    
    # 对于单类人群检测，可以考虑使用更轻量级的模型如yolov8n或更快的yolov11n
    # 也可以继续使用当前的yolo11s，取决于精度和速度的平衡需求
    model = YOLO("yolo11n.pt", verbose=True).load("yolo11n.pt") # 使用更轻量级的YOLOv11n模型提高速度
    
    # 使用自定义数据集训练模型
    results = model.train(
        data="/home/theone/share/datasets/poker/boxes/data.yaml",
        name='poker_20_2_54_v3',  # 训练会话名称更新为yolo11n
        # exist_ok=True,  # 允许在已存在的目录中继续训练
        # resume=True,    # 从上次训练的检查点继续
        epochs=150,  # 增加训练轮数以获得更好的收敛
        patience=30,  # 提高早停容忍度
        
        # 梯度累积设置 - 小显卡优化
        batch=16,  # 实际batchsize=4
        nbs=160,   # 标称batchsize=20 (4×5=20，相当于5次累积)
        
        # 针对单类别人群检测的优化
        # single_cls=True,  # 单类别模式
        # cache=False,  # 缓存图像以加速训练
        # rect=True,  # 关闭矩形训练，提高多尺度检测效果
        
        # 优化器和学习率设置
        optimizer='AdamW',  # 使用AdamW优化器
        lr0=0.0015,  # 提高初始学习率
        lrf=0.005,  # 调整最终学习率
        
        # 模型优化
        # half=True,  # 使用半精度训练
        # cos_lr=True,  # 使用余弦学习率调度
        
        # 数据增强 - 针对颜色敏感场景优化
        hsv_h=0.01,  # 大幅减少色调增强
        hsv_s=0.2,  # 大幅降低饱和度增强
        hsv_v=0.1,  # 大幅减少亮度增强
        # degrees=5.0,  # 轻微旋转
        # translate=0.2,  # 增加平移增强
        # scale=0.6,  # 增加缩放增强
        # shear=0.1,  # 添加轻微剪切
        # fliplr=0.5,  # 保持水平翻转
        # flipud=0.1,  # 添加适量的垂直翻转增强
        # mosaic=0.7,  # 增加马赛克增强
        # mixup=0.2,  # 增加混合增强
        # copy_paste=0.3,  # 增加复制粘贴增强
        auto_augment='autoaugment',  # 禁用RandAugment以避免颜色波动
        
        # 与人群检测相关的特定设置
        # overlap_mask=True,  
        max_det=200,  # 增加每张图像的最大检测数量
        # close_mosaic=15,  # 训练后期关闭mosaic增强
        
        # 保存设置
        save=True,  # 保存训练结果
        save_period=5,  # 每5个epoch保存一次checkpoint
        
        # 评估和可视化
        verbose=True,
        plots=True,
        val=True,  # 启用验证
        
        # 继续训练
        # resume=True,
    )
    
    # 保存最终模型和导出优化版本
    # model.export(int8=True, format="coreml", dynamic=True, simplify=True)  # 导出为ONNX格式用于部署
