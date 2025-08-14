import os
import torch
from ultralytics import YOLO
from ultralytics.utils import SETTINGS

# 转换成命令行
# python train-det.py task=detect data=datasets/cchess_detection/cchess.yaml hsv_h=0.01 hsv_s=0.5 hsv_v=0.4 degrees=100 translate=0.3 scale=0.5 shear=0.3 flipud=0.5 fliplr=0.5 mosaic=0.3 mixup=0.3 copy_paste=0.3 auto_augment=randaugment


# 设置环境变量 防止显存不足
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


# 设置PyTorch CUDA内存分配器的最大分块大小为128MB
# 这行代码的作用是限制CUDA内存分配器单次分配的最大内存块大小为128MB
# 当处理大型模型或大批量数据时，这有助于防止GPU内存碎片化和显存不足错误
# 对于显存较小的GPU特别有用，可以更有效地管理有限的GPU内存资源
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

# 检查是否有可用的GPU
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
print(f"使用设备: {device}")

if __name__ == '__main__':
    # 设置数据集目录
    SETTINGS.update({'datasets_dir': '/Users/theone/Programme/my-project/poker-projects/poker_detection/data'})
    
    # 对于单类人群检测，可以考虑使用更轻量级的模型如yolov8n或更快的yolov11n
    # 也可以继续使用当前的yolo11s，取决于精度和速度的平衡需求
    model = YOLO("yolo11s.pt", verbose=True).load("yolo11s.pt") # 使用更轻量级的YOLOv11n模型提高速度
    
    # 使用自定义数据集训练模型
    results = model.train(
        data="/Users/theone/Programme/my-project/poker-projects/poker_detection/data/data.yaml",
        name='poker',  # 训练会话名称更新为yolo11n
        # exist_ok=True,  # 允许在已存在的目录中继续训练
        # resume=True,    # 从上次训练的检查点继续
        epochs=100,  # 增加训练轮数以获得更好的收敛
        # patience=20,  # 提高早停容忍度
        
        # 批量大小和学习率设置
        # batch=8,  # 增加批量大小以提高训练稳定性
        # nbs=32,  # 保持标称批量大小不变
        
        # 针对单类别人群检测的优化
        # single_cls=True,  # 单类别模式
        # cache=True,  # 缓存图像以加速训练
        # rect=True,  # 关闭矩形训练，提高多尺度检测效果
        
        # 优化器和学习率设置
        # optimizer='AdamW',  # 使用AdamW优化器
        # lr0=0.0015,  # 提高初始学习率
        # lrf=0.005,  # 调整最终学习率
        
        # 模型优化
        # half=True,  # 使用半精度训练
        # cos_lr=True,  # 使用余弦学习率调度
        
        # 数据增强 - 针对人群检测场景优化
        # hsv_h=0.02,  # 略微增加色调增强
        # hsv_s=0.5,  # 降低饱和度增强，避免过度增强
        # hsv_v=0.3,  # 减少亮度增强
        # degrees=5.0,  # 轻微旋转
        # translate=0.2,  # 增加平移增强
        # scale=0.6,  # 增加缩放增强
        # shear=0.1,  # 添加轻微剪切
        # fliplr=0.5,  # 保持水平翻转
        # flipud=0.1,  # 添加适量的垂直翻转增强
        # mosaic=0.7,  # 增加马赛克增强，有助于检测密集人群
        # mixup=0.2,  # 增加混合增强
        # copy_paste=0.3,  # 增加复制粘贴增强，提高人群密集区域的检测
        auto_augment='randaugment',  # 添加自动增强策略
        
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
