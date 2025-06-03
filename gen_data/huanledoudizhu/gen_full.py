import os
import glob
from PIL import Image, ImageDraw
import random
import math
import numpy as np

from gen import generate_card

# 获取当前脚本所在的目录
current_dir = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = f"{current_dir}/tmp/full"
BG_IMAGE = f"{current_dir}/full_images/bg_001.png"

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 在 gen_data/huanledoudizhu/full_images/bg_001.png 上 绘制 2 - 20 张 generate_card

def check_bbox_overlap(bbox1, bbox2, threshold=0.1):
    """
    检查两个bbox是否重叠
    bbox1: (x1, y1, x2, y2) 格式的边界框
    bbox2: (x1, y1, x2, y2) 格式的边界框
    返回: 布尔值，表示两个边界框是否重叠
    """
    # 解包边界框坐标
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # 检查是否有重叠
    # 如果一个边界框在另一个的左侧、右侧、上方或下方，则它们不重叠
    if x2_1 < x1_2 or x1_1 > x2_2 or y2_1 < y1_2 or y1_1 > y2_2:
        return False
    
    # 计算重叠区域
    overlap_x1 = max(x1_1, x1_2)
    overlap_y1 = max(y1_1, y1_2)
    overlap_x2 = min(x2_1, x2_2)
    overlap_y2 = min(y2_1, y2_2)
    
    # 计算重叠面积
    overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
    
    # 计算两个边界框的面积
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    
    # 计算重叠比例（IoU: Intersection over Union）
    iou = overlap_area / (area1 + area2 - overlap_area)
    
    # 如果IoU大于阈值，则认为重叠
    return iou > threshold

def generate_full_image(num_cards, output_filename, draw_border=False):
    # 加载背景图片
    bg = Image.open(BG_IMAGE).convert("RGBA")
    bg_width, bg_height = bg.size
    
    # 存储所有卡牌的边界框信息，用于避免重叠
    all_card_bboxes = []
    
    # 存储所有卡牌的标注信息
    annotations = []
    
    # 花色和点数列表
    suits = ["clubs", "diamonds", "hearts", "spades"]
    ranks = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
    
    # 生成指定数量的卡牌
    for i in range(num_cards):
        # 随机选择花色和点数
        suit = random.choice(suits)
        rank = random.choice(ranks)
        
        # 生成卡牌，不保存单独的卡牌图像
        card, bbox = generate_card(suit, rank, 
            random_scale=True,
            random_rotate=True,
            draw_border=False, save_result=False)

        # 尝试最多20次找到一个不完全遮挡的位置
        max_attempts = 20
        placed = False

        card_width, card_height = card.size
        
        for attempt in range(max_attempts):
            # 随机位置，确保卡牌完全在背景图内
            x = random.randint(0, bg_width - card_width)
            y = random.randint(0, bg_height - card_height)


            bbox_relative = (
                bbox[0] + x,
                bbox[1] + y,
                bbox[2] + x,
                bbox[3] + y
            )

            card_relative = (
                x,
                y,
                x + card_width,
                y + card_height
            )
            
            # 检查是否与已有卡牌重叠过多
            excessive_overlap = False
            for existing_bbox in all_card_bboxes:
                # 使用 check_bbox_overlap 函数判断是否重叠
                if check_bbox_overlap(bbox_relative, existing_bbox, 0.01):
                    # 如果重叠，设置 excessive_overlap 为 True 并跳出循环
                    excessive_overlap = True
                    break

                if check_bbox_overlap(card_relative, existing_bbox, 0.05):
                    # 如果重叠，设置 excessive_overlap 为 True 并跳出循环
                    excessive_overlap = True
                    break
                
            if not excessive_overlap:
                placed = True
                all_card_bboxes.append(bbox_relative)
                
                # 将卡牌粘贴到背景上
                bg.paste(card, (x, y), card)
                
                # 如果需要绘制边框，则绘制旋转后的边界框
                if draw_border:
                    draw = ImageDraw.Draw(bg)
                    # 绘制 rotated_bbox_relative 边界框
                    draw.rectangle(bbox_relative, outline="red", width=2)  # 绘制2像素宽的红色边框
                    
                
                # 保存标注信息 (类别, 中心点x, 中心点y, 宽度, 高度, 旋转角度)
                class_id = suits.index(suit) * len(ranks) + ranks.index(rank)
                
                # 使用 rotated_bbox_relative 计算中心点
                target_center_x = (bbox_relative[0] + bbox_relative[2]) / 2
                target_center_y = (bbox_relative[1] + bbox_relative[3]) / 2

                # 绝对值 
                target_width = abs(bbox_relative[2] - bbox_relative[0])
                target_height = abs(bbox_relative[3] - bbox_relative[1])

                norm_center_x = target_center_x / bg_width
                norm_center_y = target_center_y / bg_height
                norm_width = target_width / bg_width  # 使用原始卡牌宽度
                norm_height = target_height / bg_height  # 使用原始卡牌高度
                
                annotations.append(f"{class_id} {norm_center_x} {norm_center_y} {norm_width} {norm_height}")
                break
        
        # 如果无法放置，则跳过此卡牌
        if not placed:
            print(f"无法放置卡牌 {i+1}，尝试次数已达上限")
    
    # 保存最终图像
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    bg.save(output_path)
    
    # 保存标注文件 (YOLO格式)
    annotation_path = os.path.join(OUTPUT_DIR, os.path.splitext(output_filename)[0] + ".txt")
    with open(annotation_path, "w") as f:
        f.write("\n".join(annotations))
    
    return output_path, annotation_path

# 生成多张图像
num_images = 10
for i in range(num_images):
    # 随机决定卡牌数量 (2-20)
    num_cards = random.randint(2, 20)
    
    # 生成图像和标注
    image_path, annotation_path = generate_full_image(
        num_cards, 
        f"full_image_{i:03d}.png", 
        draw_border=True  # 设置为True可以在卡牌上绘制边框，便于调试
    )
    
    print(f"生成图像 {i+1}/{num_images}: {image_path} 包含 {num_cards} 张卡牌")

print(f"总共生成了 {num_images} 张图像")



