import os
import glob
from PIL import Image, ImageDraw
import random
import math
import numpy as np

# 获取当前脚本所在的目录
current_dir = os.path.dirname(os.path.abspath(__file__))

# 定义路径
RANKS_DIR = f"{current_dir}/ranks"
SUITS_DIR = f"{current_dir}/suits"
JOKER_DIR = f"{current_dir}/joker"
OUTPUT_DIR = f"{current_dir}/output"

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 卡牌尺寸（根据readme.md）
CARD_WIDTH = 158
CARD_HEIGHT = 210

# 数字尺寸
RANK_WIDTH = 46
RANK_HEIGHT = 56

classnames = ['10C', '10D', '10H', '10S', '2C', '2D', '2H', '2S', '3C', '3D', '3H', '3S', '4C', '4D', '4H', '4S', '5C', '5D', '5H', '5S', '6C', '6D', '6H', '6S', '7C', '7D', '7H', '7S', '8C', '8D', '8H', '8S', '9C', '9D', '9H', '9S', 'AC', 'AD', 'AH', 'AS', 'JC', 'JD', 'JH', 'JS', 'KC', 'KD', 'KH', 'KS', 'QC', 'QD', 'QH', 'QS', 'R', 'B']

# 获取所有点数和花色
red_ranks = {
    "2": [],
    "3": [],
    "4": [],
    "5": [],
    "6": [],
    "7": [],
    "8": [],
    "9": [],
    "10": [],
    "J": [],
    "Q": [],
    "K": [],
    "A": [],
    "2": [],
}


black_ranks = {
    "2": [],
    "3": [],
    "4": [],
    "5": [],
    "6": [],
    "7": [],
    "8": [],
    "9": [],
    "10": [],
    "J": [],
    "Q": [],
    "K": [],
    "A": [],
    "2": [],
}

for rank_dir in os.listdir(RANKS_DIR):
    rank_path = os.path.join(RANKS_DIR, rank_dir)
    if os.path.isdir(rank_path):
        for rank_file in os.listdir(rank_path):
            if rank_file.endswith(".png"):
                if rank_file.startswith("r"):
                    red_ranks[rank_dir].append(os.path.join(rank_path, rank_file))
                else:
                    black_ranks[rank_dir].append(os.path.join(rank_path, rank_file))

joker = {
    "red": [],
    "black": [],
}

for joker_dir in ["red", "black"]:
    joker_path = os.path.join(JOKER_DIR, joker_dir)
    if os.path.isdir(joker_path):
        for joker_file in os.listdir(joker_path):
            if joker_file.endswith(".png"):
                joker[joker_dir].append(os.path.join(joker_path, joker_file))

suits = {
    "clubs": [],
    "diamonds": [],
    "hearts": [],
    "spades": [],
}

short_suits = {
    "clubs": 'C',
    "diamonds": 'D',
    "hearts": 'H',
    "spades": 'S',
}

for suit_dir in os.listdir(SUITS_DIR):
    suit_path = os.path.join(SUITS_DIR, suit_dir)
    if os.path.isdir(suit_path):
        for suit_file in os.listdir(suit_path):
            if suit_file.endswith(".png"):
                suits[suit_dir].append(os.path.join(suit_path, suit_file))

def scale_card(card, bbox):
    # 随机缩放卡牌（宽度和高度在±50%范围内随机变化）
    scale_factor = 1 + random.uniform(-0.5, 0.5)

    card = card.resize(
        (int(card.width * scale_factor), int(card.height * scale_factor)))

    # resize_bbox
    resize_bbox = (
        int(bbox[0] * scale_factor),
        int(bbox[1] * scale_factor),
        int(bbox[2] * scale_factor),
        int(bbox[3] * scale_factor),
    )

    return card, resize_bbox


def rotate_card(card, bbox, angle_value = 180):
    # 随机旋转角度（±90度）
    angle = random.randint(angle_value * -1, angle_value)
    
    # 原始边界框的四个角点
    original_points = [
        (bbox[0], bbox[1]),  # 左上
        (bbox[2],  bbox[1]),  # 右上
        (bbox[2],  bbox[3]),  # 右下
        (bbox[0],  bbox[3]),  # 左下
    ]

    origin_card_width = card.width
    origin_card_height = card.height
    
    # 旋转卡牌（默认以中心点旋转）
    card = card.rotate(angle, expand=True)

    # 获取旋转后的图像尺寸
    rotated_width, rotated_height = card.size
    
    # 计算旋转后的四个角点
    rotated_points = []
    center_x = rotated_width // 2
    center_y = rotated_height // 2

    for x, y in original_points:
        # 将点转换为相对于图像中心
        rel_x = x - origin_card_width // 2
        rel_y = y - origin_card_height // 2
        
        # 应用旋转矩阵
        rad = math.radians(angle * -1)
        new_x = rel_x * math.cos(rad) - rel_y * math.sin(rad)
        new_y = rel_x * math.sin(rad) + rel_y * math.cos(rad)
        
        # 转换回绝对坐标
        rotated_points.append((int(new_x + center_x), int(new_y + center_y)))
    
    # 计算旋转后的边界框
    min_x = min(p[0] for p in rotated_points)
    min_y = min(p[1] for p in rotated_points)
    max_x = max(p[0] for p in rotated_points)
    max_y = max(p[1] for p in rotated_points)
    
    rotate_bbox = (min_x, min_y, max_x, max_y)

    return card, rotate_bbox

# 创建生成卡牌的函数
def generate_card(
     suit_name,
     rank_name, 
     random_scale=False,
     random_rotate=False,
     draw_border=False, 
     save_result=True):
    global card_count


    if suit_name in ["diamonds", "hearts"]:
        rank_files = red_ranks[rank_name]
    else:
        rank_files = black_ranks[rank_name]

    suit_files = suits[suit_name]
        
    if not (rank_files and suit_files):  # 确保有可用的图像
        return
    
    # 随机选择一个点数和花色图像
    rank_file = random.choice(rank_files)
    suit_file = random.choice(suit_files)
    
    # 打开花色图像作为背景
    suit_img = Image.open(suit_file).convert("RGBA")
    
    # 调整花色大小，使其适合卡牌尺寸
    suit_img = suit_img.resize((CARD_WIDTH, CARD_HEIGHT))
    
    # 创建新的卡牌图像（使用透明背景）
    card = Image.new('RGBA', (CARD_WIDTH, CARD_HEIGHT), (0, 0, 0, 0))
    card.paste(suit_img, (0, 0), suit_img)
    
    # 打开点数图像
    rank_img = Image.open(rank_file).convert("RGBA")
    
    # 调整大小（添加随机变化，宽度和高度在±10像素范围内随机变化）
    random_width = RANK_WIDTH + random.randint(-10, 10)
    random_height = RANK_HEIGHT + random.randint(-10, 10)
    rank_img = rank_img.resize((random_width, random_height))

    random_offset_x = random.randint(1, 8)
    random_offset_y = random.randint(1, 8)
    
    # 只在左上角放置点数
    card.paste(rank_img, (random_offset_x, random_offset_y), rank_img)

     # 左上角的 bounding box, xyxy  格式
    bbox = (random_offset_x, random_offset_y, 
        random_offset_x + random_width, 
        random_offset_y + random_height + 50) # 100 为花色

    if random_scale:
        # 随机缩放卡牌（宽度和高度在±50%范围内随机变化）
        card, resize_bbox = scale_card(card, bbox)
        bbox = resize_bbox

    if random_rotate:
        card, rotate_bbox = rotate_card(card, bbox)
        bbox = rotate_bbox

    
    # 如果需要绘制边框
    if draw_border:
        # 绘制红色边框
        draw = ImageDraw.Draw(card)
        draw.rectangle(bbox, outline="red", width=2)  # 绘制2像素宽的红色边框
    
    if save_result:
        # 随机数
        random_num = random.randint(1, 10000)
        # 保存卡牌
        output_path = os.path.join(OUTPUT_DIR, f"{suit_name}_{rank_name}_{random_num}.png")
        card.save(output_path)

        # 保存边界框
        with open(os.path.join(OUTPUT_DIR, f"{suit_name}_{rank_name}_{random_num}.txt"), "w") as f:
            ss = short_suits[suit_name]
            f.write(f"{rank_name}{ss} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}")
        
    card_count += 1

    return card, bbox


def generate_jokers(
    joker_color="red",
    random_scale=False,
    random_rotate=False,
    draw_border=False, 
    save_result=True
    ):

    global card_count

    if joker_color not in ["red", "black"]:
        return

    # 生成 joker 牌, 根据 joker 目录下的文件生成
    joker_files = joker[joker_color]
    if not joker_files:  # 确保有可用的图像
        return

    # 随机选择一个 joker 图像
    joker_file = random.choice(joker_files)

    # 打开 joker 图像作为背景
    joker_img = Image.open(joker_file).convert("RGBA")
    # 调整 joker 大小，使其适合卡牌尺寸
    joker_img = joker_img.resize((CARD_WIDTH, CARD_HEIGHT))
    # 创建新的卡牌图像（使用透明背景）
    card = Image.new('RGBA', (CARD_WIDTH, CARD_HEIGHT), (0, 0, 0, 0))
    card.paste(joker_img, (0, 0), joker_img)

    # 左上角的 bounding box, xyxy  格式
    bbox = (3, 5, 40, 190)

    if random_scale:
        # 随机缩放卡牌（宽度和高度在±50%范围内随机变化）
        card, resize_bbox = scale_card(card, bbox)
        bbox = resize_bbox

    if random_rotate:
        card, rotate_bbox = rotate_card(card, bbox)
        bbox = rotate_bbox


    # 如果需要绘制边框
    if draw_border:
        # 绘制红色边框
        draw = ImageDraw.Draw(card)
        draw.rectangle(bbox, outline="red", width=2)  # 绘制2像素宽的红色边框
    
    if save_result:
        # 随机数
        random_num = random.randint(1, 10000)
        # 保存卡牌
        output_path = os.path.join(OUTPUT_DIR, f"{joker_color}_joker_{random_num}.png")
        card.save(output_path)

        # 保存边界框
        with open(os.path.join(OUTPUT_DIR, f"{joker_color}_joker_{random_num}.txt"), "w") as f:
            if joker_color == "red":
                ss = "R"
            else:
                ss = "B"
            # rank_name = "j"
            f.write(f"{ss} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}")
        
    card_count += 1

    return card, bbox

    

# 开始合成卡牌
if __name__ == "__main__":

    random_scale = False
    random_rotate = False
    draw_border = False
    save_result = True
    card_count = 0

    repeat = 10
    for i in range(repeat):
        # 生成红色花色卡牌（方块和红桃）
        for suit_name, suit_files in suits.items():
            if suit_name in ["diamonds", "hearts"]:
                for rank_name, rank_files in red_ranks.items():
                    generate_card(
                        suit_name, rank_name,
                        random_scale=random_scale,
                        random_rotate=random_rotate, 
                        draw_border=draw_border,
                        save_result=save_result)

        # 生成黑色花色卡牌（梅花和黑桃）
        for suit_name, suit_files in suits.items():
            if suit_name in ["clubs", "spades"]:
                for rank_name, rank_files in black_ranks.items():
                    generate_card(suit_name, rank_name,
                        random_scale=random_scale,
                        random_rotate=random_rotate, 
                        draw_border=draw_border,
                        save_result=save_result)

        # 生成 joker 牌，更独立

        generate_jokers(
                    joker_color="red",
                    random_scale=random_scale,
                    random_rotate=random_rotate, 
                    draw_border=draw_border,
                    save_result=save_result)

        generate_jokers(
                    joker_color="black",
                    random_scale=random_scale,
                    random_rotate=random_rotate, 
                    draw_border=draw_border,
                    save_result=save_result)

        # print(f"总共生成了 {card_count} 张卡牌图像")
