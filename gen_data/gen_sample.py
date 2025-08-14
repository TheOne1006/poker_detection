import os
import glob
from PIL import Image, ImageDraw
import random
import math
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim


classnames = ['10C', '10D', '10H', '10S', '2C', '2D', '2H', '2S', '3C', '3D', '3H', '3S', '4C', '4D', '4H', '4S', '5C', '5D', '5H', '5S', '6C', '6D', '6H', '6S', '7C', '7D', '7H', '7S', '8C', '8D', '8H', '8S', '9C', '9D', '9H', '9S', 'AC', 'AD', 'AH', 'AS', 'JC', 'JD', 'JH', 'JS', 'KC', 'KD', 'KH', 'KS', 'QC', 'QD', 'QH', 'QS', 'R', 'B']

def scale_card(card, bboxes, max_width = 100.0, max_height = 100.0):
    """
    args:
        card: Image
        bboxes: list of bbox
            - cls: str
            - x1: int
            - y1: int
            - x2: int
            - y2: int
        max_width: float
        max_height: float
    return:
        card: Image
        bboxes: list of bbox
    """

    # 随机缩放卡牌（宽度和高度在±50%范围内随机变化）
    scale_factor = 1 + random.uniform(-0.5, 0.5)

    scale_width = int(card.width * scale_factor)
    scale_height = int(card.height * scale_factor)

    # 确保缩放后的尺寸不超过最大尺寸, 如果超过则缩小到最大尺寸
    if scale_width > max_width or scale_height > max_height:
        # 确保 scale_width 和 scale_height 都不超过 max_width 和 max_height
        scale_factor = min(max_width / card.width, max_height / card.height)
        # 再次随机
        scale_factor -= random.uniform(0.1, 0.2)
     

    try:
        card = card.resize(
            (int(card.width * scale_factor), int(card.height * scale_factor)))
    except:
        print("scale_card error")
        print(card.width * scale_factor)
        print(card.height * scale_factor)
        print(f"card.width: {card.width}, card.height: {card.height}, scale_factor: {scale_factor}")

    # resize_bboxes
    resize_bboxes = []
    for bbox in bboxes:
        label, x1, y1, x2, y2 = bbox
        resize_bboxes.append((
            label,
            int(x1 * scale_factor),
            int(y1 * scale_factor),
            int(x2 * scale_factor),
            int(y2 * scale_factor),
        ))

    return card, resize_bboxes


def rotate_card(card, bboxes, angle_value = 180):
    # 随机旋转角度（±90度）
    angle = random.randint(angle_value * -1, angle_value)
    
    # 原始边界框的四个角点
    all_original_points = []
    all_bboxes_cls = []
    

    for bbox in bboxes:
        label, x1, y1, x2, y2 = bbox
        all_bboxes_cls.append(label)
        all_original_points.append([
            (x1, y1),  # 左上
            (x2,  y1),  # 右上
            (x2,  y2),  # 右下
            (x1,  y2),  # 左下
        ])

    origin_card_width = card.width
    origin_card_height = card.height
    
    # 旋转卡牌（默认以中心点旋转）
    card = card.rotate(angle, expand=True)

    # 获取旋转后的图像尺寸
    rotated_width, rotated_height = card.size
    
    # 计算旋转后的四个角点
    
    center_x = rotated_width // 2
    center_y = rotated_height // 2

    all_rotated_bboxes = []
    for cls, original_points in zip(all_bboxes_cls, all_original_points):
        rotated_points = []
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
    
        rotate_bbox = (cls, min_x, min_y, max_x, max_y)

        all_rotated_bboxes.append(rotate_bbox)

    return card, all_rotated_bboxes


def draw_bboxes(card, bboxes):
    # 在  card Image 上绘制 bboxes
    draw = ImageDraw.Draw(card)

    for bbox in bboxes:
        label, x1, y1, x2, y2 = bbox
        box = (x1, y1, x2, y2)
        draw.rectangle(box, outline="red", width=2)  # 绘制2像素宽的红色边框
        draw.text((x1, y1 - 10), label, fill="red")
    
    return card
 

def check_same_before_after(before_image, after_image, bbox, threshold=0.8):
    """
    检查两张图 中的 bbox  部分 相似位置的相同比例
    before_image: Image
    after_image: Image
    bbox: (x1, y1, x2, y2) 格式的边界框
    threshold: 相似度阈值，默认为0.8
    """
    
    bbox_width = bbox[2] - bbox[0]
    bbox_height = bbox[3] - bbox[1]

    if bbox_width < 7 or bbox_height < 7:
        return False
    
    
    # 通过 bbox  获取 before_image  中的 bbox 部分截图
    before_bbox_image = before_image.crop(bbox)
    after_bbox_image = after_image.crop(bbox)

    # 将PIL图像转换为OpenCV格式(NumPy数组)
    before_bbox_cv = cv2.cvtColor(np.array(before_bbox_image), cv2.COLOR_RGBA2BGR)
    after_bbox_cv = cv2.cvtColor(np.array(after_bbox_image), cv2.COLOR_RGBA2BGR)
    
    # 转换为灰度图
    grayA = cv2.cvtColor(before_bbox_cv, cv2.COLOR_BGR2GRAY)
    grayB = cv2.cvtColor(after_bbox_cv, cv2.COLOR_BGR2GRAY)

    (score, diff) = ssim(grayA, grayB, full=True)

    print("相似度:", score)

    # 如果相似度大于阈值，则认为两张图相似
    if score > threshold:
        return True
    
    return False
    

# 获取当前脚本所在的目录
current_dir = os.path.dirname(os.path.abspath(__file__))

card_dirs = [ 
    f"{current_dir}/huanledoudizhu/output",
    f"{current_dir}/other/labels",
]

background_dirs = [
    f"{current_dir}/bg",
    f"{current_dir}/huanledoudizhu/backgrounds",
]

theme_dicts = {
    "huanledoudizhu": [],
    "001": [],
    "002": [],
    "003": [],
    "004": [],
    "005": [],
    "006": [],
    "007": [],
    "008": [],
    "009": [],
    "010": [],
    "011": [],
    "012": [],
}

OUTPUT_DIR = f"{current_dir}/gen_train"

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)

# bg_list
bg_file_list = []
for background_dir in background_dirs:
    # 遍历背景目录下的所有 文件
    for filename in os.listdir(background_dir):
        if filename.lower().endswith(('.jpg', '.png')):
            bg_file_list.append(os.path.join(background_dir, filename))

print("bg_list len: ", len(bg_file_list))

# card_list
card_file_list = []
for card_dir in card_dirs:
    # 遍历背景目录下的所有 文件
    for filename in os.listdir(card_dir):
        if filename.endswith(('.png')):
            # 以及存在 对应 的 注释 ann .txt
            if os.path.exists(os.path.join(card_dir, filename.replace(".png", ".txt"))):
                img_path = os.path.join(card_dir, filename)
                item = {
                    "img": img_path,
                    "ann": os.path.join(card_dir, filename.replace(".png", ".txt")),
                }
                card_file_list.append(item)  
                
                if 'huanledoudizhu' in card_dir:
                    theme_dicts["huanledoudizhu"].append(item)
                else:
                    # tmp_001 -  tmp_012
                    theme_name = filename.split("_")[0]
                    theme_dicts[theme_name].append(item)

print("card_list len: ", len(card_file_list))

# 在 gen_data/huanledoudizhu/full_images/bg_001.png 上 绘制 2 - 20 张 generate_card

def check_bbox_overlap(bbox1, bbox2, threshold=0.1):
    """
    检查两个bbox是否重叠
    bbox1: (x1, y1, x2, y2) 格式的边界框
    bbox2: (x1, y1, x2, y2) 格式的边界框
    # threshold: 以bbox1 为  准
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
    # area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    
    # 计算重叠比例（IoU: Intersection over Union）
    iou = overlap_area / area1
    
    # 如果IoU大于阈值，则认为重叠
    return iou > threshold



def get_same_theme_cards(num=10):
    """
    获取 相同主题 的 卡牌
    """
    # 随机选择 一个 主题
    random_theme_name = random.choice(list(theme_dicts.keys()))
    same_theme_cards = theme_dicts[random_theme_name]
    
    safe_num = min(num, len(same_theme_cards))
    
    if safe_num == 0:
        raise Exception(f"theme_dicts[{random_theme_name}] is empty")
    
    return random.sample(same_theme_cards, safe_num)


def gen_continuous_cards(continuous_card_nums=[2, 10], continuous_card_gaps=[5, 20]):
    """
    连续排列 卡牌
    """
    # 随机选择 连续排列 卡牌 数量
    num_cards = random.randint(continuous_card_nums[0], continuous_card_nums[1])
    
    # 随机选择 连续排列 卡牌 间距
    gap = random.randint(continuous_card_gaps[0], continuous_card_gaps[1])
    
    
    same_theme_cards = get_same_theme_cards(num_cards)
    
    card_width_heights = []
    for card_info in same_theme_cards:
        card_image = Image.open(card_info["img"]).convert("RGBA")
        card_width_heights.append({
            "width": card_image.width,
            "height": card_image.height,
        })
    
    # merge
    # 读取所有卡牌图片和标注
    # card_imgs = []
    card_bboxes = []
    
    
    # same_theme_cards 中 卡牌 高度 最大值
    height = max([card_info["height"] for card_info in card_width_heights])
    # same_theme_cards 中 (卡牌 前 N 张的 x2 + gap)  + 最后一张的 width
    tmp_width = 0
    
    tmp_offset_x = []
    for i, card_info in enumerate(same_theme_cards):
        
        if i == len(same_theme_cards) - 1:
            # 读取所有行
            with open(card_info["ann"], "r") as f:
                lines = f.readlines()
                for line in lines:
                    if line == "":
                        continue
                    label, x1, y1, x2, y2 = line.split(" ")
                    x1 = int(x1)
                    x2 = int(x2)
                    y1 = int(y1)
                    y2 = int(y2)
                    card_bboxes.append((
                        label, x1+tmp_width, y1, x2+tmp_width, y2
                    ))
        else:
            # 只读取第一行
            with open(card_info["ann"], "r") as f:
                # 只读取第一行
                line = f.readline()
                if line == "":
                    continue
                label, x1, y1, x2, y2 = line.split(" ")
                x1 = int(x1)
                x2 = int(x2)
                y1 = int(y1)
                y2 = int(y2)
                card_bboxes.append((
                    label, x1+tmp_width, y1, x2+tmp_width, y2
                ))
        tmp_offset_x.append(tmp_width)
        
        if i == len(same_theme_cards) - 1:
            tmp_width += card_width_heights[-1]["width"]
        else:
            tmp_width += x2 + gap
    
    
    
    
    tmp_image = Image.new("RGBA", (tmp_width, height))
    
    for card_info, offset_x in zip(same_theme_cards, tmp_offset_x):
        # 在 tmp_image 上 绘制 卡牌
        card_image = Image.open(card_info["img"]).convert("RGBA")
        tmp_image.paste(card_image, (offset_x, 0))
        
        
        
    return tmp_image, card_bboxes


def generate_full_image(
    num_cards, 
    output_filename, 
    to_scale_card=True,
    to_rotate_card=True,
    # 连续排列 卡牌
    to_continuous_card=False,
    continuous_card_nums=[2, 10], # 连续排列 卡牌
    continuous_card_gaps=[5, 20], # 连续排列 卡牌 间距
    continuous_card_prob=0.2, # 连续排列 卡牌 概率
    to_draw_border=False):

    # 随机选择一张背景图片
    bg_image = random.choice(bg_file_list)

    # 加载背景图片
    bg = Image.open(bg_image).convert("RGBA")

    # bg 随机 90, 270, 180 旋转
    bg = bg.rotate(random.choice([90, 270, 180, 0]), expand=True)

    # 用于
    tmp_new_bg = bg.copy()
    bg_width, bg_height = bg.size
    
    # 存储所有卡牌的边界框信息，用于避免重叠
    all_ins_bboxes = []
    all_card_bboxes = []
    
    # 存储所有卡牌的标注信息
    annotations = []
    
    if to_continuous_card:
        # 减少 一半
        num_cards = num_cards // 2
        
    
    # 生成指定数量的卡牌
    for i in range(num_cards):
        # 随机选择 card
        card_info = random.choice(card_file_list)
        
        
        bboxes = []
        is_continuous_card = False
        
        
        if to_continuous_card and random.random() < continuous_card_prob:
            is_continuous_card = True
            card, bboxes = gen_continuous_cards(continuous_card_nums, continuous_card_gaps)
        else:
            # single card
            card_image_path = card_info["img"]
            card_ann_path = card_info["ann"]

            card = Image.open(card_image_path).convert("RGBA")

            # 加载标注文件
            with open(card_ann_path, "r") as f:
                lines = f.readlines()
                for line in lines:
                    # line 不为空
                    if line == "":
                        continue
                    label, x1, y1, x2, y2 = line.split(" ")
                    bboxes.append((
                        label, int(x1), int(y1), int(x2), int(y2)
                    ))

        if to_scale_card:
            if is_continuous_card:
                card, bboxes = scale_card(card, bboxes, max_width = bg_width/2, max_height = bg_height/2)
            else:
                card, bboxes = scale_card(card, bboxes, max_width = bg_width/3, max_height = bg_height/3)
                
        if to_rotate_card:
            card, bboxes = rotate_card(card, bboxes)

        max_attempts = 20
        placed = False

        card_width, card_height = card.size
        
        # 随机位置，确保卡牌完全在背景图内
        x = random.randint(0, bg_width - card_width)
        y = random.randint(0, bg_height - card_height)


        bboxes_relative = []
        for bbox in bboxes:
            # 计算旋转后的边界框
            label, x1, y1, x2, y2 = bbox

            bbox_relative = (
                label,
                x1 + x,
                y1 + y,
                x2 + x,
                y2 + y
            )
            bboxes_relative.append(bbox_relative)

        card_relative = (
            x,
            y,
            x + card_width,
            y + card_height
        )

        # if len(all_ins_bboxes) == 0:
        #     all_ins_bboxes = bboxes_relative
        #     all_card_bboxes.append(card_relative)
        #     continue
        
        new_all_ins_bboxes = []
        tmp_new_bg.paste(card, (x, y), card)

        # 检查是否与已有卡牌重叠过多
        for cls_existing_bbox in all_ins_bboxes:
            label, x1, y1, x2, y2 = cls_existing_bbox
            existing_bbox = (x1, y1, x2, y2)
            if check_bbox_overlap(existing_bbox, card_relative, threshold=0.1):
                # print("重叠过多，移除对应 existing_bbox")
                # pre bg image 与 new bg image 比较

                # check same in diff bg
                if check_same_before_after(bg, tmp_new_bg, existing_bbox, threshold=0.85):
                    new_all_ins_bboxes.append(cls_existing_bbox)
            else:
                new_all_ins_bboxes.append(cls_existing_bbox)

        
        
        all_ins_bboxes = new_all_ins_bboxes

        for cls_new_bbox in bboxes_relative:
            all_ins_bboxes.append(cls_new_bbox)
        
        # 绘制到背景图上
        bg.paste(card, (x, y), card)



    if to_draw_border:
        bg = draw_bboxes(bg, all_ins_bboxes)

    # all_ins_bboxes to annotations (YOLO格式)
    for label, x1, y1, x2, y2 in all_ins_bboxes:

        # 计算bbox的中心点坐标
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        # 计算bbox的宽度和高度
        bbox_width = x2 - x1
        bbox_height = y2 - y1
        # 归一化
        center_x /= bg_width
        center_y /= bg_height
        bbox_width /= bg_width
        bbox_height /= bg_height
        # 写入标注文件
        label_ind = classnames.index(label)
        annotations.append(f"{label_ind} {center_x} {center_y} {bbox_width} {bbox_height}")
   
    # 保存最终图像
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    bg.save(output_path)
    
    # 保存标注文件 (YOLO格式)
    annotation_path = os.path.join(OUTPUT_DIR, os.path.splitext(output_filename)[0] + ".txt")
    with open(annotation_path, "w") as f:
        f.write("\n".join(annotations))
    
    return output_path, annotation_path


if __name__ == "__main__":
    # 设置随机种子
    # random.seed(42)
    # 生成多张图像
    num_images = 6000
    start_at = 0
    for i in range(num_images):
        # 随机决定卡牌数量 (2-20)
        num_cards = random.randint(2, 20)
        
        cur = start_at + i
        
        try:
            # 生成图像和标注
            image_path, annotation_path = generate_full_image(
                num_cards, 
                f"gen_poker_train_v3_{cur:05d}.png",
                to_scale_card=True,
                to_rotate_card=True,
                to_continuous_card=True,
                continuous_card_nums=[2, 10], # 连续排列 卡牌
                continuous_card_gaps=[4, 20], # 连续排列 卡牌 间距
                continuous_card_prob=0.3, # 连续排列 卡牌 概率
                to_draw_border=False
            )
        except Exception as e:
            print(f"生成图像 {i+1}/{num_images} 失败: {e}")
            continue
            
        print(f"生成图像 {i+1}/{num_images}: {image_path} 包含 {num_cards} 张卡牌")

    print(f"总共生成了 {num_images} 张图像")

 

