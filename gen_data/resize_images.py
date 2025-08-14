# 将 gen_data/output/*.png .jpg 图片resize到 最小 边长 到 540 - 980 之间

import os
from PIL import Image
import glob
from tqdm import tqdm
import random

def resize_image(image_path, min_size=540, max_size=980):
    # 打开图片
    with Image.open(image_path) as img:
        # 获取原始尺寸
        width, height = img.size
        
        # 随机选择一个尺寸
        random_size = random.randint(min_size, max_size)
        
        # 最大边长 随机等比缩放至 random_size 
        
        # 计算缩放比例
            # 最大边长 随机等比缩放至 random_size 
        # 计算缩放比例
        if width > height:
            ratio = random_size / width
        else:
            ratio = random_size / height
        
        # 计算新的尺寸
        new_width = int(width * ratio)
        new_height = int(height * ratio)
        
        # 调整图片大小
        resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # 转换成 jpg
        resized_img = resized_img.convert('RGB')
        
        jpg_image_path = image_path.replace('.png', '.jpg')
        
        # 保存调整后的图片
        resized_img.save(jpg_image_path, quality=95)
        
        # 删除原始图片
        os.remove(image_path)

current_dir = os.path.dirname(os.path.abspath(__file__))

def main():
    # 获取所有PNG图片 转换成 jpg
    image_pattern = f'{current_dir}/gen_train/*.png'
    image_files = glob.glob(image_pattern)
    
    if not image_files:
        print(f"在 {current_dir}/gen_train/ 目录下没有找到PNG图片")
        return
        
    print(f"找到 {len(image_files)} 个PNG图片")
    
    # 使用tqdm显示进度
    for image_path in tqdm(image_files, desc="处理图片"):
        try:
            resize_image(image_path)
        except Exception as e:
            print(f"\n处理图片 {image_path} 时出错: {str(e)}")
    
    print("所有图片处理完成！")

if __name__ == "__main__":
    main()

