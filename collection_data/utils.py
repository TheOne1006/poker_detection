import cv2
import numpy as np
import math

def detect_image_angle(image: cv2.UMat, template_path: str) -> tuple[float, float]:
    """
    检测图片与模板的旋转角度
    :param image: 图片
    :param template_path: 模板路径
    :return: 
        - 旋转角度
        - 置信度
    """
    # 使用传入的图像
    img = image
    
    # 读取模板
    template = cv2.imread(template_path)
    if template is None:
        raise FileNotFoundError(f"无法读取模板: {template_path}")
    
    # 检查模板尺寸，确保模板不大于输入图像
    if template.shape[0] > img.shape[0] or template.shape[1] > img.shape[1]:
        # 计算缩放比例，确保模板在两个维度上都小于输入图像
        scale_h = img.shape[0] / template.shape[0] * 0.9  # 留出10%的余量
        scale_w = img.shape[1] / template.shape[1] * 0.9
        scale = min(scale_h, scale_w)
        
        # 缩放模板
        new_width = int(template.shape[1] * scale)
        new_height = int(template.shape[0] * scale)
        template = cv2.resize(template, (new_width, new_height))
        print(f"模板已缩放至 {new_width}x{new_height}")
    
    # 转换为灰度图
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    
    # 存储最佳匹配结果
    best_match_val = -1
    best_angle = 0
    
    # 粗略搜索：在不同角度下进行模板匹配，步长较大以提高效率
    for angle in range(0, 360, 10):  # 每10度检查一次，提高效率
        # 旋转模板
        M = cv2.getRotationMatrix2D((template.shape[1] // 2, template.shape[0] // 2), angle, 1)
        rotated_template = cv2.warpAffine(template_gray, M, (template.shape[1], template.shape[0]))
        
        # 模板匹配
        result = cv2.matchTemplate(img_gray, rotated_template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        
        # 更新最佳匹配
        if max_val > best_match_val:
            best_match_val = max_val
            best_angle = angle
    
    # 中等精度搜索：在最佳角度附近进行更精细的搜索
    fine_start = (best_angle - 10) % 360
    fine_end = (best_angle + 10) % 360
    
    for angle in np.linspace(fine_start, fine_end, 20):  # 在±10度范围内搜索20个点
        M = cv2.getRotationMatrix2D((template.shape[1] // 2, template.shape[0] // 2), angle, 1)
        rotated_template = cv2.warpAffine(template_gray, M, (template.shape[1], template.shape[0]))
        
        result = cv2.matchTemplate(img_gray, rotated_template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        
        if max_val > best_match_val:
            best_match_val = max_val
            best_angle = angle
    
    # 最精细搜索：在最佳角度附近进行更精细的搜索
    finest_start = (best_angle - 2) % 360
    finest_end = (best_angle + 2) % 360
    
    for angle in np.linspace(finest_start, finest_end, 10):  # 在±2度范围内搜索10个点
        M = cv2.getRotationMatrix2D((template.shape[1] // 2, template.shape[0] // 2), angle, 1)
        rotated_template = cv2.warpAffine(template_gray, M, (template.shape[1], template.shape[0]))
        
        result = cv2.matchTemplate(img_gray, rotated_template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        
        if max_val > best_match_val:
            best_match_val = max_val
            best_angle = angle
    
    # 返回旋转角度和置信度
    return best_angle, best_match_val



def xyxy2obb(xyxy, angle) -> tuple[float, float, float, float, float, float, float, float]:
    """
    xyxy: (x1, y1, x2, y2) 
    angle: 0 ~ 360
    转换为 OBB 格式的 (x1, y1, x2, y2, x3, y3, x4, y4)
    根据  angle  进行旋转 成  (x1, y1, x2, y2, x3, y3, x4, y4) 格式
    """

    
    # 提取矩形框的坐标
    x1, y1, x2, y2 = xyxy
    
    # 计算矩形的中心点
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    
    # 计算矩形的宽和高
    width = x2 - x1
    height = y2 - y1
    
    # 将角度转换为弧度
    angle_rad = math.radians(angle)
    
    # 计算旋转矩阵的正弦和余弦值
    cos_theta = math.cos(angle_rad)
    sin_theta = math.sin(angle_rad)
    
    # 计算矩形的四个角点（相对于中心点）
    half_width = width / 2
    half_height = height / 2
    
    # 原始的四个角点（相对于中心点）
    corners = [
        (-half_width, -half_height),  # 左上
        (half_width, -half_height),   # 右上
        (half_width, half_height),    # 右下
        (-half_width, half_height)    # 左下
    ]
    
    # 旋转后的四个角点
    rotated_corners = []
    for x, y in corners:
        # 应用旋转变换
        rotated_x = x * cos_theta - y * sin_theta + center_x
        rotated_y = x * sin_theta + y * cos_theta + center_y
        rotated_corners.append((rotated_x, rotated_y))
    
    # 展平为 (x1, y1, x2, y2, x3, y3, x4, y4) 格式
    obb = []
    for corner in rotated_corners:
        obb.extend(corner)
    
    return obb

def detect_suits_angle_dirs(image, template_dir):
    """
    遍历模板目录下的所有文件，进行模板匹配，返回最佳匹配的旋转角度和置信度
    
    :param image: 输入图像
    :param template_dir: 模板目录路径
    :return: 
        - 最佳匹配的模板文件名
        - 旋转角度
        - 置信度
    """
    import os
    
    # 存储最佳匹配结果
    best_match_val = -1
    best_angle = 0
    best_template = None
    
    # 遍历模板目录下的所有文件
    for template_file in os.listdir(template_dir):
        # 检查文件是否为图像文件
        if template_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            template_path = os.path.join(template_dir, template_file)
            
            try:
                # 对每个模板进行角度检测
                angle, confidence = detect_image_angle(image, template_path)

                print(f"模板 {template_file} 的旋转角度: {angle}, 置信度: {confidence}")
                
                # 更新最佳匹配
                if confidence > best_match_val:
                    best_match_val = confidence
                    best_angle = angle
                    
            except Exception as e:
                print(f"处理模板 {template_file} 时出错: {e}")
    
    if best_angle == 0:
        return 0.0, 0.0
    
    # 返回最佳匹配的模板文件名、旋转角度和置信度
    return best_angle, best_match_val
    
