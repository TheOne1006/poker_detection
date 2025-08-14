# 通过 gradio, 将 yolov8 的 注释格式 转换为 obb 格式
import gradio as gr
import cv2
import numpy as np
import os
from pathlib import Path
from utils import detect_suits_angle_dirs, xyxy2obb

classnames = ['10C', '10D', '10H', '10S', '2C', '2D', '2H', '2S', '3C', '3D', '3H', '3S', '4C', '4D', '4H', '4S', '5C', '5D', '5H', '5S', '6C', '6D', '6H', '6S', '7C', '7D', '7H', '7S', '8C', '8D', '8H', '8S', '9C', '9D', '9H', '9S', 'AC', 'AD', 'AH', 'AS', 'JC', 'JD', 'JH', 'JS', 'KC', 'KD', 'KH', 'KS', 'QC', 'QD', 'QH', 'QS', 'R', 'B']
# R,B 表示 大王小王

id2classname = {i: classnames[i] for i in range(len(classnames))}


def get_suite_dir(cls_id):
    """
    根据类别ID获取对应的花色目录
    
    :param cls_id: 类别ID
    :return: 花色目录路径
    """
    if cls_id < 0 or cls_id >= len(classnames):
        return None
    
    # 获取类别名称
    class_name = classnames[cls_id]
    
    # 提取花色 (最后一个字符)
    suite = class_name[-1]

    # 如果 suite 是 
    if suite == 'R' or suite == 'B':
        return None
    
    # 映射花色到目录名
    suite_mapping = {
        'C': 'clubs',     # 梅花
        'D': 'diamonds',  # 方块
        'H': 'hearts',    # 红心
        'S': 'spades'     # 黑桃
    }
    
    # 获取对应的目录名
    suite_dir = suite_mapping.get(suite)
    
    if suite_dir is None:
        return None
    
    # 返回完整的目录路径
    # 假设模板目录在项目根目录下的 templates 文件夹中
    return f"templates/suits/{suite_dir}"


# 定义处理函数
def convert_yolo_det_to_obb(image_dir, annotation_dir, selected_file):
    if not selected_file:
        return None
    
    # 构建图片和标注文件的完整路径
    image_path = os.path.join(image_dir, selected_file)
    base_name = os.path.splitext(selected_file)[0]
    label_path = os.path.join(annotation_dir, f"{base_name}.txt")
    
    # 检查文件是否存在
    if not os.path.exists(image_path):
        return None
    if not os.path.exists(label_path):
        return None
    
    # 读取图片
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    # 获取图片尺寸
    height, width, _ = image.shape
    
    # 读取YOLOv8格式的标注
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    # 创建OBB标注文件内容
    obb_annotations = []
    
    # 绘制OBB标注框
    for line in lines:
        line = line.strip().split()
        if len(line) != 5:  # 至少需要类别和4个坐标点
            print("error line: ", line)
            continue
        
        # YOLOv8格式: class_id, x_center, y_center, width, height (归一化坐标)
        class_id = int(line[0])
        x_center = float(line[1]) * width
        y_center = float(line[2]) * height
        box_width = float(line[3]) * width
        box_height = float(line[4]) * height
        
        # 计算矩形框的四个角点坐标（顺时针或逆时针顺序）
        # 假设矩形是水平的，我们可以计算四个角点
        x1 = int(x_center - box_width / 2)
        y1 = int(y_center - box_height / 2)
        x2 = int(x_center + box_width / 2)
        y2 = int(y_center + box_height / 2)

        # 获取  对应的图片 
        source_rect_img = image[y1:y2, x1:x2]


        #  获取 对应的图片 集合
        template_dir = get_suite_dir(class_id)

        if template_dir is None:
            continue

        angle, confidence = detect_suits_angle_dirs(source_rect_img, template_dir)

        print(f"图片 {selected_file} 的旋转角度: {angle}, 置信度: {confidence}")

        # obb_ann = tuple[float, float, float, float, float, float, float, float] (x1, y1, x2, y2, x3, y3, x4, y4)
        obb_points = xyxy2obb((x1, y1, x2, y2), 0)


        # 将OBB点转换为坐标点列表
        points = [(int(obb_points[i]), int(obb_points[i+1])) for i in range(0, len(obb_points), 2)]

         # 定义不同的颜色用于点和线
        colors = [
            (255, 0, 0),    # 蓝色
            (0, 255, 0),    # 绿色
            (0, 0, 255),    # 红色
            (255, 255, 0),  # 青色
        ]
        
        # 绘制每个点
        for i, point in enumerate(points):
            cv2.circle(image, point, 5, colors[i], -1)  # 实心圆
            
        # 绘制连接线，每条线使用不同颜色
        for i in range(4):
            pt1 = points[i]
            pt2 = points[(i + 1) % 4]  # 循环连接到第一个点
            cv2.line(image, pt1, pt2, colors[i], 2)


        # 绘制类别标签
        label = id2classname[class_id]
        label += f" {angle:.2f}"
        cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # 将BGR转换为RGB（Gradio需要RGB格式）
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # # 保存OBB标注文件
    # os.makedirs(output_dir, exist_ok=True)
    # obb_label_path = os.path.join(output_dir, f"{base_name}.txt")
    # with open(obb_label_path, 'w') as f:
    #     f.write('\n'.join(obb_annotations))
    
    return image_rgb



# 定义加载目录函数
def load_directories(image_dir, annotation_dir):
    # 检查目录是否存在
    if not os.path.exists(image_dir):
        return [], f"图片目录不存在: {image_dir}"
    if not os.path.exists(annotation_dir):
        return [], f"注释目录不存在: {annotation_dir}"
    
    # 获取所有图片文件
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not image_files:
        return [], "图片目录中没有找到图片文件"
    
    # 检查每个图片是否有对应的标注文件
    valid_files = []
    for img_file in image_files:
        base_name = os.path.splitext(img_file)[0]
        label_file = os.path.join(annotation_dir, f"{base_name}.txt")
        
        if os.path.exists(label_file):
            valid_files.append(img_file)
    
    if not valid_files:
        return [], "没有找到有效的图片和对应的标注文件"
    
    return gr.Dropdown(choices=valid_files,  value=valid_files[0]), f"找到 {len(valid_files)} 个有效的图片文件"



# 定义加载原始图片函数
def load_origin_image(image_dir, annotation_dir, selected_file):
    if not selected_file:
        return None
    
    # 构建图片和标注文件的完整路径
    image_path = os.path.join(image_dir, selected_file)
    base_name = os.path.splitext(selected_file)[0]
    label_path = os.path.join(annotation_dir, f"{base_name}.txt")
    
    # 检查文件是否存在
    if not os.path.exists(image_path):
        return None
    if not os.path.exists(label_path):
        return None
    
    # 读取图片
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    # 获取图片尺寸
    height, width, _ = image.shape
    
    # 读取YOLOv8格式的标注
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    # 绘制标注框
    for line in lines:
        line = line.strip().split()
        if len(line) < 5:  # 至少需要类别和4个坐标点
            continue
        
        # YOLOv8格式: class_id, x_center, y_center, width, height (归一化坐标)
        class_id = int(line[0])
        x_center = float(line[1]) * width
        y_center = float(line[2]) * height
        box_width = float(line[3]) * width
        box_height = float(line[4]) * height
        
        # 计算矩形框的左上角和右下角坐标
        x1 = int(x_center - box_width / 2)
        y1 = int(y_center - box_height / 2)
        x2 = int(x_center + box_width / 2)
        y2 = int(y_center + box_height / 2)
        
        # 绘制矩形框
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # 绘制类别标签 todo
        label = id2classname[class_id]
        cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # 将BGR转换为RGB（Gradio需要RGB格式）
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    return image_rgb

# 定义预览模式切换函数
def toggle_preview_mode(preview_enabled):
    """切换预览模式"""
    if preview_enabled:
        return gr.update(visible=True), gr.update(visible=True)
    else:
        return gr.update(visible=False), gr.update(visible=False)

# 定义增强预览函数
def enhanced_preview(image_dir, annotation_dir, selected_file, preview_mode):
    """增强预览功能，支持多种预览模式"""
    if not selected_file:
        return None, None, "请选择文件"
    
    # 构建图片和标注文件的完整路径
    image_path = os.path.join(image_dir, selected_file)
    base_name = os.path.splitext(selected_file)[0]
    label_path = os.path.join(annotation_dir, f"{base_name}.txt")
    
    # 检查文件是否存在
    if not os.path.exists(image_path):
        return None, None, f"图片文件不存在: {image_path}"
    if not os.path.exists(label_path):
        return None, None, f"标注文件不存在: {label_path}"
    
    # 读取图片
    image = cv2.imread(image_path)
    if image is None:
        return None, None, "无法读取图片"
    
    height, width, _ = image.shape
    
    # 读取YOLOv8格式的标注
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
    except Exception as e:
        return None, None, f"读取标注文件失败: {str(e)}"
    
    if preview_mode == "边界框预览":
        # 绘制标准边界框
        for line in lines:
            line = line.strip().split()
            if len(line) < 5:
                continue
            
            class_id = int(line[0])
            x_center = float(line[1]) * width
            y_center = float(line[2]) * height
            box_width = float(line[3]) * width
            box_height = float(line[4]) * height
            
            x1 = int(x_center - box_width / 2)
            y1 = int(y_center - box_height / 2)
            x2 = int(x_center + box_width / 2)
            y2 = int(y_center + box_height / 2)
            
            # 绘制边界框
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # 绘制类别标签
            label = id2classname[class_id]
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    elif preview_mode == "OBB预览":
        # 绘制OBB标注框
        for line in lines:
            line = line.strip().split()
            if len(line) != 5:
                continue
            
            class_id = int(line[0])
            x_center = float(line[1]) * width
            y_center = float(line[2]) * height
            box_width = float(line[3]) * width
            box_height = float(line[4]) * height
            
            x1 = int(x_center - box_width / 2)
            y1 = int(y_center - box_height / 2)
            x2 = int(x_center + box_width / 2)
            y2 = int(y_center + box_height / 2)
            
            # 计算OBB点
            obb_points = xyxy2obb((x1, y1, x2, y2), 0)
            points = [(int(obb_points[i]), int(obb_points[i+1])) for i in range(0, len(obb_points), 2)]
            
            # 定义不同的颜色
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
            
            # 绘制每个点
            for i, point in enumerate(points):
                cv2.circle(image, point, 5, colors[i], -1)
                
            # 绘制连接线
            for i in range(4):
                pt1 = points[i]
                pt2 = points[(i + 1) % 4]
                cv2.line(image, pt1, pt2, colors[i], 2)
            
            # 绘制类别标签
            label = id2classname[class_id]
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    elif preview_mode == "卡片信息预览":
        # 显示卡片检测信息
        card_count = {}
        for line in lines:
            line = line.strip().split()
            if len(line) < 5:
                continue
            class_id = int(line[0])
            class_name = id2classname[class_id]
            card_count[class_name] = card_count.get(class_name, 0) + 1
            
            # 绘制边界框
            x_center = float(line[1]) * width
            y_center = float(line[2]) * height
            box_width = float(line[3]) * width
            box_height = float(line[4]) * height
            
            x1 = int(x_center - box_width / 2)
            y1 = int(y_center - box_height / 2)
            x2 = int(x_center + box_width / 2)
            y2 = int(y_center + box_height / 2)
            
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 255), 2)
            cv2.putText(image, class_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        
        # 在左上角显示统计信息
        y_offset = 30
        for card, count in card_count.items():
            text = f"{card}: {count}"
            cv2.putText(image, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            y_offset += 25
    
    # 将BGR转换为RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 生成统计信息
    total_cards = len(lines)
    card_types = {}
    for line in lines:
        line = line.strip().split()
        if len(line) >= 1:
            class_id = int(line[0])
            class_name = id2classname[class_id]
            card_types[class_name] = card_types.get(class_name, 0) + 1
    
    stats_text = f"总检测卡片数: {total_cards}\n"
    for card_type, count in card_types.items():
        stats_text += f"{card_type}: {count}\n"
    
    return image_rgb, stats_text, "预览生成成功"

# 构建 gradio app 界面
with gr.Blocks(title="YOLOv8 到 OBB 格式转换器") as demo:
    gr.Markdown("# YOLOv8 注释格式转换为 OBB 格式")
    
    with gr.Row():
        with gr.Column():
            image_dir = gr.Textbox(
                label="图片目录路径", 
                placeholder="请输入图片所在的目录路径",
                value="/Users/theone/Downloads/tmp/poker/test/images",
                )
            annotation_dir = gr.Textbox(label="注释目录路径", placeholder="请输入注释文件所在的目录路径", value="/Users/theone/Downloads/tmp/poker/test/labels",)

            output_dir = gr.Textbox(label="输出目录路径", placeholder="请输入输出文件的目录路径", value="output")

            # 加载目录
            btn_load_dir = gr.Button("加载目录")

        
        with gr.Column():
            # 加载文件
            file_drop_files = gr.Dropdown(label="文件选择", choices=[], interactive=True)
            load_status = gr.Textbox(label="加载状态", interactive=False)
            
            # 预览模式选择
            preview_mode = gr.Radio(
                label="预览模式",
                choices=["边界框预览", "OBB预览", "卡片信息预览"],
                value="边界框预览",
                interactive=True
            )
            
            # 启用预览开关
            enable_preview = gr.Checkbox(label="启用增强预览", value=True)
    
    with gr.Row():
        with gr.Column():
            # 原始图片
            origin_image = gr.Image(label="原始图片", interactive=False)
        with gr.Column():
            # 增强预览图片
            enhanced_preview_image = gr.Image(label="增强预览", interactive=False)
    
    with gr.Row():
        with gr.Column():
            # 转换后的图片
            after_image = gr.Image(label="转换后的图片", interactive=False)
        with gr.Column():
            # 预览统计信息
            preview_stats = gr.Textbox(label="检测统计", interactive=False, lines=10)
            
            # 转换按钮
            convert_btn = gr.Button("转换")
            # 预览按钮
            preview_btn = gr.Button("刷新预览")
            # 保存按钮

    # 事件绑定
    convert_btn.click(fn=convert_yolo_det_to_obb, inputs=[image_dir, annotation_dir, file_drop_files], outputs=[
        after_image
    ])

    preview_btn.click(
        fn=enhanced_preview,
        inputs=[image_dir, annotation_dir, file_drop_files, preview_mode],
        outputs=[enhanced_preview_image, preview_stats, load_status]
    )

    file_drop_files.change(
        fn=load_origin_image,
        inputs=[image_dir,  annotation_dir, file_drop_files],
        outputs=origin_image 
    )
    
    # 当文件选择变化时，自动刷新预览
    file_drop_files.change(
        fn=enhanced_preview,
        inputs=[image_dir, annotation_dir, file_drop_files, preview_mode],
        outputs=[enhanced_preview_image, preview_stats, load_status]
    )
    
    # 当预览模式变化时，自动刷新预览
    preview_mode.change(
        fn=enhanced_preview,
        inputs=[image_dir, annotation_dir, file_drop_files, preview_mode],
        outputs=[enhanced_preview_image, preview_stats, load_status]
    )
    
    # 绑定加载目录按钮点击事件
    btn_load_dir.click(
        fn=load_directories, 
        inputs=[image_dir, annotation_dir], 
        outputs=[file_drop_files, load_status]
    )

# 启动应用
if __name__ == "__main__":
    demo.launch()
