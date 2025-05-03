# 通过 gradio, 将 yolov8 的 注释格式 转换为 obb 格式
import gradio as gr
import cv2
import numpy as np
import os
from pathlib import Path


# 定义处理函数
def convert_yolo_to_obb(image_dir, annotation_dir):
    # 检查目录是否存在
    if not os.path.exists(image_dir):
        return f"图片目录不存在: {image_dir}"
    if not os.path.exists(annotation_dir):
        return f"注释目录不存在: {annotation_dir}"
    
    # 获取所有图片文件
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not image_files:
        return "图片目录中没有找到图片文件"
    
    # 这里添加转换逻辑
    # ...
    
    return f"找到 {len(image_files)} 个图片文件，准备进行转换。\n图片目录: {image_dir}\n注释目录: {annotation_dir}"


# 构建 gradio app 界面
with gr.Blocks(title="YOLOv8 到 OBB 格式转换器") as app:
    gr.Markdown("# YOLOv8 注释格式转换为 OBB 格式")
    
    with gr.Row():
        with gr.Column():
            image_dir = gr.Textbox(label="图片目录路径", placeholder="请输入图片所在的目录路径")
            annotation_dir = gr.Textbox(label="注释目录路径", placeholder="请输入注释文件所在的目录路径")

            output_dir = gr.Textbox(label="输出目录路径", placeholder="请输入输出文件的目录路径")

            convert_btn = gr.Button("开始转换")
        
        with gr.Column():
            output = gr.Textbox(label="转换结果", lines=10)
    
    convert_btn.click(fn=convert_yolo_to_obb, inputs=[image_dir, annotation_dir], outputs=output)
    
    gr.Markdown("## 使用说明")
    gr.Markdown("1. 输入包含图片的目录路径")
    gr.Markdown("2. 输入包含YOLOv8格式注释文件的目录路径")
    gr.Markdown("3. 点击'开始转换'按钮进行格式转换")

# 启动应用
if __name__ == "__main__":
    app.launch()
