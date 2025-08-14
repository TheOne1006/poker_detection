import os
import glob
from PIL import Image, ImageDraw
import random
import math
import numpy as np

from gen import generate_card


# 获取当前脚本所在的目录
current_dir = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = f"{current_dir}/output"


classnames = ['10C', '10D', '10H', '10S', '2C', '2D', '2H', '2S', '3C', '3D', '3H', '3S', '4C', '4D', '4H', '4S', '5C', '5D', '5H', '5S', '6C', '6D', '6H', '6S', '7C', '7D', '7H', '7S', '8C', '8D', '8H', '8S', '9C', '9D', '9H', '9S', 'AC', 'AD', 'AH', 'AS', 'JC', 'JD', 'JH', 'JS', 'KC', 'KD', 'KH', 'KS', 'QC', 'QD', 'QH', 'QS', 'R', 'B']
