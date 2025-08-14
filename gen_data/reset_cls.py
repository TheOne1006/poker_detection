import os

classnames = ['10C', '10D', '10H', '10S', '2C', '2D', '2H', '2S', '3C', '3D', '3H', '3S', '4C', '4D', '4H', '4S', '5C', '5D', '5H', '5S', '6C', '6D', '6H', '6S', '7C', '7D', '7H', '7S', '8C', '8D', '8H', '8S', '9C', '9D', '9H', '9S', 'AC', 'AD', 'AH', 'AS', 'JC', 'JD', 'JH', 'JS', 'KC', 'KD', 'KH', 'KS', 'QC', 'QD', 'QH', 'QS', 'R', 'B']


# classnames 交换你位置

classnames_reverse = []

for cls in classnames:
    if cls == "R":
        classnames_reverse.append("R")
    elif cls == "B":
        classnames_reverse.append("B")
    elif cls[0] == "1" and len(cls) == 3:
        # 10C 转换为 C10
        classnames_reverse.append(cls[2] + '10')
    else:
        classnames_reverse.append(cls[1:] + cls[0])


# print(classnames_reverse)


# 读取 gen_data/other/labels/001_c2.txt
# 格式为 cls, x, y, w, h
# 转换 cls 为 classnames 的索引


def reset_cls(ann_file):
    bboxes = []
    need_reset = False
    with open(ann_file, "r") as f:
        lines = f.readlines()
        for line in lines:
            # line 不为空
            if line == "":
                continue
            cls, x1, y1, x2, y2 = line.split(" ")
            try:
                reverse_ind = classnames_reverse.index(cls)
                need_reset = True
                cls = classnames[reverse_ind]
            except ValueError:
                pass
            bboxes.append([
                cls, x1, y1, x2, y2
            ])

    # 重新写入
    if not need_reset:
        return
    with open(ann_file, "w") as f:
        for bbox in bboxes:
            f.write(" ".join(bbox))


current_dir = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    target_dir = f"{current_dir}/other/labels"
    # reset_cls(demo)

    # 所有 /other/labels/*.txt

    for filename in os.listdir(target_dir):
        if filename.endswith(('.txt')):
            reset_cls(os.path.join(target_dir, filename))
