# https://hlddz.huanle.qq.com/res/SceneUI/SceneUI_high/32013000.jpg

# 32013000.jpg 
# 32013002.jpg 
# 32013011.jpg 
# 32013004.jpg 
# 32013009.jpg 
# 32013062.jpg 
# 32013003.jpg 
# 32013001.jpg 
# 32013166.jpg 
# 32013162.jpg
# 32013158.jpg 
# 32013146.jpg 
# 32013145.jpg 
# 32013148.jpg 
# 32013139.jpg 
# 32013125.jpg 
# 32013131.jpg 
# 32013122.jpg 
# 32013115.jpg 
# 32013113.jpg
# 32013107.jpg 
# 32013094.jpg 
# 32013083.jpg 
# 32013069.jpg 
# 32013081.jpg
# 32013044.jpg
# 32013035.jpg
# 32013028.jpg
# 32013023.jpg

images = [
    "32013000.jpg",
    "32013002.jpg",
    "32013011.jpg",
    "32013004.jpg",
    "32013009.jpg",
    "32013062.jpg",
    "32013003.jpg",
    "32013001.jpg",
    "32013166.jpg",
    "32013162.jpg",
    "32013158.jpg",
    "32013146.jpg",
    "32013145.jpg",
    "32013148.jpg",
    "32013139.jpg",
    "32013125.jpg",
    "32013131.jpg",
    "32013122.jpg",
    "32013115.jpg",
    "32013113.jpg",
    "32013107.jpg",
    "32013094.jpg",
    "32013083.jpg",
    "32013069.jpg",
    "32013081.jpg",
    "32013044.jpg",
    "32013035.jpg",
    "32013028.jpg",
    "32013023.jpg", 
]

import requests
import os

base_url = "https://hlddz.huanle.qq.com/res/SceneUI/SceneUI_high/"


current_dir = os.path.dirname(os.path.abspath(__file__))


def download_bg(url, path):
    if os.path.exists(path):
        return
    print(url)
    r = requests.get(url)
    with open(path, 'wb') as f:
        f.write(r.content)


for image in images:
    url = base_url + image
    path = current_dir + "/" + image
    download_bg(url, path)


