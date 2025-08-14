global paper
import requests
import os

# 进度条
import tqdm

paper = 0
client_id = "0k_UnfX2_ng9dAxNHbLZ50Og4fBh8rrRbbPjjwx77Q4"
# query = "background" paper nature
query = "nature"

current_dir = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = f"{current_dir}/bg"

def get_list(page=1):
    url = f"https://api.unsplash.com/search/photos?query={query}&per_page=30&client_id={client_id}&page={page}"

    response = requests.get(url)
    data = response.json()
    results = data["results"]
    urls = [result["urls"]["regular"] for result in results]
    return urls

def format_urls(urls):
    # 解析 urls array 里的 url 点的 w 如果不在 900 - 2000 范围之内则修改为 900
    formatted_urls = []
    for url in urls:
        # 解析URL
        if 'w=' in url:
            # 分割URL获取宽度参数
            parts = url.split('w=')
            width_str = parts[1].split('&')[0] if '&' in parts[1] else parts[1]
            try:
                width = int(width_str)
                # 检查宽度范围
                if width < 900 or width > 2000:
                    # 替换宽度参数为900
                    new_url = parts[0] + 'w=900' + (parts[1][len(width_str):] if '&' in parts[1] else '')
                    formatted_urls.append(new_url)
                else:
                    formatted_urls.append(url)
            except ValueError:
                # 如果宽度参数不是有效的数字，保持原URL不变
                formatted_urls.append(url)
        else:
            # 如果URL中没有宽度参数，保持原URL不变
            formatted_urls.append(url)
    
    return formatted_urls

def get_online_bg(page=1):
    urls = get_list(page)
    urls = format_urls(urls)
    # 下载 urls 的图片 
    for url in tqdm.tqdm(urls):
        # url 是图片链接 以原本名字保存，下载 到 OUTPUT_DIR 目录下
        # 下载图片
        response = requests.get(url)
        # print(url)
        image_name = url.split("/")[-1]
        # 忽略掉 & 后面的参数
        image_name = image_name.split("?")[0]
        # print(f"正在下载 {image_name}")
        # 保存图片
        with open(f"{OUTPUT_DIR}/{image_name}.jpg", "wb") as f:
            f.write(response.content)

    return urls



if __name__ == '__main__':

    for i in range(0, 100):
        print(f"currrent page is {i}")
        try:
            get_online_bg(i)
            continue
        except:
            print(f"page {i} error")

        get_online_bg(i)
