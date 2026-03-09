# 这个代码的目的是
# 可视化一些样本
# 这个代码先会加载parquet文件
# 然后先展示文件结构
# 之后随机9个可以成功下载的图片
# 利用plt画出来
import pandas as pd
import pyarrow.parquet as pq
import requests
from PIL import Image
from io import BytesIO
import matplotlib.pyplot as plt
import numpy as np
import os
import time
import random
from tqdm import tqdm
import concurrent.futures
import threading
import json

# 配置参数
METADATA_PATH = "/nas/datasets/LAION400M/romainbeaumont/laion400m/versions/1/part-00000-5b54c5d5-bbcf-484d-a2ce-0d6f73df1a36-c000.snappy.parquet"  # 替换为你的元数据文件路径
SAMPLE_SIZE = 1000  # 可视化的样本数量
IMAGE_WIDTH = 300  # 显示图像的宽度
DOWNLOAD_TIMEOUT = 1  # 下载超时时间（秒）
MAX_RETRIES = 1  # 最大重试次数
MAX_ATTEMPTS = 10000000000000000  # 最大尝试次数（寻找可访问URL）
USE_RECENT_ENTRIES = True  # 优先使用最近的条目（更可能有效）
THREAD_POOL_SIZE = 8  # 并行下载线程数

# 全局变量用于跟踪进度
successful_downloads = 0
failed_urls = set()
lock = threading.Lock()

def load_metadata(file_path):
    """加载元数据文件（支持Parquet、CSV和JSONL格式）"""
    print(f"正在加载元数据文件: {file_path}")
    
    if file_path.endswith('.parquet'):
        # 检查文件大小以确定是否使用Dask
        file_size_gb = os.path.getsize(file_path) / (1024 ** 3)
        
        if file_size_gb > 1:  # 大于1GB的文件
            try:
                import dask.dataframe as dd
                print(f"文件较大 ({file_size_gb:.2f} GB)，使用Dask加载...")
                df = dd.read_parquet(file_path).compute()
                print(f"成功加载 {len(df)} 条记录")
                return df
            except ImportError:
                print("警告: Dask未安装，将使用PyArrow加载整个文件")
        
        # 使用PyArrow加载Parquet文件
        print("使用PyArrow加载Parquet文件...")
        try:
            table = pq.read_table(file_path)
            df = table.to_pandas()
            print(f"成功加载 {len(df)} 条记录")
            return df
        except Exception as e:
            print(f"加载Parquet文件失败: {str(e)}")
            raise
    
    elif file_path.endswith('.csv'):
        print("加载CSV文件...")
        return pd.read_csv(file_path)
    
    elif file_path.endswith('.jsonl'):
        print("加载JSONL文件...")
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="读取JSONL"):
                try:
                    data.append(eval(line))
                except:
                    continue
        return pd.DataFrame(data)
    
    else:
        raise ValueError("不支持的文件格式。请使用 .parquet, .csv 或 .jsonl")

def download_image(url, max_retries=MAX_RETRIES):
    """下载单张图片，支持重试"""
    global failed_urls
    
    # 跳过已知失败的URL
    if url in failed_urls:
        return None
        
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'image/webp,image/apng,image/*,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.9',
        'Connection': 'keep-alive'
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.get(url, headers=headers, timeout=DOWNLOAD_TIMEOUT)
            response.raise_for_status()
            
            # 检查内容类型是否为图像
            content_type = response.headers.get('Content-Type', '')
            if 'image' not in content_type:
                with lock:
                    failed_urls.add(url)
                return None
                
            img = Image.open(BytesIO(response.content))
            return img.convert('RGB')  # 统一转换为RGB模式
            
        except Exception as e:
            if attempt < max_retries - 1:
                sleep_time = (attempt + 1) * 2  # 指数退避
                time.sleep(sleep_time)
            else:
                with lock:
                    failed_urls.add(url)
                return None
    
    return None

def find_accessible_samples(df, sample_size=SAMPLE_SIZE, max_attempts=MAX_ATTEMPTS):
    """寻找可访问的样本"""
    print(f"正在寻找 {sample_size} 个可访问的样本...")
    
    # 尝试不同的排序策略
    strategies = [
        # ("原始顺序", df),
        ("随机顺序", df.sample(frac=1)),
        # ("最近添加", df.sort_values(by=df.columns[0], ascending=False) if len(df.columns) > 0 else df)
    ]
    
    successful_samples = []
    
    for strategy_name, sample_df in strategies:
        print(f"尝试策略: {strategy_name}")
        attempts = 0
        
        while len(successful_samples) < sample_size and attempts < max_attempts:
            # 获取下一批候选样本
            batch_size = min(10, max_attempts - attempts)
            candidates = sample_df.iloc[attempts:attempts+batch_size]
            attempts += batch_size
            
            # 并行下载图片
            with concurrent.futures.ThreadPoolExecutor(max_workers=THREAD_POOL_SIZE) as executor:
                future_to_url = {}
                
                for _, row in candidates.iterrows():
                    url = row.get('URL') or row.get('url') or row.get('image_url')
                    caption = row.get('TEXT')
                    WIDTH = row.get('WIDTH')
                    HEIGHT = row.get('HEIGHT')
                    print('url: {}, caption: {}, WIDTH: {}, HEIGHT: {}'.format(url, caption, WIDTH, HEIGHT))
                    if not url or WIDTH < 1024 or HEIGHT < 1024:
                        continue
                        
                    future = executor.submit(download_image, url)
                    future_to_url[future] = (row, url, caption, HEIGHT, WIDTH)
                
                for future in concurrent.futures.as_completed(future_to_url):
                    row, url, caption, HEIGHT, WIDTH = future_to_url[future]
                    try:
                        img = future.result()
                        if img:
                            with lock:
                                if len(successful_samples) < sample_size:
                                    successful_samples.append((row, img, caption, HEIGHT, WIDTH))
                                    print(f"成功找到 {len(successful_samples)}/{sample_size} 个样本")
                    except Exception as e:
                        pass
            
            # 如果已经找到足够样本，提前退出
            if len(successful_samples) >= sample_size:
                break
        
        # 如果已经找到足够样本，提前退出策略循环
        if len(successful_samples) >= sample_size:
            break
    
    # 如果仍然没有足够样本，尝试放宽条件
    if len(successful_samples) < sample_size:
        print(f"警告: 只找到 {len(successful_samples)} 个可访问样本，尝试放宽条件...")
        
        # 尝试不使用重试机制
        remaining_needed = sample_size - len(successful_samples)
        candidates = df.sample(n=min(remaining_needed * 5, len(df)))
        
        for _, row in tqdm(candidates.iterrows(), total=len(candidates), desc="放宽条件搜索"):
            if len(successful_samples) >= sample_size:
                break
                
            url = row.get('URL') or row.get('url') or row.get('image_url')
            if not url or url in failed_urls:
                continue
                
            img = download_image(url, max_retries=1)  # 只尝试一次
            if img:
                successful_samples.append((row, img))
                print(f"放宽条件后找到 {len(successful_samples)}/{sample_size} 个样本")
    
    return successful_samples[:sample_size]  # 返回所需数量的样本

def visualize_samples(samples, sample_size=SAMPLE_SIZE):
    """可视化样本"""
    print(f"准备可视化 {len(samples)} 个样本...")
    
    # 创建网格布局
    rows = int(np.ceil(np.sqrt(sample_size)))
    cols = int(np.ceil(sample_size / rows))
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 15))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for i, (row, img, caption, HEIGHT, WIDTH) in enumerate(samples):
        if i >= len(axes):
            break
            
        ax = axes[i]
        
        # 调整大小保持比例
        ratio = IMAGE_WIDTH / float(img.size[0])
        new_height = int(float(img.size[1]) * ratio)
        img = img.resize((IMAGE_WIDTH, new_height))
        
        ax.imshow(img)
        
        # 获取文本描述
        text = row.get('TEXT') or row.get('text') or row.get('caption') or ""
        title = f"ID: {row.get('ID', '')}\n{text[:50]}..." if text else f"ID: {row.get('ID', '')}"
        ax.set_title(title, fontsize=8)
        ax.axis('off')
    
    # 隐藏多余子图
    for j in range(len(samples), len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    plt.savefig("laion_samples.png", dpi=150)
    print("可视化结果已保存为 laion_samples.png")
    plt.show()

def save_samples(successful_samples, root='/nas/datasets/LAION400M/HR1000'):
    os.makedirs(root, exist_ok=True)
    os.makedirs(root+'/imgs', exist_ok=True)
    idx = -1
    label_dict = {}
    
    for item in successful_samples:
        idx += 1
        row, img, caption, HEIGHT, WIDTH = item
        imgpath = os.sep.join([root, 'imgs', str(idx)+'.png'])
        try:
            img.save(imgpath)
            label_dict[caption] = {'imgpath':imgpath, 'height': HEIGHT, 'width':WIDTH}
        except:
            print('skip row: {}'.format(row))
    with open(os.sep.join([root, 'label.json']), 'w') as f:
        json.dump(label_dict, f)
        
        

def check_columns(df):
    """检查并打印数据框的列信息"""
    print("\n数据框列信息:")
    print(df.dtypes)
    print("\n前5行数据:")
    print(df.head())
    
    # 检查关键列是否存在
    possible_url_cols = ['URL', 'url', 'image_url', 'image_url', 'img_url', 'image', 'link']
    possible_text_cols = ['TEXT', 'text', 'caption', 'TEXTUAL_CONTENT', 'description', 'alt_text']
    
    url_col = next((col for col in possible_url_cols if col in df.columns), None)
    text_col = next((col for col in possible_text_cols if col in df.columns), None)
    
    print(f"\n检测到的URL列: {url_col}")
    print(f"检测到的文本列: {text_col}")
    
    return url_col, text_col

if __name__ == "__main__":
    # 安装必要库的提示
    try:
        import pyarrow
    except ImportError:
        print("缺少pyarrow库，正在尝试安装...")
        import subprocess
        subprocess.check_call(["pip", "install", "pyarrow"])
        import pyarrow
    
    # 加载元数据
    try:
        df = load_metadata(METADATA_PATH)
    except Exception as e:
        print(f"加载元数据失败: {str(e)}")
        exit(1)
    
    # 检查列信息
    url_col, text_col = check_columns(df)
    
    # 如果列名不匹配，尝试重命名
    if url_col and url_col != 'URL':
        df.rename(columns={url_col: 'URL'}, inplace=True)
    if text_col and text_col != 'TEXT':
        df.rename(columns={text_col: 'TEXT'}, inplace=True)
    
    # 确保有必要的列
    if 'URL' not in df.columns:
        print("错误: 找不到URL列！")
        exit(1)
    
    # 寻找可访问的样本
    successful_samples = find_accessible_samples(df, SAMPLE_SIZE)
    
    if len(successful_samples) < SAMPLE_SIZE:
        print(f"警告: 只找到 {len(successful_samples)} 个可访问样本，而不是请求的 {SAMPLE_SIZE} 个")
    
    # 可视化样本
    save_samples(successful_samples)
    visualize_samples(successful_samples, len(successful_samples))