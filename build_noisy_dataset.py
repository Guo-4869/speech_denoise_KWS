"""
build_noisy_dataset.py
为干净音频添加多种噪声 + 随机 SNR（0~10 dB），并自动划分训练/测试集
遍历 CLEAN_DIR 下所有文件夹，直接放在关键词文件夹下
"""
import os
import random
from glob import glob
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from Noise_Maker import add_noise_by_snr

# ========== 用户配置区 ==========
CLEAN_DIR   = "./dataset/GSCD"          # 父目录，包含所有类别的文件夹
NOISE_DIRS  = ["./dataset/16knoise"]
OUTPUT_ROOT = "./dataset/GSCD_20dB"
SNR_RANGE   = (20, 20)
AUDIO_EXTS  = ('.wav', '.flac', '.ogg', '.aiff', '.au', '.mp3')
SEED        = 42
NUM         = 1
MAXCount    = 2000                      # 每个类别的最大音频数量
TEST_RATIO  = 0.2                       # 测试集比例
# =================================

random.seed(SEED)

def list_files(root_dir, exts):
    """递归列出所有匹配扩展名的文件"""
    files = []
    for ext in exts:
        pattern = os.path.join(root_dir, '**', f'*{ext}')
        files.extend(glob(pattern, recursive=True))
    return files

def get_all_categories(clean_dir):
    """获取 CLEAN_DIR 下的所有类别文件夹"""
    categories = []
    for item in os.listdir(clean_dir):
        item_path = os.path.join(clean_dir, item)
        if os.path.isdir(item_path):
            categories.append(item)
    return categories

def build_dataset():
    # 获取所有类别
    categories = get_all_categories(CLEAN_DIR)
    if not categories:
        raise RuntimeError(f"未在 {CLEAN_DIR} 找到任何子文件夹")
    
    print(f"找到 {len(categories)} 个类别: {categories}")
    
    noise_files = []
    for nd in NOISE_DIRS:
        noise_files.extend(list_files(nd, AUDIO_EXTS))
    
    if not noise_files:
        raise RuntimeError(f"未在 {NOISE_DIRS} 找到任何噪声")

    print(f"找到 {len(noise_files)} 条噪声")

    # 处理每个类别
    for category in categories:
        print(f"\n正在处理类别: {category}")
        category_clean_dir = os.path.join(CLEAN_DIR, category)
        clean_files = list_files(category_clean_dir, AUDIO_EXTS)
        
        if not clean_files:
            print(f"警告: 类别 {category} 中没有找到音频文件，跳过")
            continue
            
        print(f"类别 {category} 找到 {len(clean_files)} 条干净音频")

        # 限制每个类别的最大数量
        if len(clean_files) > MAXCount:
            clean_files = random.sample(clean_files, MAXCount)
            print(f"随机选取 {len(clean_files)} 条干净音频")

        # 划分训练集和测试集
        train_clean, test_clean = train_test_split(
            clean_files, test_size=TEST_RATIO, random_state=SEED
        )
        
        print(f"类别 {category}: 训练集 {len(train_clean)} 条, 测试集 {len(test_clean)} 条")

        # 处理训练集
        process_subset(train_clean, noise_files, "train", category)
        
        # 处理测试集
        process_subset(test_clean, noise_files, "test", category)

    print("\n全部完成！")

def process_subset(clean_files, noise_files, subset_name, category):
    """处理子集（训练集或测试集）的特定类别"""
    output_dir = os.path.join(OUTPUT_ROOT, subset_name, category)
    os.makedirs(output_dir, exist_ok=True)
    
    for clean_path in tqdm(clean_files, desc=f"Processing {category} {subset_name}"):
        base_name = os.path.splitext(os.path.basename(clean_path))[0]
        
        for i in range(NUM):
            noise_path = random.choice(noise_files)
            snr_db     = round(random.uniform(*SNR_RANGE), 1)

            # 生成输出文件名
            noise_base = os.path.splitext(os.path.basename(noise_path))[0]
            out_name = f"{base_name}+{noise_base}+{snr_db}dB.wav"
            out_path = os.path.join(output_dir, out_name)

            # 若已存在则跳过，避免重复计算
            if os.path.isfile(out_path):
                continue

            try:
                # 直接生成到目标目录
                add_noise_by_snr(clean_path, output_dir, snr_db, noise_path)
                
                # 重命名文件（如果需要）
                generated = os.path.join(output_dir, f"noisy_{snr_db}dB_{os.path.basename(clean_path)}")
                if os.path.isfile(generated):
                    os.rename(generated, out_path)
                    
            except Exception as e:
                print(f"[ERROR] 处理 {clean_path} + {noise_path} 失败：{e}")

if __name__ == "__main__":
    build_dataset()