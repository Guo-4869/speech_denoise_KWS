#!/usr/bin/env python3
"""
GSCD 目录结构适配版
CNN+LSTM 去噪 MFCC + CNN 关键词识别
"""
import os
import random
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import *
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# ---------- 超参 ----------
SR = 16000
N_MFCC = 10
FRAME_LEN = 1024
FRAME_STEP = 512
NUM_CLASSES = 10   # left=0, right=1  可改
BATCH = 32
EPOCHS = 100
ALPHA = 0.1       # MSE vs CE 权重

# 修改为实际的关键词数量
NUM_CLASSES = 10   # 根据你的关键词数量修改
CLASS_NAMES = ['left', 'right', 'up', 'down', 'yes', 'no', 'stop', 'go', 'on', 'off']  # 根据实际情况修改

# 修改保存路径，避免与之前的混淆
CKPT = f'se+kws_{NUM_CLASSES}item_0dB_weights_32f'
LOGS = f'se+kws_{NUM_CLASSES}item_0dB_logs_32f'
TEST_RESULTS = f'se+kws_{NUM_CLASSES}item_0dB_test_results_32f'
os.makedirs(CKPT, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)
os.makedirs(TEST_RESULTS, exist_ok=True)

# ----------  reproducibility ----------
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# ---------- 工具 ----------
def read_wave(path):
    audio = tf.io.read_file(path)
    audio, _ = tf.audio.decode_wav(audio, desired_channels=1)
    return tf.squeeze(audio, axis=-1)

def fix_len(audio, L=SR):
    """
    将音频固定为 L 个采样点，不足补 0，超出截断。
    输入: 1-D tensor 任意长度
    输出: 1-D tensor 长度 L
    """
    audio = tf.squeeze(audio)          # 确保 1-D
    audio_len = tf.shape(audio)[0]
    # 截断或补 0
    audio = tf.cond(audio_len > L,
                    lambda: audio[:L],
                    lambda: tf.pad(audio, [[0, L - audio_len]]))
    return audio

def extract_mfcc(audio):
    audio = fix_len(audio)                       # (16000,)
    stft = tf.signal.stft(audio,
                          frame_length=FRAME_LEN,
                          frame_step=FRAME_STEP)
    mag = tf.abs(stft)                           # (T, F)
    # ****** 固定频点数 ******
    num_bins = FRAME_LEN // 2 + 1                # = 513
    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=80,
        num_spectrogram_bins=num_bins,
        sample_rate=SR,
        lower_edge_hertz=80.0,
        upper_edge_hertz=7600.0)
    mel = tf.tensordot(mag, mel_matrix, 1)
    log_mel = tf.math.log(mel + 1e-6)
    mfcc = tf.signal.mfccs_from_log_mel_spectrograms(log_mel)[..., :N_MFCC]
    return mfcc

def map_fn(noisy_path, clean_path, label):
    noisy_mfcc = extract_mfcc(read_wave(noisy_path))
    clean_mfcc = extract_mfcc(read_wave(clean_path))
    label = tf.cast(label, tf.int32)
    return noisy_mfcc, clean_mfcc, label

def map_fn_test(noisy_path, label):
    noisy_mfcc = extract_mfcc(read_wave(noisy_path))
    label = tf.cast(label, tf.int32)
    return noisy_mfcc, label

def build_dataset(paths_labels, shuffle=True):
    noisy, clean, labels = zip(*paths_labels)
    ds = tf.data.Dataset.from_tensor_slices((list(noisy), list(clean), list(labels)))
    ds = ds.map(map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle: ds = ds.shuffle(1000)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

def build_test_dataset(noisy_paths, labels):
    ds = tf.data.Dataset.from_tensor_slices((list(noisy_paths), list(labels)))
    ds = ds.map(map_fn_test, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

# ---------- 扫描 GSCD 目录 ----------
# def scan_gscd(data_dir):
#     pairs = []
#     for side in ['left', 'right']:
#         clean_dir = os.path.join(data_dir, 'clean', side)
#         noisy_dir = os.path.join(data_dir, 'noisy', side)
#         assert os.path.isdir(clean_dir) and os.path.isdir(noisy_dir), \
#             f"Missing {clean_dir} or {noisy_dir}"

#         # clean: 基础名 -> 完整路径
#         clean_files = {os.path.splitext(f)[0]: os.path.join(clean_dir, f)
#                        for f in os.listdir(clean_dir) if f.lower().endswith('.wav')}

#         # noisy: 完整文件名 -> 完整路径
#         noisy_files = {f: os.path.join(noisy_dir, f)
#                        for f in os.listdir(noisy_dir) if f.lower().endswith('.wav')}

#         # 按前缀匹配
#         side_pairs = []
#         for base_name, clean_path in clean_files.items():
#             # 找前缀匹配：noisy 文件名以 "base_name+" 开头
#             matched = [nf for nf in noisy_files.keys() if nf.startswith(base_name + '+')]
#             if not matched:
#                 print(f"[WARN] {side}: no noisy match for {base_name}")
#                 continue
#             # 只取第一个匹配（可扩展：随机/指定噪声/SNR）
#             noisy_path = noisy_files[matched[0]]
#             label = 0 if side == 'left' else 1
#             side_pairs.append((noisy_path, clean_path, label))
#         pairs += side_pairs
#         print(f"[INFO] {side}: matched {len(side_pairs)} pairs")
#     print(f"[INFO] Total pairs: {len(pairs)}")
#     return pairs

def scan_gscd(data_dir):
    """扫描训练数据集，支持多个关键词"""
    pairs = []
    
    # 获取所有关键词目录
    clean_base_dir = './datasets/train_10item_clean/clean'
    noisy_base_dir = os.path.join(data_dir, 'noisy')
    
    if not os.path.exists(clean_base_dir) or not os.path.exists(noisy_base_dir):
        raise ValueError(f"Missing clean or noisy directory in {data_dir}")
    
    # 获取所有关键词（子目录名）
    keywords = [d for d in os.listdir(clean_base_dir) 
                if os.path.isdir(os.path.join(clean_base_dir, d))]
    
    print(f"[INFO] Found keywords: {keywords}")
    
    # 创建关键词到标签的映射
    keyword_to_label = {keyword: idx for idx, keyword in enumerate(keywords)}
    
    for keyword in keywords:
        clean_dir = os.path.join(clean_base_dir, keyword)
        noisy_dir = os.path.join(noisy_base_dir, keyword)
        
        if not os.path.isdir(clean_dir):
            print(f"[WARN] Missing clean directory for {keyword}: {clean_dir}")
            continue
        if not os.path.isdir(noisy_dir):
            print(f"[WARN] Missing noisy directory for {keyword}: {noisy_dir}")
            continue

        # clean: 基础名 -> 完整路径
        clean_files = {os.path.splitext(f)[0]: os.path.join(clean_dir, f)
                       for f in os.listdir(clean_dir) if f.lower().endswith('.wav')}

        # noisy: 基础名 -> 文件列表
        noisy_files = {}
        for f in os.listdir(noisy_dir):
            if f.lower().endswith('.wav'):
                base_name = f.split('+')[0]  # 去掉噪声后缀
                if base_name not in noisy_files:
                    noisy_files[base_name] = []
                noisy_files[base_name].append(os.path.join(noisy_dir, f))

        # 按基础名匹配
        keyword_pairs = []
        for base_name, clean_path in clean_files.items():
            if base_name in noisy_files:
                for noisy_path in noisy_files[base_name]:
                    label = keyword_to_label[keyword]
                    keyword_pairs.append((noisy_path, clean_path, label))
            else:
                print(f"[WARN] {keyword}: no noisy match for {base_name}")
        
        pairs += keyword_pairs
        print(f"[INFO] {keyword}: matched {len(keyword_pairs)} pairs")
    
    print(f"[INFO] Total pairs: {len(pairs)}")
    print(f"[INFO] Label mapping: {keyword_to_label}")
    return pairs, keyword_to_label

def scan_test_gscd(data_dir):
    """扫描测试数据集，支持多个关键词"""
    pairs = []
    
    # 获取所有关键词目录
    noisy_base_dir = os.path.join(data_dir, 'noisy')
    
    if not os.path.exists(noisy_base_dir):
        raise ValueError(f"Missing noisy directory in {data_dir}")
    
    # 获取所有关键词（子目录名）
    keywords = [d for d in os.listdir(noisy_base_dir) 
                if os.path.isdir(os.path.join(noisy_base_dir, d))]
    
    print(f"[INFO] Found test keywords: {keywords}")
    
    # 创建关键词到标签的映射
    keyword_to_label = {keyword: idx for idx, keyword in enumerate(keywords)}
    
    for keyword in keywords:
        noisy_dir = os.path.join(noisy_base_dir, keyword)
        
        if not os.path.isdir(noisy_dir):
            print(f"[WARN] Missing test directory for {keyword}: {noisy_dir}")
            continue

        # 获取所有测试音频文件
        noisy_files = [os.path.join(noisy_dir, f) 
                      for f in os.listdir(noisy_dir) if f.lower().endswith('.wav')]
        
        label = keyword_to_label[keyword]
        for noisy_path in noisy_files:
            pairs.append((noisy_path, label))
        
        print(f"[INFO] {keyword}: found {len(noisy_files)} test files")
    
    print(f"[INFO] Total test files: {len(pairs)}")
    print(f"[INFO] Test label mapping: {keyword_to_label}")
    return pairs, keyword_to_label



# ---------- 模型 ----------
# class Denoiser(Model):
#     def __init__(self):
#         super().__init__()
#         self.c1 = Conv1D(32, 3, padding='same', activation='relu')
#         self.lstm = LSTM(32, return_sequences=True)
#         self.c2 = Conv1D(N_MFCC, 3, padding='same', activation='linear')
#     def call(self, x):
#         x = self.c1(x)
#         x = self.lstm(x)
#         return self.c2(x)

class Denoiser(Model):
    def __init__(self):
        super().__init__()
        # 增加网络容量
        self.c1 = Conv1D(32, 5, padding='same', activation='relu')
        self.c2 = Conv1D(64, 3, padding='same', activation='relu')
        
        # 双向GRU捕获时序信息
        self.bi_gru = Bidirectional(GRU(32, return_sequences=True))
        
        # 解码部分
        self.c3 = Conv1D(32, 3, padding='same', activation='relu')
        self.output_layer = Conv1D(N_MFCC, 1, padding='same', activation='linear')
        
        # 添加残差连接
        self.skip_conv = Conv1D(N_MFCC, 1, padding='same')
    
    def call(self, x):
        # 残差连接
        skip = self.skip_conv(x)
        
        x = self.c1(x)
        x = self.c2(x)
        x = self.bi_gru(x)
        x = self.c3(x)
        x = self.output_layer(x)
        
        # 残差连接
        return x + skip

class KWSclassifier(Model):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # 添加通道维度 (batch, time, mfcc) -> (batch, time, mfcc, 1)
        self.reshape = Reshape((-1, N_MFCC, 1))
        
        # 第一层卷积
        self.conv1 = Conv2D(10, (8, 4), padding='same')
        self.bn1 = BatchNormalization(scale=False)
        self.relu1 = ReLU()
        
        # 深度可分离卷积
        self.dw_conv = DepthwiseConv2D((3, 3), use_bias=False, padding='same')
        self.bn2 = BatchNormalization(scale=False)
        self.relu2 = ReLU()
        
        # 逐点卷积
        self.pw_conv = Conv2D(10, (1, 1), padding='same')
        self.bn3 = BatchNormalization(scale=False)
        self.relu3 = ReLU()
        
        # 最大池化
        self.pool = MaxPooling2D((3, 2))
        self.bn4 = BatchNormalization(scale=False)
        self.relu4 = ReLU()
        
        # 展平
        self.flatten = Flatten()
        
        # 全连接层 - 修改为支持多分类
        self.dense = Dense(num_classes)  # 修改为NUM_CLASSES
        self.bn5 = BatchNormalization(scale=False)
        self.softmax = Activation('softmax')
    
    def call(self, x):
        x = self.reshape(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        
        x = self.dw_conv(x)
        x = self.bn2(x)
        x = self.relu2(x)
        
        x = self.pw_conv(x)
        x = self.bn3(x)
        x = self.relu3(x)
        
        x = self.pool(x)
        x = self.bn4(x)
        x = self.relu4(x)
        
        x = self.flatten(x)
        x = self.dense(x)
        x = self.bn5(x)
        x = self.softmax(x)
        return x
    
    

class JointModel(Model):
    def __init__(self):
        super().__init__()
        self.den = Denoiser()
        self.kws = KWSclassifier()
    def call(self, x):
        clean = self.den(x)
        pred = self.kws(clean)
        return pred, clean
    
    
    
# # ---------- 测试函数 ----------
# def test_model(test_data_dir, weights_path):
#     """在测试数据集上评估模型性能"""
#     # 1. 扫描测试数据集
#     test_pairs = scan_test_gscd(test_data_dir)
#     test_ds = build_test_dataset([p[0] for p in test_pairs], [p[1] for p in test_pairs])
    
#     # 2. 创建并加载模型
#     model = JointModel()
    
#     # 创建虚拟输入以构建模型
#     for noisy_mfcc, _ in test_ds.take(1):
#         _ = model(noisy_mfcc, training=False)
#         break
    
#     # 加载权重
#     model.load_weights(weights_path)
#     print(f"Loaded weights from {weights_path}")
    
#     # 3. 评估模型
#     test_acc = tf.metrics.SparseCategoricalAccuracy()
#     all_preds = []
#     all_labels = []
    
#     for noisy_mfcc, labels in test_ds:
#         pred, _ = model(noisy_mfcc, training=False)
#         test_acc.update_state(labels, pred)
        
#         # 收集预测和标签用于详细分析
#         all_preds.extend(tf.argmax(pred, axis=1).numpy())
#         all_labels.extend(labels.numpy())
    
#     accuracy = test_acc.result().numpy()
#     print(f"Test Accuracy: {accuracy:.4f}")
    
#     # 4. 绘制混淆矩阵
#     cm = confusion_matrix(all_labels, all_preds)
#     plt.figure(figsize=(8, 6))
#     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
#                 xticklabels=['left', 'right'], 
#                 yticklabels=['left', 'right'])
#     plt.xlabel('Predicted')
#     plt.ylabel('True')
#     plt.title(f'Confusion Matrix (Accuracy: {accuracy:.4f})')
#     plt.savefig(os.path.join(TEST_RESULTS, 'confusion_matrix.png'))
#     plt.show()
    
#     # 5. 生成分类报告
#     report = classification_report(all_labels, all_preds, 
#                                   target_names=['left', 'right'])
#     print("Classification Report:")
#     print(report)
    
#     # 6. 保存结果
#     with open(os.path.join(TEST_RESULTS, 'test_results.txt'), 'w') as f:
#         f.write(f"Test Accuracy: {accuracy:.4f}\n\n")
#         f.write("Classification Report:\n")
#         f.write(report)
#         f.write("\n\nConfusion Matrix:\n")
#         f.write(str(cm))
    
#     return accuracy, all_preds, all_labels

# ---------- 测试函数 ----------
def test_model(test_data_dir, weights_path):
    """在测试数据集上评估模型性能，支持多分类"""
    # 1. 扫描测试数据集
    test_pairs, label_mapping = scan_test_gscd(test_data_dir)
    
    # 反转标签映射，用于显示
    idx_to_keyword = {v: k for k, v in label_mapping.items()}
    class_names = [idx_to_keyword[i] for i in range(len(idx_to_keyword))]
    
    test_ds = build_test_dataset([p[0] for p in test_pairs], [p[1] for p in test_pairs])
    
    # 2. 创建并加载模型
    model = JointModel()
    
    # 创建虚拟输入以构建模型
    for noisy_mfcc, _ in test_ds.take(1):
        _ = model(noisy_mfcc, training=False)
        break
    
    # 打印模型信息
    print("=" * 50)
    print("Joint Model Summary:")
    print("=" * 50)
    model.summary()
    
    print("\n" + "=" * 50)
    print("Denoiser Sub-Model Summary:")
    print("=" * 50)
    model.den.summary()
    
    print("\n" + "=" * 50)
    print("KWS Classifier Sub-Model Summary:")
    print("=" * 50)
    model.kws.summary()
    print("\n")
    
    # 加载权重
    model.load_weights(weights_path)
    print(f"Loaded weights from {weights_path}")
    
    # ========== 新增：计算权重存储空间大小 ==========
    print("\n" + "=" * 50)
    print("权重存储空间分析")
    print("=" * 50)
    
    # 方法1: 计算模型总参数和存储大小
    total_params = 0
    for layer in model.layers:
        if hasattr(layer, 'count_params'):
            layer_params = layer.count_params()
            total_params += layer_params
            print(f"{layer.name:20}: {layer_params:>8,} 参数")
    
    # 计算不同精度下的存储需求
    storage_fp32 = total_params * 4  # bytes (FP32)
    storage_fp16 = total_params * 2  # bytes (FP16)
    storage_int8 = total_params * 1  # bytes (INT8)
    
    print(f"\n总参数量: {total_params:,}")
    print(f"存储需求估算:")
    print(f"  FP32精度: {storage_fp32:>8,} bytes ({storage_fp32/1024:>7.2f} KB)")
    print(f"  FP16精度: {storage_fp16:>8,} bytes ({storage_fp16/1024:>7.2f} KB)")
    print(f"  INT8精度: {storage_int8:>8,} bytes ({storage_int8/1024:>7.2f} KB)")
    
    # 方法2: 检查实际权重文件大小
    if os.path.exists(weights_path):
        file_size = os.path.getsize(weights_path)
        print(f"\n实际权重文件大小: {file_size:,} bytes ({file_size/1024:.2f} KB)")
    
    # 方法3: 详细分析每个子模型
    print("\n" + "-" * 50)
    print("子模型参数分析")
    print("-" * 50)
    
    denoiser_params = model.den.count_params() if hasattr(model.den, 'count_params') else 0
    kws_params = model.kws.count_params() if hasattr(model.kws, 'count_params') else 0
    
    print(f"Denoiser 参数: {denoiser_params:,} ({denoiser_params*4/1024:.2f} KB FP32)")
    print(f"KWS Classifier 参数: {kws_params:,} ({kws_params*4/1024:.2f} KB FP32)")
    print(f"总参数: {denoiser_params + kws_params:,} ({(denoiser_params + kws_params)*4/1024:.2f} KB FP32)")
    
    # ========== 新增代码结束 ==========

    # 3. 评估模型
    test_acc = tf.metrics.SparseCategoricalAccuracy()
    all_preds = []
    all_labels = []
    
    for noisy_mfcc, labels in test_ds:
        pred, _ = model(noisy_mfcc, training=False)
        test_acc.update_state(labels, pred)
        
        # 收集预测和标签用于详细分析
        all_preds.extend(tf.argmax(pred, axis=1).numpy())
        all_labels.extend(labels.numpy())
    
    accuracy = test_acc.result().numpy()
    print(f"Test Accuracy: {accuracy:.4f}")
    
    # 4. 绘制混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix (Accuracy: {accuracy:.4f})')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(TEST_RESULTS, 'confusion_matrix.png'))
    plt.show()
    
    # 5. 生成分类报告
    report = classification_report(all_labels, all_preds, 
                                  target_names=class_names)
    print("Classification Report:")
    print(report)
    
    # 6. 保存结果
    with open(os.path.join(TEST_RESULTS, 'test_results.txt'), 'w') as f:
        f.write(f"Test Accuracy: {accuracy:.4f}\n\n")
        f.write("Label Mapping:\n")
        for keyword, idx in label_mapping.items():
            f.write(f"  {keyword}: {idx}\n")
        f.write("\nClassification Report:\n")
        f.write(report)
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(cm))
    
    return accuracy, all_preds, all_labels

# ---------- 训练 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default= './datasets/train_10item_0dB', help='train folder containing clean/ and noisy/')
    parser.add_argument('--test_dir', default= './datasets/test_10item_0dB', help='test folder containing noisy/ with left/ and right/ subdirectories')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--mode', choices=['train', 'test'], default='train', 
                       help='mode: train or test')
    parser.add_argument('--weights', default='./se+kws_10item_0dB_weights_32f/final.weights.h5', help='path to model weights for testing')
    args = parser.parse_args()

    if args.mode == 'train':
        if not args.data_dir:
            parser.error("--data_dir is required for training")
        
        # 1. 扫描数据集
        pairs, label_mapping = scan_gscd(args.data_dir)
        print(f"Training with {len(label_mapping)} keywords: {list(label_mapping.keys())}")
        
        train_pl, val_pl = train_test_split(pairs, test_size=0.2, random_state=42)
        train_ds = build_dataset(train_pl, True)
        val_ds = build_dataset(val_pl, False)

        # 2. 模型
        model = JointModel()
        loss_ce = tf.keras.losses.SparseCategoricalCrossentropy()
        loss_mse = tf.keras.losses.MeanSquaredError()
        opt = tf.keras.optimizers.Adam(1e-3)
        train_acc = tf.metrics.SparseCategoricalAccuracy()
        val_acc = tf.metrics.SparseCategoricalAccuracy()
        writer = tf.summary.create_file_writer(LOGS)

        @tf.function
        def train_step(n_mfcc, c_mfcc, lab):
            with tf.GradientTape() as tape:
                pred, denoi = model(n_mfcc, training=True)
                mse = loss_mse(c_mfcc, denoi)
                ce = loss_ce(lab, pred)
                loss = ALPHA * mse + (1 - ALPHA) * ce
            grads = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            train_acc.update_state(lab, pred)
            return loss

        @tf.function
        def val_step(n_mfcc, c_mfcc, lab):
            pred, denoi = model(n_mfcc, training=False)
            mse = loss_mse(c_mfcc, denoi)
            ce = loss_ce(lab, pred)
            val_acc.update_state(lab, pred)
            return ALPHA * mse + (1 - ALPHA) * ce

        # 3. 训练循环
        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []
        
        for epoch in range(1, args.epochs + 1):
            train_loss = 0
            train_count = 0
            for n_mfcc, c_mfcc, lab in train_ds:
                loss = train_step(n_mfcc, c_mfcc, lab)
                train_loss += loss
                train_count += 1
            
            val_loss = 0
            val_count = 0
            for n_mfcc, c_mfcc, lab in val_ds:
                loss = val_step(n_mfcc, c_mfcc, lab)
                val_loss += loss
                val_count += 1

            with writer.as_default():
                tf.summary.scalar('train_loss', train_loss/train_count, step=epoch)
                tf.summary.scalar('val_loss', val_loss/val_count, step=epoch)
                tf.summary.scalar('train_acc', train_acc.result(), step=epoch)
                tf.summary.scalar('val_acc', val_acc.result(), step=epoch)
                
            print(f"Epoch {epoch:03d}  train_loss={train_loss/train_count:.4f}  val_loss={val_loss/val_count:.4f}  train_acc={train_acc.result():.4f}  val_acc={val_acc.result():.4f}")
            
            # 记录训练过程
            train_losses.append(train_loss/train_count)
            val_losses.append(val_loss/val_count)
            train_accs.append(train_acc.result())
            val_accs.append(val_acc.result())
            
            train_acc.reset_state()
            val_acc.reset_state()

            if epoch % 10 == 0:
                model.save_weights(os.path.join(CKPT, f'epoch_{epoch:03d}.weights.h5'))
        
        model.save_weights(os.path.join(CKPT, 'final.weights.h5'))
        print("Training Finished!")
        
        # 绘制训练过程
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='Training Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(train_accs, label='Training Accuracy')
        plt.plot(val_accs, label='Validation Accuracy')
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(LOGS, 'training_history.png'))
        plt.show()
        
    elif args.mode == 'test':
        if not args.test_dir or not args.weights:
            parser.error("--test_dir and --weights are required for testing")
        
        # 测试模型
        test_model(args.test_dir, args.weights)

if __name__ == '__main__':
    main()