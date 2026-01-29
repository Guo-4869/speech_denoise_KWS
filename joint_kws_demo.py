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
import librosa.display

# ---------- 超参 ----------
SR = 16000
N_MFCC = 10
FRAME_LEN = 1024
FRAME_STEP = 512
NUM_CLASSES = 2   # left=0, right=1  可改
BATCH = 32
EPOCHS = 120
ALPHA = 0.1       # MSE vs CE 权重

# 修改为实际的关键词数量
NUM_CLASSES = 10   # 根据你的关键词数量修改
CLASS_NAMES = ['left', 'right', 'up', 'down', 'yes', 'no', 'stop', 'go', 'on', 'off']  # 根据实际情况修改

# 修改保存路径，避免与之前的混淆
CKPT = f'se+kws_{NUM_CLASSES}item_0dB_weights_32f'
LOGS = f'se+kws_{NUM_CLASSES}item_0dB_logs'
TEST_RESULTS = f'se+kws_{NUM_CLASSES}item_0dB_test_results'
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
# ... [之前的scan_gscd函数保持不变] ...

def scan_gscd(data_dir):
    """扫描训练数据集，支持多个关键词"""
    pairs = []
    
    # 获取所有关键词目录
    clean_base_dir = os.path.join(data_dir, 'clean')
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

# ---------- 单个音频可视化函数 ----------
def visualize_single_audio_comparison(noisy_audio_path, noisy_mfcc, denoised_mfcc, 
                                    label, class_names, save_dir=TEST_RESULTS, prefix="last_audio"):
    """
    可视化单个音频的MFCC特征降噪前后对比和波形图
    
    参数:
    noisy_audio_path: 噪声音频文件路径
    noisy_mfcc: 噪声MFCC特征 [time, features]
    denoised_mfcc: 降噪后MFCC特征 [time, features] 
    label: 真实标签
    class_names: 类别名称列表
    save_dir: 保存目录
    prefix: 文件前缀
    """
    # 读取音频数据
    noisy_audio = read_wave(noisy_audio_path).numpy()
    
    # 创建可视化图形
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # 第一行：波形图
    # 噪声音频波形
    time_axis = np.linspace(0, len(noisy_audio)/SR, len(noisy_audio))
    axes[0, 0].plot(time_axis, noisy_audio, color='red', alpha=0.7)
    axes[0, 0].set_title(f'noisy waveform\n({class_names[label]})')
    axes[0, 0].set_xlabel('time (s)')
    axes[0, 0].set_ylabel('altitude')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 频谱图
    stft = tf.signal.stft(tf.constant(noisy_audio, dtype=tf.float32), 
                         frame_length=FRAME_LEN, frame_step=FRAME_STEP)
    spectrogram = tf.abs(stft).numpy()
    log_spec = np.log(spectrogram.T + 1e-6)
    
    im1 = axes[0, 1].imshow(log_spec, aspect='auto', origin='lower', 
                           extent=[0, len(noisy_audio)/SR, 0, SR/2])
    axes[0, 1].set_title('noisy waveform')
    axes[0, 1].set_xlabel('time (s)')
    axes[0, 1].set_ylabel('freq (Hz)')
    plt.colorbar(im1, ax=axes[0, 1])
    
    # 音频文件信息
    axes[0, 2].axis('off')
    audio_info = f"""
    音频文件: {os.path.basename(noisy_audio_path)}
    真实标签: {class_names[label]} ({label})
    采样率: {SR} Hz
    时长: {len(noisy_audio)/SR:.2f} 秒
    采样点数: {len(noisy_audio)}
    MFCC帧数: {noisy_mfcc.shape[0]}
    MFCC系数: {noisy_mfcc.shape[1]}
    """
    axes[0, 2].text(0.1, 0.9, audio_info, transform=axes[0, 2].transAxes, 
                   fontsize=12, verticalalignment='top', fontfamily='monospace')
    
    # 第二行：MFCC对比
    # 转置MFCC以适配librosa显示 (features, time)
    noisy_mfcc_t = noisy_mfcc.T if hasattr(noisy_mfcc, 'T') else np.array(noisy_mfcc).T
    denoised_mfcc_t = denoised_mfcc.T if hasattr(denoised_mfcc, 'T') else np.array(denoised_mfcc).T
    
    # 原始MFCC
    im2 = librosa.display.specshow(noisy_mfcc_t, x_axis='time', ax=axes[1, 0], 
                                  sr=SR, hop_length=FRAME_STEP)
    axes[1, 0].set_title('origin MFCC')
    axes[1, 0].set_ylabel('MFCC')
    plt.colorbar(im2, ax=axes[1, 0])
    
    # 降噪后MFCC
    im3 = librosa.display.specshow(denoised_mfcc_t, x_axis='time', ax=axes[1, 1], 
                                  sr=SR, hop_length=FRAME_STEP)
    axes[1, 1].set_title('denoised MFCC')
    axes[1, 1].set_ylabel('MFCC')
    plt.colorbar(im3, ax=axes[1, 1])
    
    # MFCC差值
    diff_mfcc_t = denoised_mfcc_t - noisy_mfcc_t
    im4 = librosa.display.specshow(diff_mfcc_t, x_axis='time', ax=axes[1, 2], 
                                  sr=SR, hop_length=FRAME_STEP)
    axes[1, 2].set_title('MFCC change')
    axes[1, 2].set_ylabel('MFCC')
    axes[1, 2].set_xlabel('time (s)')
    plt.colorbar(im4, ax=axes[1, 2])
    
    plt.suptitle(f'analysis - {class_names[label]}', fontsize=16, y=0.98)
    plt.tight_layout()
    
    # 保存图像
    save_path = os.path.join(save_dir, f'{prefix}_audio_analysis.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"音频分析图已保存至: {save_path}")
    plt.show()
    
    return fig

# ---------- 模型 ----------
class Denoiser(Model):
    def __init__(self):
        super().__init__()
        self.c1 = Conv1D(32, 3, padding='same', activation='relu')
        self.lstm = LSTM(32, return_sequences=True)
        self.c2 = Conv1D(N_MFCC, 3, padding='same', activation='linear')
    def call(self, x):
        x = self.c1(x)
        x = self.lstm(x)
        return self.c2(x)
    

class KWSclassifier(Model):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # 添加通道维度 (batch, time, mfcc) -> (batch, time, mfcc, 1)
        self.reshape = Reshape((-1, N_MFCC, 1))
        
        # 第一层卷积
        self.conv1 = Conv2D(10, (8, 4), use_bias=False, padding='same')
        self.bn1 = BatchNormalization(scale=False)
        self.relu1 = ReLU()
        
        # 深度可分离卷积
        self.dw_conv = DepthwiseConv2D((3, 3), use_bias=False, padding='same')
        self.bn2 = BatchNormalization(scale=False)
        self.relu2 = ReLU()
        
        # 逐点卷积
        self.pw_conv = Conv2D(10, (1, 1), use_bias=False, padding='same')
        self.bn3 = BatchNormalization(scale=False)
        self.relu3 = ReLU()
        
        # 最大池化
        self.pool = MaxPooling2D((3, 2))
        self.bn4 = BatchNormalization(scale=False)
        self.relu4 = ReLU()
        
        # 展平
        self.flatten = Flatten()
        
        # 全连接层 - 修改为支持多分类
        self.dense = Dense(num_classes, use_bias=False)  # 修改为NUM_CLASSES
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
    
# ---------- 测试函数 ----------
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
    
    # 3. 只处理第一个音频
    print("正在处理第一个音频...")
    first_audio_path = test_pairs[0][0]
    first_label = test_pairs[0][1]
    
    # 读取第一个音频
    first_audio = read_wave(first_audio_path).numpy()
    
    # 提取第一个音频的MFCC
    first_noisy_mfcc = extract_mfcc(tf.constant(first_audio, dtype=tf.float32))
    
    # 使用模型处理第一个音频
    # 添加batch维度 (time, features) -> (1, time, features)
    first_noisy_mfcc_batch = tf.expand_dims(first_noisy_mfcc, 0)
    pred, first_denoised_mfcc_batch = model(first_noisy_mfcc_batch, training=False)
    
    # 移除batch维度
    first_denoised_mfcc = first_denoised_mfcc_batch[0]
    first_prediction = tf.argmax(pred[0]).numpy()
    
    print(f"第一个音频: {os.path.basename(first_audio_path)}")
    print(f"真实标签: {class_names[first_label]} ({first_label})")
    print(f"预测标签: {class_names[first_prediction]} ({first_prediction})")
    
    # 4. 可视化第一个音频
    visualize_single_audio_comparison(
        first_audio_path,
        first_noisy_mfcc.numpy(),
        first_denoised_mfcc.numpy(),
        first_label,
        class_names,
        save_dir=TEST_RESULTS,
        prefix="first_audio"
    )
    
    # 5. 单独绘制波形图
    plot_waveform_comparison(first_audio_path, first_audio, class_names[first_label])
    
    return first_prediction, first_label

# ---------- 新增波形图绘制函数 ----------
def plot_waveform_comparison(audio_path, audio_data, label, save_dir=TEST_RESULTS):
    """
    绘制音频波形图
    """
    plt.figure(figsize=(12, 4))
    
    # 创建时间轴
    time_axis = np.linspace(0, len(audio_data)/SR, len(audio_data))
    
    # 绘制波形
    plt.plot(time_axis, audio_data, color='blue', alpha=0.7, linewidth=1)
    plt.title(f'waveform - {label}\n{os.path.basename(audio_path)}')
    plt.xlabel('time (s)')
    plt.ylabel('altitude')
    plt.grid(True, alpha=0.3)
    
    # 添加统计信息
    stats_text = f"""
    统计信息:
    最大值: {np.max(audio_data):.4f}
    最小值: {np.min(audio_data):.4f}
    均值: {np.mean(audio_data):.6f}
    标准差: {np.std(audio_data):.6f}
    时长: {len(audio_data)/SR:.2f}秒
    """
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
             fontfamily='monospace')
    
    plt.tight_layout()
    
    # 保存波形图
    waveform_path = os.path.join(save_dir, 'first_audio_waveform.png')
    plt.savefig(waveform_path, dpi=300, bbox_inches='tight')
    print(f"波形图已保存至: {waveform_path}")
    plt.show()

# ---------- 修改main函数中的测试部分 ----------
# 在main函数的测试部分，调用修改后的test_model函数
# 原有的测试代码保持不变，只是test_model函数的行为改变了

# ---------- 训练 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default= './datasets/train_10item_0dB', help='train folder containing clean/ and noisy/')
    parser.add_argument('--test_dir', default= './datasets/test_0dB', help='test folder containing noisy/ with left/ and right/ subdirectories')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--mode', choices=['train', 'test'], default='train', 
                       help='mode: train or test')
    parser.add_argument('--weights', default='./alllogs/se+kws_10item_0dB_weights_32f/final.weights.h5', help='path to model weights for testing')
    args = parser.parse_args()

    if args.mode == 'train':
        # ... [训练代码保持不变] ...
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