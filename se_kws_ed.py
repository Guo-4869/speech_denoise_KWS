#!/usr/bin/env python3
"""
GSCD 目录结构适配版
CNN+LSTM 去噪 MFCC + 二值化CNN 关键词识别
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
EPOCHS = 200
ALPHA = 0.1       # MSE vs CE 权重
# 修改为实际的关键词数量
NUM_CLASSES = 10   # 根据你的关键词数量修改，比如10个关键词
CLASS_NAMES = ['left', 'right', 'up', 'down', 'yes', 'no', 'stop', 'go', 'on', 'off']  # 根据实际情况修改

# 修改保存路径，避免与之前的混淆
CKPT = f'bSE1+KWS_ed_{NUM_CLASSES}item_0dB_weights_binaryNN'
LOGS = f'bSE1+KWS_ed_{NUM_CLASSES}item_0dB_logs'
TEST_RESULTS = f'bSE1+KWS_ed_{NUM_CLASSES}item_0dB_test_results'

os.makedirs(CKPT, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)
os.makedirs(TEST_RESULTS, exist_ok=True)

# ----------  reproducibility ----------
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# ---------- 二值化函数 ----------
def binarize(x):
    """二值化函数，使用直通估计器(STE)技巧"""
    # 前向传播：符号函数
    binary_w = tf.sign(x)
    # 反向传播：直通估计器（保持原梯度）
    return x + tf.stop_gradient(binary_w - x)

# ---------- 二值化层 ----------
class BinaryConv2D(tf.keras.layers.Layer):
    def __init__(self, filters, kernel_size, strides=(1, 1), padding='same', **kwargs):
        super(BinaryConv2D, self).__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        
    def build(self, input_shape):
        # 使用全精度权重
        self.kernel = self.add_weight(
            shape=(self.kernel_size[0], self.kernel_size[1], input_shape[-1], self.filters),
            initializer='glorot_uniform',
            trainable=True,
            name='kernel'
        )
        self.bias = self.add_weight(
            shape=(self.filters,),
            initializer='zeros',
            trainable=True,
            name='bias'
        )
        
    def call(self, inputs):
        # 二值化权重
        binary_kernel = binarize(self.kernel)
        
        # 执行卷积操作
        outputs = tf.nn.conv2d(
            inputs,
            binary_kernel,
            strides=[1, self.strides[0], self.strides[1], 1],
            padding=self.padding.upper()
        )
        
        # 添加偏置
        outputs = tf.nn.bias_add(outputs, self.bias)
        return outputs

class BinaryDense(tf.keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super(BinaryDense, self).__init__(**kwargs)
        self.units = units
        
    def build(self, input_shape):
        self.kernel = self.add_weight(
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True,
            name='kernel'
        )
        self.bias = self.add_weight(
            shape=(self.units,),
            initializer='zeros',
            trainable=True,
            name='bias'
        )
        
    def call(self, inputs):
        # 二值化权重
        binary_kernel = binarize(self.kernel)
        
        # 执行全连接操作
        outputs = tf.matmul(inputs, binary_kernel)
        outputs = tf.nn.bias_add(outputs, self.bias)
        return outputs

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

class BinaryKWSclassifier(Model):
    def __init__(self,num_classes=NUM_CLASSES):
        super().__init__()
        # 添加通道维度 (batch, time, mfcc) -> (batch, time, mfcc, 1)
        self.reshape = Reshape((-1, N_MFCC, 1))
        
        # 使用二值化卷积层
        self.conv1 = BinaryConv2D(10, (8, 4), padding='same')
        self.bn1 = BatchNormalization(scale=False)
        self.relu1 = ReLU()
        
        # 二值化深度可分离卷积
        self.dw_conv = DepthwiseConv2D((3, 3), use_bias=False, padding='same')
        self.bn2 = BatchNormalization(scale=False)
        self.relu2 = ReLU()
        
        # 二值化逐点卷积
        self.pw_conv = BinaryConv2D(10, (1, 1), padding='same')
        self.bn3 = BatchNormalization(scale=False)
        self.relu3 = ReLU()
        
        self.pool = MaxPooling2D((3, 2))
        self.bn4 = BatchNormalization(scale=False)
        self.relu4 = ReLU()
        
        self.flatten = Flatten()
        
        # 修改输出层，支持多分类
        self.dense = BinaryDense(num_classes)  # 修改为NUM_CLASSES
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

class BinaryJointModel(Model):
    def __init__(self):
        super().__init__()
        self.den = Denoiser()
        self.kws = BinaryKWSclassifier()  # 使用二值化分类器
    
    def call(self, x):
        clean = self.den(x)
        pred = self.kws(clean)
        return pred, clean

    # 掩码方法
    # def call(self, x):
    #     mask = self.den(x)  # 输出掩码，范围 [0, 1]
    #     enhanced_mfcc = mask * x  # 使用掩码加权
    #     pred = self.kws(enhanced_mfcc)
    #     return pred, enhanced_mfcc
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
    model = EnhancedBinaryJointModel(kernel_type='a')  # 使用核a，计算量最小
    
    # 创建虚拟输入以构建模型
    for noisy_mfcc, _ in test_ds.take(1):
        _ = model(noisy_mfcc, training=False)
        break
    
    # 加载权重
    model.load_weights(weights_path)
    print(f"Loaded weights from {weights_path}")
    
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

def error_diffusion_binarization_batch(feature_maps, kernel_type='a'):
    """
    批量处理误差扩散二值化，避免形状信息丢失
    """
    results = []
    for i in range(feature_maps.shape[0]):
        feature_map = feature_maps[i]
        # 将特征图转换为有符号8位整数 [-128, 127]
        feature_map = np.clip(feature_map, -1, 1)
        feature_int = np.round(feature_map * 127).astype(np.int32)
        
        # 获取特征图尺寸
        T, F = feature_int.shape  # T: 时间帧数, F: MFCC系数数量
        
        # 复制特征图进行处理
        working_map = feature_int.copy().astype(np.float32)
        binary_feature = np.zeros((T, F), dtype=np.float32)
        
        # 定义误差扩散核的位移参数（基于论文表1）
        kernel_params = {
            'a': {
                0: [1],      # 位置0: 右移1位 (1/2)
                1: [2],      # 位置1: 右移2位 (1/4)
                2: [2, 3]    # 位置2: 右移2位和3位 (1/4 + 1/8 = 3/8)
            },
            'b': {
                0: [2],      # 位置0: 右移2位 (1/4)
                1: [],       # 位置1: 无
                2: [2],      # 位置2: 右移2位 (1/4)
                3: [2]       # 位置3: 右移2位 (1/4)
            },
            'c': {
                0: [2],      # 位置0: 右移2位 (1/4)
                1: [3],      # 位置1: 右移3位 (1/8)
                2: [2, 4],   # 位置2: 右移2位和4位 (1/4 + 1/16 = 5/16)
                3: [4]       # 位置3: 右移4位 (1/16)
            }
        }
        
        params = kernel_params[kernel_type]
        
        # 按时间顺序处理每个帧
        for t in range(T):
            for f in range(F):
                # 当前像素值
                current_val = working_map[t, f]
                
                # 二值化决策
                if current_val >= 0:
                    binary_val = 1.0
                else:
                    binary_val = -1.0
                
                binary_feature[t, f] = binary_val
                
                # 计算量化误差
                error = current_val - (binary_val * 127)
                
                # 扩散误差到相邻像素
                # 位置0: (t, f+1) - 同一时间帧，下一MFCC系数
                if f + 1 < F:
                    for shift in params.get(0, []):
                        working_map[t, f+1] += error / (2 ** shift)
                
                # 位置1: (t+1, f-1) - 下一时间帧，前一MFCC系数
                if t + 1 < T and f - 1 >= 0:
                    for shift in params.get(1, []):
                        working_map[t+1, f-1] += error / (2 ** shift)
                
                # 位置2: (t+1, f) - 下一时间帧，同一MFCC系数
                if t + 1 < T:
                    for shift in params.get(2, []):
                        working_map[t+1, f] += error / (2 ** shift)
                
                # 位置3: (t+1, f+1) - 下一时间帧，下一MFCC系数
                if t + 1 < T and f + 1 < F:
                    for shift in params.get(3, []):
                        working_map[t+1, f+1] += error / (2 ** shift)
        
        results.append(binary_feature)
    
    return np.array(results)

class ErrorDiffusionBinarization(tf.keras.layers.Layer):
    """误差扩散二值化层 - 修复形状信息丢失问题"""
    
    def __init__(self, kernel_type='a', **kwargs):
        super(ErrorDiffusionBinarization, self).__init__(**kwargs)
        self.kernel_type = kernel_type
    
    def build(self, input_shape):
        # 在build方法中存储输入形状
        self.input_shape_ = input_shape
        super(ErrorDiffusionBinarization, self).build(input_shape)
    
    def call(self, inputs, training=None):
        input_shape = tf.shape(inputs)
        
        if training:
            # 训练时使用直通估计器(STE)近似
            binary_output = tf.sign(inputs)
            # 添加直通估计器的梯度
            return inputs + tf.stop_gradient(binary_output - inputs)
        else:
            # 推理时使用精确的误差扩散二值化
            # 使用tf.py_function但显式设置输出形状
            binary_output = tf.py_function(
                func=lambda x: error_diffusion_binarization_batch(x.numpy(), self.kernel_type),
                inp=[inputs],
                Tout=tf.float32
            )
            # 关键：显式设置输出形状
            binary_output.set_shape(inputs.shape)
            return binary_output
    
    def compute_output_shape(self, input_shape):
        return input_shape
    
    def get_config(self):
        config = super(ErrorDiffusionBinarization, self).get_config()
        config.update({'kernel_type': self.kernel_type})
        return config

# 简化版本：如果上面的方法仍有问题，可以使用这个纯TensorFlow实现
class SimpleErrorDiffusionBinarization(tf.keras.layers.Layer):
    """简化的误差扩散二值化层 - 使用纯TensorFlow操作"""
    
    def __init__(self, **kwargs):
        super(SimpleErrorDiffusionBinarization, self).__init__(**kwargs)
    
    def call(self, inputs, training=None):
        if training:
            # 训练时使用STE
            binary_output = tf.sign(inputs)
            return inputs + tf.stop_gradient(binary_output - inputs)
        else:
            # 推理时使用简单的符号函数
            return tf.sign(inputs)

# 修改现有的特征提取函数，加入误差扩散二值化
def extract_mfcc_with_error_diffusion(audio, kernel_type='a', use_simple=False):
    """
    提取MFCC特征并进行误差扩散二值化
    """
    audio = fix_len(audio)
    stft = tf.signal.stft(audio,
                         frame_length=FRAME_LEN,
                         frame_step=FRAME_STEP)
    mag = tf.abs(stft)
    
    num_bins = FRAME_LEN // 2 + 1
    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=80,
        num_spectrogram_bins=num_bins,
        sample_rate=SR,
        lower_edge_hertz=80.0,
        upper_edge_hertz=7600.0)
    mel = tf.tensordot(mag, mel_matrix, 1)
    log_mel = tf.math.log(mel + 1e-6)
    mfcc = tf.signal.mfccs_from_log_mel_spectrograms(log_mel)[..., :N_MFCC]
    
    # 归一化到[-1, 1]范围
    mfcc_normalized = tf.tanh(mfcc / 10.0)
    
    # 添加批次维度
    mfcc_expanded = tf.expand_dims(mfcc_normalized, 0)
    
    # 应用误差扩散二值化
    if use_simple:
        binarizer = SimpleErrorDiffusionBinarization()
    else:
        binarizer = ErrorDiffusionBinarization(kernel_type=kernel_type)
    
    binary_mfcc = binarizer(mfcc_expanded, training=False)
    
    # 移除批次维度
    binary_mfcc = tf.squeeze(binary_mfcc, 0)
    
    return binary_mfcc

# 修改现有的模型，在去噪后加入误差扩散二值化
class EnhancedBinaryJointModel(Model):
    def __init__(self, kernel_type='a', use_simple=False):
        super().__init__()
        self.den = Denoiser()
        if use_simple:
            self.binarizer = SimpleErrorDiffusionBinarization()
        else:
            self.binarizer = ErrorDiffusionBinarization(kernel_type=kernel_type)
        self.kws = BinaryKWSclassifier()
    
    def call(self, x, training=False):
        # 确保输入形状正确
        print(f"Input shape: {x.shape}")  # 调试用
        
        clean = self.den(x)
        print(f"Clean shape: {clean.shape}")  # 调试用
        
        # 对去噪后的特征进行误差扩散二值化
        binary_clean = self.binarizer(clean, training=training)
        print(f"Binary clean shape: {binary_clean.shape}")  # 调试用
        
        pred = self.kws(binary_clean)
        return pred, clean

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
    parser.add_argument('--weights', default='./bSE1+KWS_ed_10item_0dB_weights_binaryNN/final.weights.h5', help='path to model weights for testing')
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
        model = EnhancedBinaryJointModel(kernel_type='a')  # 使用核a，计算量最小
        loss_ce = tf.keras.losses.SparseCategoricalCrossentropy()
        loss_mse = tf.keras.losses.MeanSquaredError()
        # 二值化网络使用较低的学习率和梯度裁剪
        # # 添加学习率衰减
        # lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        #     initial_learning_rate=1e-4,
        #     decay_steps=10000,
        #     decay_rate=0.9)
        opt = tf.keras.optimizers.Adam(1e-4, clipvalue=0.5)
        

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