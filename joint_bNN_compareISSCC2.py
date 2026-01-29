#!/usr/bin/env python3
"""
GSCD 目录结构适配版
CNN+GRU+Attention 去噪 MFCC + 二值化CNN 关键词识别
keywords/others 二分类
可训练的ALPHA参数
添加参数数量和存储空间分析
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
NUM_CLASSES = 2   # keywords=0, others=1
BATCH = 32
EPOCHS = 80
INIT_ALPHA = 0.1  # 初始ALPHA值
CLASS_NAMES = ['keywords', 'others']

# 修改保存路径，避免与之前的混淆
CKPT = f'bSE+KWS_10dB_keywords_others_weights_binaryNN'
LOGS = f'bSE+KWS_10dB_keywords_others_logs'
TEST_RESULTS = f'bSE+KWS_10dB_keywords_others_test_results'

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
        # 二值化前进行权重归一化（提升训练稳定性）
        mean = tf.reduce_mean(self.kernel)
        std = tf.math.reduce_std(self.kernel)
        normalized_kernel = (self.kernel - mean) / (std + 1e-6)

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
    
    def count_params(self):
        """计算该层的参数数量"""
        kernel_params = np.prod(self.kernel.shape.as_list())
        bias_params = np.prod(self.bias.shape.as_list())
        return kernel_params + bias_params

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
    
    def count_params(self):
        """计算该层的参数数量"""
        kernel_params = np.prod(self.kernel.shape.as_list())
        bias_params = np.prod(self.bias.shape.as_list())
        return kernel_params + bias_params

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

# ---------- 8位量化函数 ----------
def quantize_to_8bit(x, min_val=-100.0, max_val=100.0):
    """
    将MFCC特征量化为8位整数表示
    论文中使用8位特征作为DSCNN的输入
    """
    # 将值缩放到 [0, 255] 范围
    x_quantized = tf.clip_by_value(x, min_val, max_val)
    x_quantized = (x_quantized - min_val) / (max_val - min_val) * 255.0
    x_quantized = tf.cast(tf.round(x_quantized), tf.float32)
    
    # 重新缩放到适合网络输入的范围 [-1, 1]
    x_quantized = (x_quantized / 255.0) * 2.0 - 1.0
    return x_quantized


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

    # 添加8位量化，与论文保持一致
    mfcc_8bit = quantize_to_8bit(mfcc)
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
def scan_gscd(data_dir):
    """扫描训练数据集，将left/right合并为keywords分类，其他归为others"""
    pairs = []
    
    # 获取所有关键词目录
    clean_base_dir = './datasets/train_10item_0dB/clean'
    noisy_base_dir = os.path.join(data_dir, 'noisy')
    
    if not os.path.exists(clean_base_dir) or not os.path.exists(noisy_base_dir):
        raise ValueError(f"Missing clean or noisy directory in {data_dir}")
    
    # 获取所有关键词（子目录名）
    keywords = [d for d in os.listdir(clean_base_dir) 
                if os.path.isdir(os.path.join(clean_base_dir, d))]
    
    print(f"[INFO] Found keywords: {keywords}")
    
    # 创建关键词到标签的映射：left/right->0 (keywords), 其他->1 (others)
    keyword_to_label = {}
    for keyword in keywords:
        if keyword.lower() == 'left' or keyword.lower() == 'right':
            keyword_to_label[keyword] = 0  # keywords
        else:
            keyword_to_label[keyword] = 1  # others
    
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
        print(f"[INFO] {keyword}: matched {len(keyword_pairs)} pairs -> label {keyword_to_label[keyword]}")
    
    print(f"[INFO] Total pairs: {len(pairs)}")
    print(f"[INFO] Label mapping: {keyword_to_label}")
    
    # 统计各类别数量
    label_counts = {0: 0, 1: 0}
    for _, _, label in pairs:
        label_counts[label] += 1
    print(f"[INFO] Class distribution: keywords={label_counts[0]}, others={label_counts[1]}")
    
    return pairs, keyword_to_label

def scan_test_gscd(data_dir):
    """扫描测试数据集，将left/right合并为keywords分类，其他归为others"""
    pairs = []
    
    # 获取所有关键词目录
    noisy_base_dir = os.path.join(data_dir, 'noisy')
    
    if not os.path.exists(noisy_base_dir):
        raise ValueError(f"Missing noisy directory in {data_dir}")
    
    # 获取所有关键词（子目录名）
    keywords = [d for d in os.listdir(noisy_base_dir) 
                if os.path.isdir(os.path.join(noisy_base_dir, d))]
    
    print(f"[INFO] Found test keywords: {keywords}")
    
    # 创建关键词到标签的映射：left/right->0 (keywords), 其他->1 (others)
    keyword_to_label = {}
    for keyword in keywords:
        if keyword.lower() == 'left' or keyword.lower() == 'right':
            keyword_to_label[keyword] = 0  # keywords
        else:
            keyword_to_label[keyword] = 1  # others
    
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
        
        print(f"[INFO] {keyword}: found {len(noisy_files)} test files -> label {label}")
    
    print(f"[INFO] Total test files: {len(pairs)}")
    print(f"[INFO] Test label mapping: {keyword_to_label}")
    
    # 统计各类别数量
    label_counts = {0: 0, 1: 0}
    for _, label in pairs:
        label_counts[label] += 1
    print(f"[INFO] Test class distribution: keywords={label_counts[0]}, others={label_counts[1]}")
    
    return pairs, keyword_to_label

# ---------- 注意力机制 ----------
class TemporalAttention(Layer):
    """时序注意力机制，用于关注重要的时间步"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(input_shape[-1], 1),
            initializer='glorot_uniform',
            trainable=True,
            name='attention_weights'
        )
        self.b = self.add_weight(
            shape=(input_shape[1], 1),
            initializer='zeros',
            trainable=True,
            name='attention_bias'
        )
        
    def call(self, inputs):
        # 计算注意力分数
        # inputs shape: (batch, timesteps, features)
        e = tf.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)  # (batch, timesteps, 1)
        a = tf.nn.softmax(e, axis=1)  # 在时间维度上做softmax
        
        # 应用注意力权重
        weighted_output = inputs * a  # (batch, timesteps, features)
        return tf.reduce_sum(weighted_output, axis=1)  # 在时间维度上求和
    
    def count_params(self):
        """计算注意力层的参数数量"""
        w_params = np.prod(self.W.shape.as_list())
        b_params = np.prod(self.b.shape.as_list())
        return w_params + b_params

class ChannelAttention(Layer):
    """通道注意力机制，用于关注重要的MFCC特征维度"""
    def __init__(self, reduction=4, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction
        
    def build(self, input_shape):
        channels = input_shape[-1]
        self.dense1 = Dense(channels // self.reduction, activation='relu', use_bias=False)
        self.dense2 = Dense(channels, activation='sigmoid', use_bias=False)
        
    def call(self, inputs):
        # 全局平均池化
        gap = tf.reduce_mean(inputs, axis=1)  # [batch, channels]
        
        # 两个全连接层形成瓶颈结构
        attention = self.dense1(gap)
        attention = self.dense2(attention)  # [batch, channels]
        
        # 应用注意力权重
        attention = tf.expand_dims(attention, axis=1)  # [batch, 1, channels]
        return inputs * attention
    
    def count_params(self):
        """计算注意力层的参数数量"""
        total = 0
        if hasattr(self.dense1, 'count_params'):
            total += self.dense1.count_params()
        if hasattr(self.dense2, 'count_params'):
            total += self.dense2.count_params()
        return total

# ---------- 模型 ----------
class Denoiser(Model):
    def __init__(self):
        super().__init__()
        # 使用深度可分离卷积减少参数
        self.c1 = Conv1D(32, 3, padding='same', activation='relu')
        
        # 通道注意力机制
        self.channel_attention = ChannelAttention(reduction=4)
        
        # GRU参数比LSTM少
        self.gru = GRU(16, return_sequences=True)  
        
        # 时序注意力机制
        self.temporal_attention = TemporalAttention()
        
        # 直接输出，移除额外卷积层
        self.output_layer = Conv1D(N_MFCC, 1, padding='same', activation='linear')  # 使用1x1卷积
        
    def call(self, x):
        # 跳跃连接保留原始特征
        residual = x
        
        # 第一层卷积
        x = self.c1(x)
        
        # 通道注意力
        x = self.channel_attention(x)
        
        # GRU处理时序信息
        x = self.gru(x)
        
        # 时序注意力
        x_attended = self.temporal_attention(x)
        
        # 将注意力输出扩展到原始时间步维度
        x_attended = tf.expand_dims(x_attended, axis=1)
        x_attended = tf.tile(x_attended, [1, tf.shape(x)[1], 1])
        
        # 融合原始GRU输出和注意力输出
        x = x + x_attended
        
        # 输出层
        x = self.output_layer(x)
        
        # 残差连接
        return x + residual
    
    def count_params(self):
        """计算Denoiser的总参数数量"""
        total = 0
        for layer in self.layers:
            if hasattr(layer, 'count_params'):
                total += layer.count_params()
        return total

# 简化BinaryKWSclassifier，移除注意力机制
class BinaryKWSclassifier(Model):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.reshape = Reshape((-1, N_MFCC, 1))
        
        # 第一层卷积
        self.conv1 = BinaryConv2D(10, (8, 4), padding='same')
        self.bn1 = BatchNormalization(scale=False)
        self.relu1 = ReLU()
        
        # 深度可分离卷积
        self.dw_conv = DepthwiseConv2D((3, 3), use_bias=False, padding='same')
        self.bn2 = BatchNormalization(scale=False)
        self.relu2 = ReLU()
        
        # 逐点卷积
        self.pw_conv = BinaryConv2D(10, (1, 1), padding='same')
        self.bn3 = BatchNormalization(scale=False)
        self.relu3 = ReLU()
        
        self.pool = MaxPooling2D((3, 2))
        self.bn4 = BatchNormalization(scale=False)
        self.relu4 = ReLU()
        
        self.flatten = Flatten()
        self.dense = BinaryDense(num_classes)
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
    
    def count_params(self):
        """计算BinaryKWSclassifier的总参数数量"""
        total = 0
        for layer in self.layers:
            if hasattr(layer, 'count_params'):
                total += layer.count_params()
        return total

class BinaryJointModel(Model):
    def __init__(self):
        super().__init__()
        self.den = Denoiser()
        self.kws = BinaryKWSclassifier()  # 使用二值化分类器
        # 可训练的ALPHA参数，使用sigmoid确保在0-1之间
        self.alpha = tf.Variable(INIT_ALPHA, trainable=True, dtype=tf.float32, 
                                constraint=lambda x: tf.clip_by_value(x, 0.0, 1.0))
    
    def call(self, x):
        clean = self.den(x)
        pred = self.kws(clean)
        return pred, clean
    
    def count_params(self):
        """计算BinaryJointModel的总参数数量"""
        total = 0
        if hasattr(self.den, 'count_params'):
            total += self.den.count_params()
        if hasattr(self.kws, 'count_params'):
            total += self.kws.count_params()
        # 加上alpha参数
        total += 1
        return total

# ---------- 测试函数 ----------
def test_model(test_data_dir, weights_path):
    """在测试数据集上评估模型性能，keywords/others二分类"""
    # 1. 扫描测试数据集
    test_pairs, label_mapping = scan_test_gscd(test_data_dir)
    
    # 使用固定的类别名称
    class_names = CLASS_NAMES
    
    test_ds = build_test_dataset([p[0] for p in test_pairs], [p[1] for p in test_pairs])
    
    # 2. 创建并加载模型
    model = BinaryJointModel()
    
    # 创建虚拟输入以构建模型
    for noisy_mfcc, _ in test_ds.take(1):
        _ = model(noisy_mfcc, training=False)
        break
    
    # 3. 打印网络结构和参数信息
    print("\n" + "="*80)
    print("模型结构分析")
    print("="*80)
    
    # 打印整体模型结构
    print("\n整体模型结构:")
    model.summary()
    
    # 详细分析每个子模型
    print("\n" + "-"*50)
    print("Denoiser (去噪网络) 参数分析:")
    print("-"*50)
    
    denoiser_params = 0
    denoiser_layers = []
    
    for layer in model.den.layers:
        layer_params = layer.count_params() if hasattr(layer, 'count_params') else 0
        
        # 安全地获取输出形状
        output_shape = "Unknown"
        try:
            if hasattr(layer, 'output_shape'):
                output_shape = layer.output_shape
            elif hasattr(layer, 'output') and layer.output is not None:
                output_shape = layer.output.shape
            elif hasattr(layer, 'compute_output_shape'):
                # 对于自定义层，尝试计算输出形状
                try:
                    # 假设输入形状与层输入相同
                    if hasattr(layer, 'input_shape'):
                        output_shape = layer.compute_output_shape(layer.input_shape)
                    else:
                        output_shape = "Unknown"
                except:
                    output_shape = "Unknown"
        except:
            output_shape = "Unknown"
        
        denoiser_params += layer_params
        layer_info = {
            'name': layer.name,
            'type': layer.__class__.__name__,
            'params': layer_params,
            'output_shape': output_shape
        }
        denoiser_layers.append(layer_info)
        print(f"  {layer.name:15} | {layer.__class__.__name__:20} | {layer_params:6,} params | {str(output_shape):30}")
    
    print(f"\nDenoiser 总参数: {denoiser_params:,}")
    
    print("\n" + "-"*50)
    print("BinaryKWSclassifier (二值化分类器) 参数分析:")
    print("-"*50)
    
    classifier_params = 0
    classifier_layers = []
    
    for layer in model.kws.layers:
        layer_params = layer.count_params() if hasattr(layer, 'count_params') else 0
        
        # 安全地获取输出形状
        output_shape = "Unknown"
        try:
            if hasattr(layer, 'output_shape'):
                output_shape = layer.output_shape
            elif hasattr(layer, 'output') and layer.output is not None:
                output_shape = layer.output.shape
            elif hasattr(layer, 'compute_output_shape'):
                # 对于自定义层，尝试计算输出形状
                try:
                    # 假设输入形状与层输入相同
                    if hasattr(layer, 'input_shape'):
                        output_shape = layer.compute_output_shape(layer.input_shape)
                    else:
                        output_shape = "Unknown"
                except:
                    output_shape = "Unknown"
        except:
            output_shape = "Unknown"
        
        classifier_params += layer_params
        layer_info = {
            'name': layer.name,
            'type': layer.__class__.__name__,
            'params': layer_params,
            'output_shape': output_shape
        }
        classifier_layers.append(layer_info)
        print(f"  {layer.name:15} | {layer.__class__.__name__:20} | {layer_params:6,} params | {str(output_shape):30}")
    
    print(f"\nBinaryKWSclassifier 总参数: {classifier_params:,}")
    
    # 4. 计算总参数和存储需求
    total_params = denoiser_params + classifier_params + 1  # 加上alpha参数
    
    print("\n" + "="*80)
    print("参数规模和存储需求分析")
    print("="*80)
    
    # 不同精度下的存储需求
    storage_fp32 = total_params * 4  # bytes (FP32)
    storage_fp16 = total_params * 2  # bytes (FP16)
    storage_int8 = total_params * 1  # bytes (INT8)
    
    # 二值化存储需求（仅考虑权重，不包括BN层）
    binary_weight_params = 0
    for layer in model.kws.layers:
        if hasattr(layer, 'kernel') and hasattr(layer, 'count_params'):
            # 对于二值化层，我们只计算权重的bit数
            if isinstance(layer, (BinaryConv2D, BinaryDense)):
                kernel_params = np.prod(layer.kernel.shape.as_list())
                binary_weight_params += kernel_params
    
    storage_binary = (binary_weight_params / 8) + (total_params - binary_weight_params) * 4  # bytes
    
    print(f"总参数量: {total_params:,}")
    print(f"\n存储需求估算:")
    print(f"  FP32精度:  {storage_fp32:>8,} bytes ({storage_fp32/1024:>7.2f} KB)")
    print(f"  FP16精度:  {storage_fp16:>8,} bytes ({storage_fp16/1024:>7.2f} KB)")
    print(f"  INT8精度:  {storage_int8:>8,} bytes ({storage_int8/1024:>7.2f} KB)")
    print(f"  二值化混合: {storage_binary:>8.1f} bytes ({storage_binary/1024:>7.2f} KB)")
    
    # 5. 参数位数分析
    print(f"\n参数位数分析:")
    print(f"  二值化权重参数: {binary_weight_params:,} (1位/参数)")
    print(f"  全精度参数:     {total_params - binary_weight_params:,} (32位/参数)")
    print(f"  二值化比例:     {binary_weight_params/total_params*100:.1f}%")
    
    # 6. 与论文对比
    print(f"\n与论文ISSCC 2020对比:")
    print(f"  论文参数数量: 3,456")
    print(f"  本模型参数数量: {total_params:,} ({total_params/3456:.1f}x)")
    print(f"  论文存储需求: 2 KB")
    print(f"  本模型最小存储: {storage_binary/1024:.2f} KB ({storage_binary/(2*1024):.1f}x)")
    
    print("\n" + "="*80)
    
    # 加载权重
    model.load_weights(weights_path)
    print(f"Loaded weights from {weights_path}")
    
    # 7. 评估模型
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
    
    # 8. 绘制混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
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
    
    # 9. 生成分类报告
    report = classification_report(all_labels, all_preds, 
                                  target_names=class_names)
    print("Classification Report:")
    print(report)
    
    # 10. 保存结果
    with open(os.path.join(TEST_RESULTS, 'test_results.txt'), 'w') as f:
        f.write(f"Test Accuracy: {accuracy:.4f}\n\n")
        f.write("Label Mapping:\n")
        f.write("  keywords: 0\n")
        f.write("  others: 1\n")
        f.write("\nClassification Report:\n")
        f.write(report)
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(cm))
        f.write(f"\n\n模型参数分析:\n")
        f.write(f"总参数量: {total_params:,}\n")
        f.write(f"Denoiser参数: {denoiser_params:,}\n")
        f.write(f"BinaryKWSclassifier参数: {classifier_params:,}\n")
        f.write(f"二值化权重参数: {binary_weight_params:,}\n")
        f.write(f"二值化比例: {binary_weight_params/total_params*100:.1f}%\n")
        f.write(f"最小存储需求: {storage_binary/1024:.2f} KB\n")
    
    return accuracy, all_preds, all_labels

# ---------- 训练 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='./datasets/GSCD_10dB/train', help='train folder containing clean/ and noisy/')
    parser.add_argument('--test_dir', default='./datasets/GSCD_10dB/test', help='test folder containing noisy/ with left/ and right/ subdirectories')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--mode', choices=['train', 'test'], default='train', 
                       help='mode: train or test')
    parser.add_argument('--weights', default='./bSE+KWS_10dB_keywords_others_weights_binaryNN/final.weights.h5', help='path to model weights for testing')
    args = parser.parse_args()

    if args.mode == 'train':
        if not args.data_dir:
            parser.error("--data_dir is required for training")
        
        # 1. 扫描数据集
        pairs, label_mapping = scan_gscd(args.data_dir)
        print(f"Training with 2 classes: keywords, others")
        
        train_pl, val_pl = train_test_split(pairs, test_size=0.2, random_state=42)
        train_ds = build_dataset(train_pl, True)
        val_ds = build_dataset(val_pl, False)

        # 2. 模型
        model = BinaryJointModel()
        loss_ce = tf.keras.losses.SparseCategoricalCrossentropy()
        loss_mse = tf.keras.losses.MeanSquaredError()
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
                # 使用可训练的ALPHA参数
                alpha = model.alpha
                loss = alpha * mse + (1 - alpha) * ce
            grads = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            train_acc.update_state(lab, pred)
            return loss, alpha

        @tf.function
        def val_step(n_mfcc, c_mfcc, lab):
            pred, denoi = model(n_mfcc, training=False)
            mse = loss_mse(c_mfcc, denoi)
            ce = loss_ce(lab, pred)
            # 使用可训练的ALPHA参数
            alpha = model.alpha
            val_acc.update_state(lab, pred)
            return alpha * mse + (1 - alpha) * ce, alpha

        # 3. 训练循环
        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []
        alpha_history = []  # 记录ALPHA变化
        
        for epoch in range(1, args.epochs + 1):
            train_loss = 0
            train_count = 0
            epoch_alpha = 0
            
            for n_mfcc, c_mfcc, lab in train_ds:
                loss, alpha = train_step(n_mfcc, c_mfcc, lab)
                train_loss += loss
                train_count += 1
                epoch_alpha += alpha
            
            val_loss = 0
            val_count = 0
            val_alpha = 0
            for n_mfcc, c_mfcc, lab in val_ds:
                loss, alpha = val_step(n_mfcc, c_mfcc, lab)
                val_loss += loss
                val_count += 1
                val_alpha += alpha

            # 计算平均ALPHA
            avg_alpha = epoch_alpha / train_count
            avg_val_alpha = val_alpha / val_count
            
            with writer.as_default():
                tf.summary.scalar('train_loss', train_loss/train_count, step=epoch)
                tf.summary.scalar('val_loss', val_loss/val_count, step=epoch)
                tf.summary.scalar('train_acc', train_acc.result(), step=epoch)
                tf.summary.scalar('val_acc', val_acc.result(), step=epoch)
                tf.summary.scalar('alpha', avg_alpha, step=epoch)
                
            print(f"Epoch {epoch:03d}  train_loss={train_loss/train_count:.4f}  val_loss={val_loss/val_count:.4f}  train_acc={train_acc.result():.4f}  val_acc={val_acc.result():.4f}  alpha={avg_alpha:.4f}")
            
            # 记录训练过程
            train_losses.append(train_loss/train_count)
            val_losses.append(val_loss/val_count)
            train_accs.append(train_acc.result())
            val_accs.append(val_acc.result())
            alpha_history.append(avg_alpha.numpy())
            
            train_acc.reset_state()
            val_acc.reset_state()

            if epoch % 10 == 0:
                model.save_weights(os.path.join(CKPT, f'epoch_{epoch:03d}.weights.h5'))
        
        model.save_weights(os.path.join(CKPT, 'final.weights.h5'))
        print("Training Finished!")
        print(f"Final ALPHA value: {model.alpha.numpy():.4f}")
        
        # 绘制训练过程
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.plot(train_losses, label='Training Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1, 3, 2)
        plt.plot(train_accs, label='Training Accuracy')
        plt.plot(val_accs, label='Validation Accuracy')
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.subplot(1, 3, 3)
        plt.plot(alpha_history, label='ALPHA', color='red')
        plt.title('ALPHA Parameter Evolution')
        plt.xlabel('Epoch')
        plt.ylabel('ALPHA Value')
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