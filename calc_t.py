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
# import tensorflow_probability as tfp
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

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
NUM_CLASSES = 10   # 根据你的关键词数量修改，比如10个关键词
CLASS_NAMES = ['left', 'right', 'up', 'down', 'yes', 'no', 'stop', 'go', 'on', 'off']  # 根据实际情况修改

# 修改保存路径，避免与之前的混淆
CKPT = f'calc_bSE1+KWS_{NUM_CLASSES}item_0dB_weights_binaryNN'
LOGS = f'calc_bSE1+KWS_{NUM_CLASSES}item_0dB_logs'
TEST_RESULTS = f'calc_bSE1+KWS_{NUM_CLASSES}item_0dB_test_results'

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

# ---------- 修改MFCC提取函数 ----------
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
    return mfcc_8bit

# ---------- 修改数据集映射函数 ----------
def map_fn(noisy_path, clean_path, label):
    noisy_mfcc = extract_mfcc(read_wave(noisy_path))
    clean_mfcc = extract_mfcc(read_wave(clean_path))
    label = tf.cast(label, tf.int32)
    return noisy_mfcc, clean_mfcc, label

def map_fn_test(noisy_path, label):
    noisy_mfcc = extract_mfcc(read_wave(noisy_path))
    label = tf.cast(label, tf.int32)
    return noisy_mfcc, label

# ---------- 修改BinaryKWSclassifier的注释说明 ----------
class BinaryKWSclassifier(Model):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # 输入: (batch, time, 8-bit MFCC features) -> (batch, time, mfcc, 1)
        # 论文中使用8位MFCC特征作为输入
        self.reshape = Reshape((-1, N_MFCC, 1))
        
        # 使用二值化卷积层
        self.conv1 = BinaryConv2D(10, (8, 4), padding='same')
        self.bn1 = BatchNormalization(scale=False)
        self.relu1 = ReLU()
        
        # 二值化深度可分离卷积（与论文中的DSCNN结构一致）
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
        self.dense = BinaryDense(num_classes)
        self.bn5 = BatchNormalization(scale=False)
        self.softmax = Activation('softmax')
    
    def call(self, x):
        # x: 8-bit MFCC features (论文中的输入格式)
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
from joint_quant import EnhancedDenoiser,EnhancedBinaryKWSclassifier,Denoiser,BinaryKWSclassifier,BinaryJointModel



def calculate_mmacs(model, input_shape=(31, 10)):
    """计算模型的MMACs（百万乘加操作）"""
    mmacs_total = 0
    
    # Denoiser计算量
    # Conv1D: 16 filters, kernel=3, input=10
    # 输出shape: (31, 16)
    conv1_mmacs = 31 * 16 * 3 * 10  # time * out_channels * kernel_size * in_channels
    mmacs_total += conv1_mmacs
    
    # GRU: 16 units, input=16
    # GRU的计算量: 3 * (input_size + hidden_size) * hidden_size * sequence_length
    gru_mmacs = 3 * (16 + 16) * 16 * 31  # 3 gates * (in+hid) * hid * time
    mmacs_total += gru_mmacs
    
    # Output Conv1D: 10 filters, kernel=1
    output_conv_mmacs = 31 * 10 * 1 * 16
    mmacs_total += output_conv_mmacs
    
    # KWS分类器计算量
    # 输入reshape为 (31, 10, 1)
    
    # BinaryConv2D: 10 filters, (8,4) kernel
    # 输出: (31, 10, 10)
    conv2d_mmacs = 31 * 10 * 10 * (8 * 4 * 1)  # H_out * W_out * out_ch * (kernel_h * kernel_w * in_ch)
    mmacs_total += conv2d_mmacs
    
    # Depthwise Conv2D: (3,3) kernel, 10 channels
    dw_conv_mmacs = 31 * 10 * (3 * 3) * 10  # H_out * W_out * (kernel_h * kernel_w) * channels
    mmacs_total += dw_conv_mmacs
    
    # Pointwise Conv2D: 10 filters, (1,1) kernel
    pw_conv_mmacs = 31 * 10 * 10 * (1 * 1 * 10)
    mmacs_total += pw_conv_mmacs
    
    # MaxPooling: 无乘加操作，只有比较
    
    # BinaryDense: 输入500 -> 10输出 (pooling后尺寸需要计算)
    # 假设pooling后: (10, 5, 10) -> flatten 500
    dense_mmacs = 500 * 10
    mmacs_total += dense_mmacs
    
    return mmacs_total / 1e6  # 转换为百万

def analyze_computational_complexity(model):
    """分析计算复杂度"""
    print("\n" + "="*60)
    print("计算复杂度分析 (MMACs)")
    print("="*60)
    
    mmacs = calculate_mmacs(model)
    print(f"总计算量: {mmacs:.2f} MMACs")
    
    # 分解各模块计算量
    denoiser_mmacs = calculate_denoiser_mmacs()
    kws_mmacs = calculate_kws_mmacs()
    
    print(f"Denoiser计算量: {denoiser_mmacs:.2f} MMACs")
    print(f"KWS分类器计算量: {kws_mmacs:.2f} MMACs")
    
    # 与文献对比
    print(f"\n与文献对比:")
    print(f"  论文ISSCC 2020: ~1.5 MMACs")
    print(f"  MatchboxNet: ~12.6 MMACs") 
    print(f"  本模型: {mmacs:.2f} MMACs")
    
    return mmacs

def calculate_denoiser_mmacs():
    """单独计算Denoiser的MMACs"""
    mmacs = 0
    # Conv1D
    mmacs += 31 * 16 * 3 * 10 / 1e6
    # GRU
    mmacs += 3 * (16 + 16) * 16 * 31 / 1e6
    # Output Conv1D
    mmacs += 31 * 10 * 1 * 16 / 1e6
    return mmacs

def calculate_kws_mmacs():
    """单独计算KWS分类器的MMACs"""
    mmacs = 0
    # BinaryConv2D
    mmacs += 31 * 10 * 10 * (8 * 4 * 1) / 1e6
    # Depthwise Conv2D
    mmacs += 31 * 10 * (3 * 3) * 10 / 1e6
    # Pointwise Conv2D
    mmacs += 31 * 10 * 10 * (1 * 1 * 10) / 1e6
    # Dense
    mmacs += 500 * 10 / 1e6
    return mmacs


def estimate_energy_consumption(model, mmacs):
    """估算理论能耗"""
    print("\n" + "="*60)
    print("理论能耗估算")
    print("="*60)
    
    # 不同工艺下的能耗系数 (pJ/MAC)
    # 来源: ISSCC, JSSC等芯片论文
    energy_per_mac_45nm = 0.1   # pJ/MAC @45nm
    energy_per_mac_28nm = 0.05  # pJ/MAC @28nm  
    energy_per_mac_16nm = 0.02  # pJ/MAC @16nm
    
    # 二进制操作的能耗更低
    binary_energy_ratio = 0.1  # 二值化操作的能耗比例
    
    # 计算能耗
    energy_45nm = mmacs * 1e6 * energy_per_mac_45nm * 1e-12  # Joules
    energy_28nm = mmacs * 1e6 * energy_per_mac_28nm * 1e-12
    energy_16nm = mmacs * 1e6 * energy_per_mac_16nm * 1e-12
    
    # 考虑二值化的节能效果
    binary_energy_45nm = energy_45nm * (1 - binary_energy_ratio)
    
    print(f"能耗估算 (@45nm):")
    print(f"  标准精度: {energy_45nm*1e9:.2f} nJ")
    print(f"  二值化优化: {binary_energy_45nm*1e9:.2f} nJ")
    print(f"能耗估算 (@28nm): {energy_28nm*1e9:.2f} nJ")
    print(f"能耗估算 (@16nm): {energy_16nm*1e9:.2f} nJ")
    
    # 与文献对比
    print(f"\n与文献能耗对比:")
    print(f"  论文ISSCC 2020: 510 nW @0.41V")
    print(f"  Dbouk et al.: 0.44 μJ/decision")
    print(f"  Giraldo et al.: 18 μW SoC")
    
    return energy_28nm

def calculate_memory_bandwidth(model):
    """估算内存带宽需求"""
    print("\n" + "="*60)
    print("内存带宽分析")
    print("="*60)
    
    # 激活值内存
    # MFCC输入: 31*10 = 310个值
    # 中间激活值估算
    total_activations = 310 + (31*16) + (31*16) + (31*10)  # 输入 + 各层输出
    
    # 权重内存（考虑二值化）
    binary_weight_bits = 1  # 二值化权重用1位表示
    fp_weight_bits = 32     # 全精度权重用32位表示
    
    # 估算权重存储
    total_params = sum([np.prod(layer.get_weights()[0].shape) 
                       for layer in model.layers if layer.get_weights()])
    
    print(f"内存需求:")
    print(f"  激活值大小: ~{total_activations}个值")
    print(f"  权重参数: {total_params:,}个")
    print(f"  二值化存储: ~{total_params/8/1024:.2f} KB (1-bit权重)")
    print(f"  全精度存储: ~{total_params*4/1024:.2f} KB (32-bit权重)")
    
    return total_activations


def analyze_real_time_performance(mmacs):
    """分析实时性能"""
    print("\n" + "="*60)
    print("实时性能分析")
    print("="*60)
    
    # 假设不同时钟频率下的性能
    clock_frequencies = [50, 100, 200]  # MHz
    
    for freq in clock_frequencies:
        # 简化假设：1 MAC/cycle
        time_per_inference = (mmacs * 1e6) / (freq * 1e6)  # 秒
        inferences_per_second = 1.0 / time_per_inference
        
        print(f"@{freq}MHz: {time_per_inference*1000:.2f} ms/inference, "
              f"{inferences_per_second:.1f} inferences/sec")
    
    # 实时性要求：音频长度1秒，需要在1秒内完成处理
    audio_duration = 1.0  # 秒
    max_processing_time = audio_duration  # 实时要求
    
    print(f"\n实时性要求: <{max_processing_time*1000:.0f} ms处理时间")
    print(f"当前估算: {((mmacs * 1e6) / (100 * 1e6)) * 1000:.2f} ms @100MHz")


def evaluate_mfcc_quality(enhanced_mfcc, clean_mfcc, noisy_mfcc):
    """全面的MFCC质量评估"""
    metrics = {}
    
    # 1. 频谱失真指标
    metrics['mse'] = tf.reduce_mean(tf.square(enhanced_mfcc - clean_mfcc)).numpy()
    metrics['mae'] = tf.reduce_mean(tf.abs(enhanced_mfcc - clean_mfcc)).numpy()
    
    # 2. 信噪比改进
    noise_power = tf.reduce_mean(tf.square(enhanced_mfcc - clean_mfcc))
    signal_power = tf.reduce_mean(tf.square(clean_mfcc))
    metrics['snr_improvement'] = 10 * tf.math.log(signal_power / (noise_power + 1e-8)) / tf.math.log(10.0)
    metrics['snr_improvement'] = metrics['snr_improvement'].numpy()
    
    # 3. 频谱包络相似度
    def spectral_envelope_similarity(mfcc1, mfcc2):
        # 计算MFCC的统计相似度
        corr_coeff = np.corrcoef(mfcc1.numpy().flatten(), mfcc2.numpy().flatten())[0,1]
        return corr_coeff
    
    metrics['spectral_correlation'] = spectral_envelope_similarity(enhanced_mfcc, clean_mfcc)
    
    # 4. 特征分布匹配度
    def distribution_similarity(mfcc1, mfcc2):
        from scipy import stats
        stat, p_value = stats.ks_2samp(mfcc1.numpy().flatten(), mfcc2.numpy().flatten())
        return 1 - stat  # 越接近1表示分布越相似
    
    metrics['distribution_similarity'] = distribution_similarity(enhanced_mfcc, clean_mfcc)
    
    return metrics

def evaluate_perceptual_quality(enhanced_mfcc, noisy_mfcc):
    """感知质量评估 - 无需干净参考"""
    metrics = {}
    
    # 1. 特征平滑度（降噪效果）
    def temporal_smoothness(mfcc):
        # 计算时间维度的变化率，越平滑说明降噪越好
        diff = tf.abs(mfcc[:, 1:] - mfcc[:, :-1])
        return tf.reduce_mean(diff).numpy()
    
    metrics['enhanced_smoothness'] = temporal_smoothness(enhanced_mfcc)
    metrics['noisy_smoothness'] = temporal_smoothness(noisy_mfcc)
    metrics['smoothness_improvement'] = metrics['noisy_smoothness'] - metrics['enhanced_smoothness']
    
    # 2. 特征一致性（帧间一致性）
    def frame_consistency(mfcc):
        # 计算相邻帧的余弦相似度
        frames = mfcc
        cos_sim = tf.keras.losses.cosine_similarity(frames[:, 1:], frames[:, :-1])
        return tf.reduce_mean(cos_sim).numpy()
    
    metrics['enhanced_consistency'] = frame_consistency(enhanced_mfcc)
    
    # 3. 信息熵变化
    def feature_entropy(mfcc):
        # 特征的信息熵，适中的熵值通常更好
        from scipy import stats
        hist, _ = np.histogram(mfcc.numpy().flatten(), bins=50, density=True)
        entropy = stats.entropy(hist + 1e-8)
        return entropy
    
    metrics['enhanced_entropy'] = feature_entropy(enhanced_mfcc)
    metrics['noisy_entropy'] = feature_entropy(noisy_mfcc)
    
    return metrics

def evaluate_mfcc_similarity(enhanced_mfcc, clean_mfcc):
    """评估MFCC特征相似度的多种指标"""
    
    # 1. 均方误差 (MSE) - 您已在损失函数中使用
    mse = tf.keras.losses.MSE(clean_mfcc, enhanced_mfcc).numpy()
    
    # 2. 余弦相似度 (更关注特征方向)
    cosine_sim = tf.reduce_mean(
        tf.keras.losses.cosine_similarity(clean_mfcc, enhanced_mfcc, axis=-1)
    ).numpy()
    
    # 3. 信噪比改进 (SNR Improvement)
    noise_power = tf.reduce_mean(tf.square(enhanced_mfcc - clean_mfcc))
    signal_power = tf.reduce_mean(tf.square(clean_mfcc))
    snr_improvement = 10 * tf.math.log(signal_power / (noise_power + 1e-8)) / tf.math.log(10.0)
    snr_improvement = snr_improvement.numpy()
    
    # 4. 皮尔逊相关系数
    clean_flat = tf.reshape(clean_mfcc, [-1])
    enhanced_flat = tf.reshape(enhanced_mfcc, [-1])
    correlation = tfp.stats.correlation(clean_flat, enhanced_flat).numpy()
    
    return {
        'mse': mse,
        'cosine_similarity': -cosine_sim,  # 转换为相似度（原函数返回距离）
        'snr_improvement_db': snr_improvement,
        'pearson_correlation': correlation
    }



def plot_feature_distribution_evolution(noisy, enhanced):
    """特征分布演变分析"""
    plt.figure(figsize=(12, 4))
    
    # 选择几个关键MFCC系数
    coeffs = [0, 3, 6, 9]
    
    for i, coeff in enumerate(coeffs):
        plt.subplot(1, 4, i+1)
        
        noisy_coeff = noisy[..., coeff].numpy().flatten()
        enhanced_coeff = enhanced[..., coeff].numpy().flatten()
        
        plt.hist(noisy_coeff, bins=50, alpha=0.6, label='Noisy', density=True)
        plt.hist(enhanced_coeff, bins=50, alpha=0.6, label='Enhanced', density=True)
        plt.title(f'MFCC Coeff {coeff}')
        plt.legend()
    
    plt.tight_layout()
    plt.show()

def analyze_feature_quality_test(model, test_dataset, num_samples=100):
    """分析特征质量 - 测试集版本（没有干净参考）"""
    print("\n" + "="*60)
    print("MFCC特征质量分析 (测试集)")
    print("="*60)
    
    # 测试集没有干净参考，只能分析增强前后的变化
    enhanced_features = []
    noisy_features = []
    
    sample_count = 0
    for noisy_mfcc, labels in test_dataset:
        if sample_count >= num_samples:
            break
            
        # 获取增强后的MFCC
        _, enhanced_mfcc = model(noisy_mfcc, training=False)
        
        enhanced_features.append(enhanced_mfcc.numpy())
        noisy_features.append(noisy_mfcc.numpy())
        
        sample_count += len(noisy_mfcc)
    
    # 计算增强前后的统计特性
    enhanced_features = np.concatenate(enhanced_features, axis=0)
    noisy_features = np.concatenate(noisy_features, axis=0)
    
    print("特征统计特性:")
    print(f"  noisy MFCC - 均值: {np.mean(noisy_features):.4f}, 标准差: {np.std(noisy_features):.4f}")
    print(f"  enh MFCC - 均值: {np.mean(enhanced_features):.4f}, 标准差: {np.std(enhanced_features):.4f}")
    print(f"  dynamic range ratio: {np.ptp(enhanced_features)/np.ptp(noisy_features):.4f}")
    
    return {
        'noisy_mean': np.mean(noisy_features),
        'noisy_std': np.std(noisy_features),
        'enhanced_mean': np.mean(enhanced_features),
        'enhanced_std': np.std(enhanced_features),
        'dynamic_range_ratio': np.ptp(enhanced_features)/np.ptp(noisy_features)
    }



import matplotlib.pyplot as plt
import seaborn as sns

def visualize_mfcc_comparison_test(noisy_mfcc, enhanced_mfcc, labels, sample_idx=0):
    """可视化MFCC特征对比 - 测试集版本"""
    
    # 选择样本
    noisy_sample = noisy_mfcc[sample_idx].numpy().T
    enhanced_sample = enhanced_mfcc[sample_idx].numpy().T
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 1. 原始带噪MFCC
    im1 = axes[0].imshow(noisy_sample, aspect='auto', origin='lower', cmap='viridis')
    axes[0].set_title(f'noisy MFCC (标签: {labels[sample_idx].numpy()})')
    axes[0].set_ylabel('MFCC')
    plt.colorbar(im1, ax=axes[0])
    
    # 2. 增强后MFCC  
    im2 = axes[1].imshow(enhanced_sample, aspect='auto', origin='lower', cmap='viridis')
    axes[1].set_title('enhanced MFCC')
    plt.colorbar(im2, ax=axes[1])
    
    # 3. 改进热图
    improvement = enhanced_sample - noisy_sample
    im3 = axes[2].imshow(improvement, aspect='auto', origin='lower', cmap='RdBu_r',
                        vmin=-np.max(np.abs(improvement)), vmax=np.max(np.abs(improvement)))
    axes[2].set_title('enhanced MFCC -noisy MFCC')
    axes[2].set_xlabel('时间帧')
    plt.colorbar(im3, ax=axes[2])
    
    plt.tight_layout()
    plt.savefig(os.path.join(TEST_RESULTS, 'mfcc_comparison_test.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
def plot_mfcc_distributions(noisy_mfcc, enhanced_mfcc, clean_mfcc):
    """绘制MFCC系数分布对比"""
    
    plt.figure(figsize=(15, 5))
    
    # 选择几个有代表性的MFCC系数
    mfcc_coeffs = [0, 3, 6, 9]  # 低频、中频、高频系数
    
    for i, coeff in enumerate(mfcc_coeffs):
        plt.subplot(1, 4, i+1)
        
        # 展平所有时间帧的特定MFCC系数
        noisy_flat = tf.reshape(noisy_mfcc[..., coeff], [-1]).numpy()
        enhanced_flat = tf.reshape(enhanced_mfcc[..., coeff], [-1]).numpy()
        clean_flat = tf.reshape(clean_mfcc[..., coeff], [-1]).numpy()
        
        # 绘制分布直方图
        plt.hist(noisy_flat, bins=50, alpha=0.5, label='noisy', density=True)
        plt.hist(enhanced_flat, bins=50, alpha=0.5, label='enhanced', density=True) 
        plt.hist(clean_flat, bins=50, alpha=0.5, label='clean', density=True)
        
        plt.title(f'MFCC {coeff} distribution')
        plt.legend()
    
    plt.tight_layout()
    plt.show()


def analyze_classifier_confidence_test(model, test_dataset):
    """分析分类器置信度 - 测试集版本"""
    
    confidences = {
        'noisy': [],
        'enhanced': []
    }
    
    predictions = {
        'noisy': [],
        'enhanced': []
    }
    
    true_labels = []
    
    for noisy_mfcc, labels in test_dataset:
        # 直接对带噪特征分类
        pred_noisy = model.kws(noisy_mfcc, training=False)
        conf_noisy = tf.reduce_max(pred_noisy, axis=1).numpy()
        pred_labels_noisy = tf.argmax(pred_noisy, axis=1).numpy()
        
        # 对增强特征分类
        pred_enhanced, enhanced_mfcc = model(noisy_mfcc, training=False)
        conf_enhanced = tf.reduce_max(pred_enhanced, axis=1).numpy()
        pred_labels_enhanced = tf.argmax(pred_enhanced, axis=1).numpy()
        
        confidences['noisy'].extend(conf_noisy)
        confidences['enhanced'].extend(conf_enhanced)
        
        predictions['noisy'].extend(pred_labels_noisy)
        predictions['enhanced'].extend(pred_labels_enhanced)
        true_labels.extend(labels.numpy())
    
    # 计算平均置信度
    avg_conf = {key: np.mean(values) for key, values in confidences.items()}
    
    # 计算准确率
    acc_noisy = np.mean(np.array(predictions['noisy']) == np.array(true_labels))
    acc_enhanced = np.mean(np.array(predictions['enhanced']) == np.array(true_labels))
    
    print("\n分类器性能分析:")
    print(f"  带噪特征准确率: {acc_noisy:.4f}")
    print(f"  增强特征准确率: {acc_enhanced:.4f}")
    print(f"  准确率提升: {acc_enhanced - acc_noisy:.4f}")
    print(f"  带噪特征平均置信度: {avg_conf['noisy']:.4f}")
    print(f"  增强特征平均置信度: {avg_conf['enhanced']:.4f}") 
    print(f"  置信度提升: {avg_conf['enhanced'] - avg_conf['noisy']:.4f}")
    
    # 绘制置信度分布
    plt.figure(figsize=(10, 6))
    plt.hist(confidences['noisy'], bins=50, alpha=0.6, label='带噪', density=True)
    plt.hist(confidences['enhanced'], bins=50, alpha=0.6, label='增强', density=True)
    plt.xlabel('分类置信度')
    plt.ylabel('密度')
    plt.title('分类器置信度分布对比 (测试集)')
    plt.legend()
    plt.savefig(os.path.join(TEST_RESULTS, 'confidence_distribution_test.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    return {
        'accuracy_noisy': acc_noisy,
        'accuracy_enhanced': acc_enhanced,
        'accuracy_improvement': acc_enhanced - acc_noisy,
        'confidence_noisy': avg_conf['noisy'],
        'confidence_enhanced': avg_conf['enhanced'],
        'confidence_improvement': avg_conf['enhanced'] - avg_conf['noisy']
    }


def comprehensive_denoising_evaluation_test(model, test_dataset, num_samples=100):
    """综合评估降噪效果 - 测试集版本"""
    print("="*60)
    print("MFCC降噪网络综合评估 (测试集)")
    print("="*60)
    
    # 1. 特征统计特性评估
    feature_metrics = analyze_feature_quality_test(model, test_dataset, num_samples)
    
    # 2. 分类器置信度评估
    confidence_metrics = analyze_classifier_confidence_test(model, test_dataset)
    
    # 3. 可视化示例（仅显示带噪和增强对比）
    for noisy_mfcc, labels in test_dataset.take(1):
        pred, enhanced_mfcc = model(noisy_mfcc, training=False)
        visualize_mfcc_comparison_test(noisy_mfcc, enhanced_mfcc, labels)
        break
    
    evaluation_report = {
        'feature_statistics': feature_metrics,
        'classifier_confidence': confidence_metrics
    }
    
    return evaluation_report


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
    total_params = denoiser_params + classifier_params
    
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


    print("\n" + "="*80)
    print("系统效率分析")
    print("="*80)
    
    # 计算计算复杂度
    mmacs = analyze_computational_complexity(model)
    
    # 估算能耗
    energy = estimate_energy_consumption(model, mmacs)
    
    # 分析内存带宽
    bandwidth = calculate_memory_bandwidth(model)
    
    # 实时性分析
    analyze_real_time_performance(mmacs)

    
    # 继续原有的测试流程
    # 加载权重
    model.load_weights(weights_path)
    print(f"Loaded weights from {weights_path}")
    
    # 综合评估降噪效果
    evaluation_report = comprehensive_denoising_evaluation_test(model, test_ds)
    
    # 保存评估结果
    with open(os.path.join(TEST_RESULTS, 'denoising_evaluation.json'), 'w') as f:
        import json
        # 将numpy类型转换为Python原生类型
        report_serializable = {}
        for key, value in evaluation_report.items():
            if isinstance(value, dict):
                report_serializable[key] = {k: float(v) if isinstance(v, (np.float32, np.float64)) else v 
                                          for k, v in value.items()}
            else:
                report_serializable[key] = float(value) if isinstance(value, (np.float32, np.float64)) else value
        json.dump(report_serializable, f, indent=2)
        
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
    parser.add_argument('--data_dir', default= './datasets/train_10item_0dB', help='train folder containing clean/ and noisy/')
    parser.add_argument('--test_dir', default= './datasets/test_10item_0dB', help='test folder containing noisy/ with left/ and right/ subdirectories')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--mode', choices=['train', 'test'], default='test', 
                       help='mode: train or test')
    parser.add_argument('--weights', default='./bSE1+KWS_10item_0dB_weights_binaryNN/final.weights.h5', help='path to model weights for testing')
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
        model = BinaryJointModel()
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