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
CKPT = f'qSE+bKWS_{NUM_CLASSES}item_-10dB_weights_binaryNN'
LOGS = f'qSE+bKWS_{NUM_CLASSES}item_-10dB_logs'
TEST_RESULTS = f'qSE+bKWS_{NUM_CLASSES}item_-10dB_test_results'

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

# ---------- 二值化Denoiser ----------
class BinaryConv1D(tf.keras.layers.Layer):
    def __init__(self, filters, kernel_size, padding='same', activation=None):
        super().__init__()
        self.filters = filters
        self.kernel_size = kernel_size
        self.padding = padding
        self.activation = tf.keras.activations.get(activation)
    
    def build(self, input_shape):
        self.kernel = self.add_weight(
            shape=(self.kernel_size, input_shape[-1], self.filters),
            initializer='glorot_uniform',
            trainable=True
        )
        self.bias = self.add_weight(
            shape=(self.filters,),
            initializer='zeros',
            trainable=True
        )
    
    def binarize(self, x):
        """二值化函数，使用直通估计器"""
        # 前向传播：符号函数
        # 反向传播：直通估计器（保持梯度流动）
        @tf.custom_gradient
        def _binarize(x):
            def grad(dy):
                # 直通估计器：梯度直接传递，但在|x|>1时截断
                return tf.where(tf.abs(x) <= 1.0, dy, 0.0)
            return tf.sign(x), grad
        
        return _binarize(x)
    
    def call(self, inputs, training=None):
        # 二值化权重
        binary_kernel = self.binarize(self.kernel)
        
        # 可选：二值化输入激活
        if training:
            binary_inputs = self.binarize(inputs)
        else:
            binary_inputs = inputs
        
        output = tf.nn.conv1d(
            binary_inputs, 
            binary_kernel, 
            stride=1, 
            padding=self.padding.upper()
        ) + self.bias
        
        if self.activation:
            output = self.activation(output)
        
        return output

class QuantizedGRU(tf.keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.gru_layer = tf.keras.layers.GRU(units, return_sequences=True, return_state=False)
        
    def build(self, input_shape):
        # 让内置GRU层自己构建
        self.gru_layer.build(input_shape)
        super().build(input_shape)
        
    def call(self, inputs, training=None, quantize_inference=True):
        if training or not quantize_inference:
            # 训练时直接使用GRU
            return self.gru_layer(inputs)
        else:
            # 推理时进行量化
            return self._quantized_inference(inputs)
    
    def _quantized_inference(self, inputs):
        """推理时的量化实现"""
        # 获取GRU层的权重
        gru_weights = self.gru_layer.get_weights()
        kernel, recurrent_kernel, bias = gru_weights
        
        # 量化kernel
        kernel_scale = tf.reduce_max(tf.abs(kernel), axis=0) / 127.0
        kernel_quantized = tf.round(kernel / kernel_scale)
        kernel_quantized = tf.clip_by_value(kernel_quantized, -128, 127)
        kernel_dequantized = kernel_quantized * kernel_scale
        
        # 量化recurrent_kernel
        recurrent_scale = tf.reduce_max(tf.abs(recurrent_kernel), axis=0) / 127.0
        recurrent_quantized = tf.round(recurrent_kernel / recurrent_scale)
        recurrent_quantized = tf.clip_by_value(recurrent_quantized, -128, 127)
        recurrent_dequantized = recurrent_quantized * recurrent_scale
        
        # 使用量化后的权重创建临时GRU层
        temp_gru = tf.keras.layers.GRU(
            self.units,
            return_sequences=True,
            kernel_initializer=tf.keras.initializers.Constant(kernel_dequantized.numpy()),
            recurrent_initializer=tf.keras.initializers.Constant(recurrent_dequantized.numpy()),
            bias_initializer=tf.keras.initializers.Constant(bias)
        )
        temp_gru.build(inputs.shape)
        
        output = temp_gru(inputs)
        
        # 计算存储节省
        original_size = (kernel.nbytes + recurrent_kernel.nbytes) / 1024
        quantized_size = (kernel_quantized.nbytes + recurrent_quantized.nbytes) / 1024
        print(f"GRU量化: {original_size:.2f}KB -> {quantized_size:.2f}KB (减少{(1-quantized_size/original_size)*100:.1f}%)")
        
        return output
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'units': self.units,
        })
        return config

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

# ---------- 修改BinaryKWSclassifier的注释说明 ----------
class EnhancedBinaryKWSclassifier(Model):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # 输入: (batch, time, mfcc) -> (batch, time, mfcc, 1)
        self.reshape = Reshape((-1, N_MFCC, 1))
        
        # 第一层卷积 - 增加通道数
        self.conv1 = BinaryConv2D(32, (8, 4), padding='same')  # 从10增加到32
        self.bn1 = BatchNormalization(scale=False)
        self.relu1 = ReLU()
        self.pool1 = MaxPooling2D((2, 2))
        
        # 第二层深度可分离卷积
        self.dw_conv1 = DepthwiseConv2D((3, 3), use_bias=False, padding='same')
        self.bn2 = BatchNormalization(scale=False)
        self.relu2 = ReLU()
        self.pw_conv1 = BinaryConv2D(64, (1, 1), padding='same')  # 增加通道数
        self.bn3 = BatchNormalization(scale=False)
        self.relu3 = ReLU()
        self.pool2 = MaxPooling2D((2, 2))
        
        # 第三层深度可分离卷积
        self.dw_conv2 = DepthwiseConv2D((3, 3), use_bias=False, padding='same')
        self.bn4 = BatchNormalization(scale=False)
        self.relu4 = ReLU()
        self.pw_conv2 = BinaryConv2D(128, (1, 1), padding='same')  # 进一步增加通道数
        self.bn5 = BatchNormalization(scale=False)
        self.relu5 = ReLU()
        self.pool3 = MaxPooling2D((2, 1))
        
        # 全局平均池化替代Flatten，减少参数
        self.global_avg_pool = GlobalAveragePooling2D()
        
        # 添加Dropout防止过拟合
        self.dropout1 = Dropout(0.3)
        
        # 中间全连接层
        self.dense1 = BinaryDense(64)
        self.bn6 = BatchNormalization(scale=False)
        self.relu6 = ReLU()
        self.dropout2 = Dropout(0.2)
        
        # 输出层
        self.dense2 = BinaryDense(num_classes)
        self.bn7 = BatchNormalization(scale=False)
        self.softmax = Activation('softmax')
    
    def call(self, x):
        x = self.reshape(x)
        
        # 第一层
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        # 第二层
        x = self.dw_conv1(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pw_conv1(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.pool2(x)
        
        # 第三层
        x = self.dw_conv2(x)
        x = self.bn4(x)
        x = self.relu4(x)
        x = self.pw_conv2(x)
        x = self.bn5(x)
        x = self.relu5(x)
        x = self.pool3(x)
        
        # 分类头
        x = self.global_avg_pool(x)
        x = self.dropout1(x)
        
        x = self.dense1(x)
        x = self.bn6(x)
        x = self.relu6(x)
        x = self.dropout2(x)
        
        x = self.dense2(x)
        x = self.bn7(x)
        x = self.softmax(x)
        return x
    
class EnhancedDenoiser(Model):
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


class Denoiser(Model):
    def __init__(self):
        super().__init__()
        # 大幅简化网络结构
        self.c1 = Conv1D(16, 3, padding='same', activation='relu')  # 减少通道数
        # 移除LSTM，用更小的GRU替代
        self.gru = GRU(16, return_sequences=True)  # GRU参数比LSTM少
        # 直接输出，移除额外卷积层
        self.output_layer = Conv1D(N_MFCC, 1, padding='same', activation='linear')  # 使用1x1卷积
    
    def call(self, x):
        x = self.c1(x)
        x = self.gru(x)
        return self.output_layer(x)
    
    def count_params(self):
        """计算Denoiser的总参数数量"""
        total = 0
        for layer in self.layers:
            if hasattr(layer, 'count_params'):
                total += layer.count_params()
        return total

# class PostTrainingBinaryDenoiser(Model):
#     def __init__(self):
#         super().__init__()
#         self.c1 = Conv1D(16, 3, padding='same', activation='relu')
#         self.gru = GRU(16, return_sequences=True)
#         self.output_layer = Conv1D(N_MFCC, 1, padding='same', activation='linear')
        
#         # 存储原始权重
#         self.original_weights = {}
    
#     def save_original_weights(self):
#         """保存原始权重"""
#         for i, layer in enumerate(self.layers):
#             if hasattr(layer, 'kernel'):
#                 self.original_weights[i] = layer.kernel.numpy()
    
#     def binarize_for_inference(self):
#         """推理时二值化权重"""
#         for i, layer in enumerate(self.layers):
#             if hasattr(layer, 'kernel') and i in self.original_weights:
#                 weights = self.original_weights[i]
#                 alpha = np.mean(np.abs(weights))
#                 binary_weights = alpha * np.sign(weights)
#                 layer.kernel.assign(binary_weights)
    
#     def restore_original_weights(self):
#         """恢复原始权重"""
#         for i, layer in enumerate(self.layers):
#             if hasattr(layer, 'kernel') and i in self.original_weights:
#                 layer.kernel.assign(self.original_weights[i])
    
#     def call(self, x, training=None, binary_inference=False):
#         if binary_inference and not training:
#             self.binarize_for_inference()
        
#         x = self.c1(x)
#         x = self.gru(x)
#         x = self.output_layer(x)
        
#         if binary_inference and not training:
#             self.restore_original_weights()
        
#         return x


class PostTrainingBinaryDenoiser(Model):
    def __init__(self):
        super().__init__()
        self.c1 = Conv1D(16, 3, padding='same', activation='relu')
        
        # 使用量化GRU替代原GRU
        self.gru = QuantizedGRU(16)  # 替换原来的 GRU(16)
        
        self.output_layer = Conv1D(N_MFCC, 1, padding='same', activation='linear')
        
        # 存储原始权重
        self.original_weights = {}
    
    def save_original_weights(self):
        """保存原始权重"""
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'kernel'):
                self.original_weights[i] = layer.kernel.numpy()
            # 特别保存GRU的权重
            if isinstance(layer, QuantizedGRU):
                self.original_weights['gru_kernel'] = layer.kernel.numpy()
                self.original_weights['gru_recurrent_kernel'] = layer.recurrent_kernel.numpy()
                self.original_weights['gru_bias'] = layer.bias.numpy()
    
    def binarize_for_inference(self):
        """推理时二值化卷积层权重"""
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'kernel') and i in self.original_weights:
                weights = self.original_weights[i]
                alpha = np.mean(np.abs(weights))
                binary_weights = alpha * np.sign(weights)
                layer.kernel.assign(binary_weights)
    
    def restore_original_weights(self):
        """恢复原始权重"""
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'kernel') and i in self.original_weights:
                layer.kernel.assign(self.original_weights[i])
            # 恢复GRU权重
            if isinstance(layer, QuantizedGRU):
                layer.kernel.assign(self.original_weights['gru_kernel'])
                layer.recurrent_kernel.assign(self.original_weights['gru_recurrent_kernel'])
                layer.bias.assign(self.original_weights['gru_bias'])
    
    def call(self, x, training=None, binary_inference=False, quantize_gru=True):
        if binary_inference and not training:
            self.binarize_for_inference()
        
        x = self.c1(x)
        
        # 传递量化参数给GRU
        x = self.gru(x, training=training, quantize_inference=quantize_gru and not training)
        
        x = self.output_layer(x)
        
        if binary_inference and not training:
            self.restore_original_weights()
        
        return x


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
        self.den = PostTrainingBinaryDenoiser()  # 使用修改后的Denoiser
        self.kws = BinaryKWSclassifier()
        
    def call(self, x, training=None, binary_inference=False, quantize_gru=True):
        # 在训练阶段保存原始权重
        if training and not hasattr(self, '_weights_saved'):
            self.den.save_original_weights()
            self._weights_saved = True
        
        # 传递quantize_gru参数给denoiser
        clean = self.den(x, training=training, 
                        binary_inference=binary_inference, 
                        quantize_gru=quantize_gru)
        pred = self.kws(clean)
        return pred, clean

def print_quantization_stats(model, quantize_gru=True):
    """打印量化统计信息"""
    print("\n" + "="*80)
    print("量化存储分析")
    print("="*80)
    
    total_params = 0
    quantized_params = 0
    storage_fp32 = 0
    storage_quantized = 0
    
    # 分析Denoiser
    for layer in model.den.layers:
        layer_params = layer.count_params() if hasattr(layer, 'count_params') else 0
        total_params += layer_params
        
        if isinstance(layer, QuantizedGRU) and quantize_gru:
            # GRU量化后：每个参数1字节
            gru_params = layer_params
            quantized_params += gru_params
            storage_quantized += gru_params * 1  # 1字节/参数
            storage_fp32 += gru_params * 4      # 4字节/参数
            print(f"  QuantizedGRU: {gru_params}参数 | 8位量化")
            
        elif hasattr(layer, 'kernel') and isinstance(layer, (Conv1D, Conv2D, Dense)):
            # 卷积/全连接层：二值化或全精度
            kernel_params = np.prod(layer.kernel.shape.as_list())
            bias_params = np.prod(layer.bias.shape.as_list()) if hasattr(layer, 'bias') else 0
            
            if hasattr(layer, 'binarize') or isinstance(layer, (BinaryConv2D, BinaryDense)):
                # 二值化层：权重1位，偏置32位
                storage_quantized += (kernel_params / 8) + (bias_params * 4)
                quantized_params += kernel_params
                print(f"  {layer.name}: {kernel_params}权重(1位) + {bias_params}偏置(32位)")
            else:
                # 全精度层
                storage_quantized += layer_params * 4
                storage_fp32 += layer_params * 4
                print(f"  {layer.name}: {layer_params}参数 | 全精度32位")
    
    print(f"\n存储需求对比:")
    print(f"  全精度(FP32): {storage_fp32:>8,} bytes ({storage_fp32/1024:>7.2f} KB)")
    print(f"  量化后存储:   {storage_quantized:>8,} bytes ({storage_quantized/1024:>7.2f} KB)")
    
    if storage_fp32 > 0:
        reduction = (1 - storage_quantized / storage_fp32) * 100
        print(f"  存储减少:     {reduction:.1f}%")
    
    print(f"  量化参数比例: {quantized_params/total_params*100:.1f}%")

# ---------- 测试函数 ----------
def test_model(test_data_dir, weights_path, quantize_gru=True):
    """在测试数据集上评估模型性能，支持GRU量化"""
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
    
    # 加载权重
    model.load_weights(weights_path)
    print(f"Loaded weights from {weights_path}")
    print(f"GRU量化: {'启用' if quantize_gru else '禁用'}")
    
    # 3. 评估模型
    test_acc = tf.metrics.SparseCategoricalAccuracy()
    all_preds = []
    all_labels = []
    
    for noisy_mfcc, labels in test_ds:
        # 传递quantize_gru参数
        pred, _ = model(noisy_mfcc, training=False, 
                       binary_inference=True, 
                       quantize_gru=quantize_gru)
        test_acc.update_state(labels, pred)
        
        # 收集预测和标签用于详细分析
        all_preds.extend(tf.argmax(pred, axis=1).numpy())
        all_labels.extend(labels.numpy())
    
    accuracy = test_acc.result().numpy()
    print(f"Test Accuracy: {accuracy:.4f}")
    
    # 4. 计算量化后的存储节省
    print_quantization_stats(model, quantize_gru)
    print("\n" + "="*80)

    
    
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
    parser.add_argument('--data_dir', default='./datasets/GSCD_10dB/train', help='train folder')
    parser.add_argument('--test_dir', default='./datasets/GSCD_10dB/test', help='test folder')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--mode', choices=['train', 'test'], default='train')
    parser.add_argument('--weights', default='./bSE4+KWS_10item_-10dB_weights_binaryNN/final.weights.h5')
    parser.add_argument('--quantize_gru', action='store_true', help='在测试时启用GRU量化')
    parser.add_argument('--no_quantize_gru', action='store_false', dest='quantize_gru', help='在测试时禁用GRU量化')
    parser.set_defaults(quantize_gru=True)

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

        # 在训练循环之前添加模型构建和权重保存
        print("Building model and saving initial weights...")
        for n_mfcc, c_mfcc, lab in train_ds.take(1):
            _ = model(n_mfcc, training=True)
            break
        model.den.save_original_weights()
        print("Initial weights saved.")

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
        test_model(args.test_dir, args.weights, quantize_gru=args.quantize_gru)

if __name__ == '__main__':
    main()