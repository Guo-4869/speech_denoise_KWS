#!/usr/bin/env python3
"""
GSCD 目录结构适配版 - 优化版本
CNN+LSTM 去噪 Log-Mel Spectrogram + 二值化CNN 关键词识别
增加多尺度损失、注意力机制、继续训练和频谱对比功能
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
# 修改为对数梅尔频谱参数
N_MELS = 64  # 梅尔滤波器数量
FRAME_LEN = 1024
FRAME_STEP = 512
NUM_CLASSES = 10   # 根据你的关键词数量修改
BATCH = 32
EPOCHS = 50
ALPHA = 0.2       # MSE vs CE 权重
BETA = 0.3        # 多尺度频谱损失权重
GAMMA = 0.1       # 感知损失权重

# 关键词列表 - 使用你的实际关键词
CLASS_NAMES = ['left', 'right', 'up', 'down', 'yes', 'no', 'stop', 'go', 'on', 'off']

# 修改保存路径
CKPT = f'newlogmel_SE+KWS_{NUM_CLASSES}item_10dB_weights_binaryNN'
LOGS = f'newlogmel_SE+KWS_{NUM_CLASSES}item_10dB_logs'
TEST_RESULTS = f'newlogmel_SE+KWS_{NUM_CLASSES}item_10dB_test_results'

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

# ---------- 多尺度频谱损失 ----------
class MultiScaleSpectralLoss(tf.keras.losses.Loss):
    def __init__(self, n_mels_list=[32, 64, 128], name='multi_scale_spectral_loss'):
        super().__init__(name=name)
        self.n_mels_list = n_mels_list
        
    def call(self, y_true, y_pred):
        total_loss = 0.0
        for n_mels in self.n_mels_list:
            # 对现有Mel频谱进行下采样或上采样来模拟多尺度
            if n_mels < y_true.shape[-1]:
                # 下采样到更小的Mel维度
                true_resized = tf.image.resize(
                    tf.expand_dims(y_true, -1), 
                    [y_true.shape[1], n_mels]
                )[..., 0]
                pred_resized = tf.image.resize(
                    tf.expand_dims(y_pred, -1), 
                    [y_pred.shape[1], n_mels]
                )[..., 0]
            elif n_mels > y_true.shape[-1]:
                # 上采样到更大的Mel维度
                true_resized = tf.image.resize(
                    tf.expand_dims(y_true, -1), 
                    [y_true.shape[1], n_mels]
                )[..., 0]
                pred_resized = tf.image.resize(
                    tf.expand_dims(y_pred, -1), 
                    [y_pred.shape[1], n_mels]
                )[..., 0]
            else:
                # 相同维度，直接使用
                true_resized = y_true
                pred_resized = y_pred
            
            # L1损失保留更多细节
            scale_loss = tf.reduce_mean(tf.abs(true_resized - pred_resized))
            total_loss += scale_loss
            
        return total_loss / len(self.n_mels_list)

# ---------- 感知损失 ----------
class PerceptualLoss(tf.keras.losses.Loss):
    def __init__(self, name='perceptual_loss'):
        super().__init__(name=name)
        
    def call(self, y_true, y_pred):
        # 简化的感知损失：在不同频率带计算损失
        # 低频带 (0-25%)
        low_band_true = y_true[:, :, :y_true.shape[2]//4]
        low_band_pred = y_pred[:, :, :y_pred.shape[2]//4]
        low_loss = tf.reduce_mean(tf.abs(low_band_true - low_band_pred))
        
        # 中频带 (25%-75%)
        mid_start = y_true.shape[2]//4
        mid_end = 3 * y_true.shape[2]//4
        mid_band_true = y_true[:, :, mid_start:mid_end]
        mid_band_pred = y_pred[:, :, mid_start:mid_end]
        mid_loss = tf.reduce_mean(tf.abs(mid_band_true - mid_band_pred))
        
        # 高频带 (75%-100%)
        high_band_true = y_true[:, :, 3*y_true.shape[2]//4:]
        high_band_pred = y_pred[:, :, 3*y_pred.shape[2]//4:]
        high_loss = tf.reduce_mean(tf.abs(high_band_true - high_band_pred))
        
        # 加权组合不同频带的损失
        return 0.4 * low_loss + 0.4 * mid_loss + 0.2 * high_loss

# ---------- 对数梅尔频谱提取函数 ----------
def extract_log_mel_spectrogram(audio):
    """
    提取对数梅尔频谱特征替代MFCC
    """
    audio = fix_len(audio)  # (16000,)
    
    # 计算短时傅里叶变换
    stft = tf.signal.stft(audio,
                          frame_length=FRAME_LEN,
                          frame_step=FRAME_STEP)
    mag = tf.abs(stft)  # (T, F)
    
    # 计算梅尔频谱
    num_bins = FRAME_LEN // 2 + 1  # = 513
    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=N_MELS,
        num_spectrogram_bins=num_bins,
        sample_rate=SR,
        lower_edge_hertz=80.0,
        upper_edge_hertz=7600.0)
    
    mel = tf.tensordot(mag, mel_matrix, 1)
    
    # 转换为对数尺度
    log_mel = tf.math.log(mel + 1e-6)
    
    return log_mel

# ---------- 修改数据集映射函数 ----------
def map_fn(noisy_path, clean_path, label):
    noisy_logmel = extract_log_mel_spectrogram(read_wave(noisy_path))
    clean_logmel = extract_log_mel_spectrogram(read_wave(clean_path))
    label = tf.cast(label, tf.int32)
    return noisy_logmel, clean_logmel, label

def map_fn_test(noisy_path, clean_path, label):
    """测试模式映射函数，包含干净音频用于对比"""
    noisy_logmel = extract_log_mel_spectrogram(read_wave(noisy_path))
    clean_logmel = extract_log_mel_spectrogram(read_wave(clean_path)) if clean_path else None
    label = tf.cast(label, tf.int32)
    if clean_path:
        return noisy_logmel, clean_logmel, label
    else:
        return noisy_logmel, label

def build_dataset(paths_labels, shuffle=True):
    noisy, clean, labels = zip(*paths_labels)
    ds = tf.data.Dataset.from_tensor_slices((list(noisy), list(clean), list(labels)))
    ds = ds.map(map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle: ds = ds.shuffle(1000)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

def build_test_dataset(noisy_paths, clean_paths, labels):
    """构建测试数据集，支持干净音频对比"""
    if clean_paths[0] is not None:
        ds = tf.data.Dataset.from_tensor_slices((list(noisy_paths), list(clean_paths), list(labels)))
        ds = ds.map(lambda n, c, l: map_fn_test(n, c, l), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = tf.data.Dataset.from_tensor_slices((list(noisy_paths), list(labels)))
        ds = ds.map(lambda n, l: map_fn_test(n, None, l), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

# ---------- 扫描 GSCD 目录 ----------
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

def scan_test_gscd(data_dir, include_clean=False):
    """扫描测试数据集，支持多个关键词和干净音频对比"""
    pairs = []
    
    # 获取所有关键词目录
    noisy_base_dir = os.path.join(data_dir, 'noisy')
    clean_base_dir = os.path.join(data_dir, 'clean') if include_clean else None
    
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
        clean_dir = os.path.join(clean_base_dir, keyword) if clean_base_dir and os.path.exists(clean_base_dir) else None
        
        if not os.path.isdir(noisy_dir):
            print(f"[WARN] Missing test directory for {keyword}: {noisy_dir}")
            continue

        # 获取所有测试音频文件
        noisy_files = [os.path.join(noisy_dir, f) 
                      for f in os.listdir(noisy_dir) if f.lower().endswith('.wav')]
        
        # 匹配干净音频（如果存在）
        clean_files_map = {}
        if clean_dir and os.path.isdir(clean_dir):
            clean_files_map = {os.path.splitext(f)[0]: os.path.join(clean_dir, f)
                             for f in os.listdir(clean_dir) if f.lower().endswith('.wav')}
        
        label = keyword_to_label[keyword]
        for noisy_path in noisy_files:
            base_name = os.path.splitext(os.path.basename(noisy_path))[0].split('+')[0]
            clean_path = clean_files_map.get(base_name, None)
            pairs.append((noisy_path, clean_path, label))
        
        print(f"[INFO] {keyword}: found {len(noisy_files)} test files, {len([p for p in pairs if p[1] is not None])} with clean references")
    
    print(f"[INFO] Total test files: {len(pairs)}")
    print(f"[INFO] Test label mapping: {keyword_to_label}")
    return pairs, keyword_to_label

# ---------- 改进的模型 ----------
class AttentionLayer(Layer):
    """注意力机制层，帮助模型关注重要特征"""
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], input_shape[-1]),
                                initializer='glorot_uniform',
                                trainable=True,
                                name='attention_weights')
        self.b = self.add_weight(shape=(input_shape[-1],),
                                initializer='zeros',
                                trainable=True,
                                name='attention_bias')
        
    def call(self, x):
        # 计算注意力分数
        e = tf.tanh(tf.matmul(x, self.W) + self.b)
        a = tf.nn.softmax(e, axis=1)
        # 应用注意力权重
        output = x * a
        return output

class ImprovedDenoiser(Model):
    def __init__(self):
        super().__init__()
        # 调整输入维度为 N_MELS
        self.c1 = Conv1D(32, 3, padding='same', activation='relu')
        self.c2 = Conv1D(64, 3, padding='same', activation='relu')
        self.attention = AttentionLayer()
        self.gru = GRU(64, return_sequences=True)
        self.c3 = Conv1D(32, 3, padding='same', activation='relu')
        # 输出维度改为 N_MELS
        self.output_layer = Conv1D(N_MELS, 1, padding='same', activation='linear')
    
    def call(self, x):
        x = self.c1(x)
        x = self.c2(x)
        x = self.attention(x)
        x = self.gru(x)
        x = self.c3(x)
        return self.output_layer(x)
    
    def count_params(self):
        """计算Denoiser的总参数数量"""
        total = 0
        for layer in self.layers:
            if hasattr(layer, 'count_params'):
                total += layer.count_params()
        return total

class BinaryKWSclassifier(Model):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # 输入维度改为 N_MELS: (batch, time, n_mels) -> (batch, time, n_mels, 1)
        self.reshape = Reshape((-1, N_MELS, 1))
        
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
        self.den = ImprovedDenoiser()
        self.kws = BinaryKWSclassifier()
        
    def call(self, x):
        clean = self.den(x)
        pred = self.kws(clean)
        return pred, clean

# ---------- 改进的测试函数 ----------
# def test_model(test_data_dir, weights_path, include_clean=True):
#     """在测试数据集上评估模型性能，支持多分类和原始音频对比"""
#     # 1. 扫描测试数据集
#     test_pairs, label_mapping = scan_test_gscd(test_data_dir, include_clean=include_clean)
    
#     # 反转标签映射，用于显示
#     idx_to_keyword = {v: k for k, v in label_mapping.items()}
#     class_names = [idx_to_keyword[i] for i in range(len(idx_to_keyword))]
    
#     # 构建测试数据集
#     if include_clean:
#         test_ds = build_test_dataset([p[0] for p in test_pairs], 
#                                    [p[1] for p in test_pairs], 
#                                    [p[2] for p in test_pairs])
#     else:
#         test_ds = build_test_dataset([p[0] for p in test_pairs], 
#                                    [None] * len(test_pairs), 
#                                    [p[2] for p in test_pairs])
    
#     # 2. 创建并加载模型
#     model = BinaryJointModel()
    
#     # 创建虚拟输入以构建模型
#     if include_clean:
#         for noisy_logmel, clean_logmel, _ in test_ds.take(1):
#             _ = model(noisy_logmel, training=False)
#             break
#     else:
#         for noisy_logmel, _ in test_ds.take(1):
#             _ = model(noisy_logmel, training=False)
#             break
    
#     # 加载权重
#     model.load_weights(weights_path)
#     print(f"Loaded weights from {weights_path}")
    
#     # 3. 评估模型
#     test_acc = tf.metrics.SparseCategoricalAccuracy()
#     all_preds = []
#     all_labels = []
    
#     # 创建频谱可视化目录
#     spec_output_dir = os.path.join(TEST_RESULTS, 'spectrogram_comparisons')
#     os.makedirs(spec_output_dir, exist_ok=True)
    
#     # 选择几个样本进行频谱可视化
#     sample_count = 0
#     max_samples_to_plot = 10
    
#     for batch_idx, batch_data in enumerate(test_ds):
#         if include_clean:
#             noisy_logmel, clean_logmel, labels = batch_data
#         else:
#             noisy_logmel, labels = batch_data
#             clean_logmel = None
            
#         pred, enhanced_logmel = model(noisy_logmel, training=False)
#         test_acc.update_state(labels, pred)
        
#         # 收集预测和标签用于详细分析
#         all_preds.extend(tf.argmax(pred, axis=1).numpy())
#         all_labels.extend(labels.numpy())
        
#         # 保存频谱对比图
#         if sample_count < max_samples_to_plot:
#             batch_size = noisy_logmel.shape[0]
#             for i in range(min(batch_size, max_samples_to_plot - sample_count)):
#                 # 获取单个样本
#                 noisy_spec = noisy_logmel[i].numpy()
#                 enhanced_spec = enhanced_logmel[i].numpy()
#                 true_label = labels[i].numpy()
#                 keyword = class_names[true_label]
                
#                 # 如果有干净音频参考，进行对比
#                 if include_clean and clean_logmel is not None:
#                     clean_spec = clean_logmel[i].numpy()
#                 else:
#                     clean_spec = None
                
#                 # 绘制频谱对比图
#                 plot_spectrogram_comparison_improved(noisy_spec, enhanced_spec, clean_spec, 
#                                                    keyword, sample_count, spec_output_dir)
#                 sample_count += 1
    
#     accuracy = test_acc.result().numpy()
#     print(f"Test Accuracy: {accuracy:.4f}")
    
#     # 4. 绘制混淆矩阵
#     cm = confusion_matrix(all_labels, all_preds)
#     plt.figure(figsize=(10, 8))
#     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
#                 xticklabels=class_names, 
#                 yticklabels=class_names)
#     plt.xlabel('Predicted')
#     plt.ylabel('True')
#     plt.title(f'Confusion Matrix (Accuracy: {accuracy:.4f})')
#     plt.xticks(rotation=45)
#     plt.yticks(rotation=0)
#     plt.tight_layout()
#     plt.savefig(os.path.join(TEST_RESULTS, 'confusion_matrix.png'))
#     plt.show()
    
#     # 5. 生成分类报告
#     report = classification_report(all_labels, all_preds, 
#                                   target_names=class_names)
#     print("Classification Report:")
#     print(report)
    
#     # 6. 保存结果
#     with open(os.path.join(TEST_RESULTS, 'test_results.txt'), 'w') as f:
#         f.write(f"Test Accuracy: {accuracy:.4f}\n\n")
#         f.write("Label Mapping:\n")
#         for keyword, idx in label_mapping.items():
#             f.write(f"  {keyword}: {idx}\n")
#         f.write("\nClassification Report:\n")
#         f.write(report)
#         f.write("\n\nConfusion Matrix:\n")
#         f.write(str(cm))
    
#     return accuracy, all_preds, all_labels

# ---------- 改进的测试函数 ----------
def test_model(test_data_dir, weights_path, include_clean=True):
    """在测试数据集上评估模型性能，支持多分类和原始音频对比"""
    # 1. 扫描测试数据集
    test_pairs, label_mapping = scan_test_gscd(test_data_dir, include_clean=include_clean)
    
    # 反转标签映射，用于显示
    idx_to_keyword = {v: k for k, v in label_mapping.items()}
    class_names = [idx_to_keyword[i] for i in range(len(idx_to_keyword))]
    
    # 构建测试数据集
    if include_clean:
        test_ds = build_test_dataset([p[0] for p in test_pairs], 
                                   [p[1] for p in test_pairs], 
                                   [p[2] for p in test_pairs])
    else:
        test_ds = build_test_dataset([p[0] for p in test_pairs], 
                                   [None] * len(test_pairs), 
                                   [p[2] for p in test_pairs])
    
    # 2. 创建并加载模型
    model = BinaryJointModel()
    
    # 创建虚拟输入以构建模型
    if include_clean:
        for noisy_logmel, clean_logmel, _ in test_ds.take(1):
            _ = model(noisy_logmel, training=False)
            break
    else:
        for noisy_logmel, _ in test_ds.take(1):
            _ = model(noisy_logmel, training=False)
            break
    
    # 3. 计算模型参数和存储空间
    def count_total_params(model):
        """计算模型总参数数量"""
        total_params = 0
        for layer in model.layers:
            if hasattr(layer, 'count_params'):
                total_params += layer.count_params()
            elif hasattr(layer, 'layers'):  # 对于嵌套模型
                for sub_layer in layer.layers:
                    if hasattr(sub_layer, 'count_params'):
                        total_params += sub_layer.count_params()
        return total_params
    
    def calculate_model_size(model):
        """计算模型存储空间（假设float32精度）"""
        total_params = count_total_params(model)
        # 每个float32参数占用4字节
        size_bytes = total_params * 4
        # 转换为更友好的单位
        if size_bytes >= 1024 ** 3:  # GB
            return f"{size_bytes / (1024 ** 3):.2f} GB"
        elif size_bytes >= 1024 ** 2:  # MB
            return f"{size_bytes / (1024 ** 2):.2f} MB"
        elif size_bytes >= 1024:  # KB
            return f"{size_bytes / 1024:.2f} KB"
        else:
            return f"{size_bytes} bytes"
    
    def calculate_flops(model, input_shape=(1, 100, N_MELS)):
        """估算模型FLOPs（浮点运算次数）"""
        try:
            # 使用tf.profiler估算FLOPs
            @tf.function
            def model_call(x):
                return model(x, training=False)
            
            # 创建输入张量
            x = tf.random.normal(input_shape)
            
            # 计算FLOPs
            flops = tf.profiler.profile(
                tf.profiler.ProfilerOptions(),
                run_meta=tf.compat.v1.RunMetadata(),
                cmd='op',
                options=tf.profiler.ProfileOptionBuilder.float_operation()
            )
            
            if flops is not None:
                return flops.total_float_ops
            else:
                return "无法计算"
                
        except Exception as e:
            print(f"FLOPs计算失败: {e}")
            # 备用方法：基于参数数量估算
            total_params = count_total_params(model)
            # 粗略估算：每个参数约2-4次浮点运算
            estimated_flops = total_params * 3
            return f"约 {estimated_flops:,} (基于参数数量估算)"
    
    # 计算统计信息
    total_params = count_total_params(model)
    model_size = calculate_model_size(model)
    total_flops = calculate_flops(model)
    
    print("=" * 60)
    print("模型统计信息:")
    print("=" * 60)
    print(f"总参数数量: {total_params:,}")
    print(f"参数存储空间: {model_size}")
    print(f"总计算量 (FLOPs): {total_flops}")
    
    # 详细分层统计
    print("\n分层参数统计:")
    print("-" * 40)
    
    denoiser_params = model.den.count_params()
    kws_params = model.kws.count_params()
    total_calculated = denoiser_params + kws_params
    
    print(f"Denoiser 参数: {denoiser_params:,}")
    print(f"KWS Classifier 参数: {kws_params:,}")
    print(f"总计 (分层求和): {total_calculated:,}")
    print(f"总计 (模型遍历): {total_params:,}")
    
    # 验证一致性
    if total_params == total_calculated:
        print("✓ 参数统计一致")
    else:
        print("⚠ 参数统计存在差异")
    
    print("=" * 60)
    
    # 4. 加载权重
    model.load_weights(weights_path)
    print(f"Loaded weights from {weights_path}")
    
    # 5. 评估模型
    test_acc = tf.metrics.SparseCategoricalAccuracy()
    all_preds = []
    all_labels = []
    
    # 创建频谱可视化目录
    spec_output_dir = os.path.join(TEST_RESULTS, 'spectrogram_comparisons')
    os.makedirs(spec_output_dir, exist_ok=True)
    
    # 选择几个样本进行频谱可视化
    sample_count = 0
    max_samples_to_plot = 10
    
    for batch_idx, batch_data in enumerate(test_ds):
        if include_clean:
            noisy_logmel, clean_logmel, labels = batch_data
        else:
            noisy_logmel, labels = batch_data
            clean_logmel = None
            
        pred, enhanced_logmel = model(noisy_logmel, training=False)
        test_acc.update_state(labels, pred)
        
        # 收集预测和标签用于详细分析
        all_preds.extend(tf.argmax(pred, axis=1).numpy())
        all_labels.extend(labels.numpy())
        
        # 保存频谱对比图
        if sample_count < max_samples_to_plot:
            batch_size = noisy_logmel.shape[0]
            for i in range(min(batch_size, max_samples_to_plot - sample_count)):
                # 获取单个样本
                noisy_spec = noisy_logmel[i].numpy()
                enhanced_spec = enhanced_logmel[i].numpy()
                true_label = labels[i].numpy()
                keyword = class_names[true_label]
                
                # 如果有干净音频参考，进行对比
                if include_clean and clean_logmel is not None:
                    clean_spec = clean_logmel[i].numpy()
                else:
                    clean_spec = None
                
                # 绘制频谱对比图
                plot_spectrogram_comparison_improved(noisy_spec, enhanced_spec, clean_spec, 
                                                   keyword, sample_count, spec_output_dir)
                sample_count += 1
    
    accuracy = test_acc.result().numpy()
    print(f"Test Accuracy: {accuracy:.4f}")
    
    # 6. 绘制混淆矩阵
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
    
    # 7. 生成分类报告
    report = classification_report(all_labels, all_preds, 
                                  target_names=class_names)
    print("Classification Report:")
    print(report)
    
    # 8. 保存结果（包含模型统计信息）
    with open(os.path.join(TEST_RESULTS, 'test_results.txt'), 'w') as f:
        f.write(f"Test Accuracy: {accuracy:.4f}\n\n")
        f.write("模型统计信息:\n")
        f.write(f"  总参数数量: {total_params:,}\n")
        f.write(f"  参数存储空间: {model_size}\n")
        f.write(f"  总计算量 (FLOPs): {total_flops}\n")
        f.write(f"  Denoiser 参数: {denoiser_params:,}\n")
        f.write(f"  KWS Classifier 参数: {kws_params:,}\n\n")
        
        f.write("Label Mapping:\n")
        for keyword, idx in label_mapping.items():
            f.write(f"  {keyword}: {idx}\n")
        f.write("\nClassification Report:\n")
        f.write(report)
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(cm))
    
    return accuracy, all_preds, all_labels


def plot_spectrogram_comparison_improved(noisy_spec, enhanced_spec, clean_spec, keyword, sample_idx, output_dir):
    """绘制改进的对数梅尔频谱对比图，包含原始干净音频对比"""
    
    # 确定子图数量
    if clean_spec is not None:
        n_rows, n_cols = 2, 3
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 12))
    else:
        n_rows, n_cols = 2, 2
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 10))
    
    # 确保频谱是2D的
    def prepare_spec(spec):
        if len(spec.shape) == 1:
            return spec.reshape(-1, N_MELS).T
        elif spec.shape[0] != N_MELS:
            return spec.T
        return spec
    
    noisy_spec = prepare_spec(noisy_spec)
    enhanced_spec = prepare_spec(enhanced_spec)
    if clean_spec is not None:
        clean_spec = prepare_spec(clean_spec)
    
    # 绘制带噪频谱
    im1 = axes[0, 0].imshow(noisy_spec, aspect='auto', origin='lower', 
                           extent=[0, noisy_spec.shape[1], 0, N_MELS])
    axes[0, 0].set_title(f'Noisy Log-Mel Spectrogram\n(Keyword: {keyword})')
    axes[0, 0].set_xlabel('Time Frames')
    axes[0, 0].set_ylabel('Mel Frequency Bins')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # 绘制降噪后频谱
    im2 = axes[0, 1].imshow(enhanced_spec, aspect='auto', origin='lower', 
                           extent=[0, enhanced_spec.shape[1], 0, N_MELS])
    axes[0, 1].set_title(f'Denoised Log-Mel Spectrogram\n(Keyword: {keyword})')
    axes[0, 1].set_xlabel('Time Frames')
    axes[0, 1].set_ylabel('Mel Frequency Bins')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # 绘制原始干净频谱（如果有）
    if clean_spec is not None:
        im3 = axes[0, 2].imshow(clean_spec, aspect='auto', origin='lower', 
                               extent=[0, clean_spec.shape[1], 0, N_MELS])
        axes[0, 2].set_title(f'Original Clean Spectrogram\n(Keyword: {keyword})')
        axes[0, 2].set_xlabel('Time Frames')
        axes[0, 2].set_ylabel('Mel Frequency Bins')
        plt.colorbar(im3, ax=axes[0, 2])
        
        # 计算与原始频谱的差异
        diff_to_clean = enhanced_spec - clean_spec
        im4 = axes[1, 0].imshow(diff_to_clean, aspect='auto', origin='lower', 
                               extent=[0, diff_to_clean.shape[1], 0, N_MELS], 
                               cmap='RdBu_r', vmin=-2, vmax=2)
        axes[1, 0].set_title(f'Difference (Denoised - Clean)\n(Keyword: {keyword})')
        axes[1, 0].set_xlabel('Time Frames')
        axes[1, 0].set_ylabel('Mel Frequency Bins')
        plt.colorbar(im4, ax=axes[1, 0])
        
        col_idx = 1
    else:
        # 计算与带噪频谱的差异
        diff_to_noisy = enhanced_spec - noisy_spec
        im3 = axes[1, 0].imshow(diff_to_noisy, aspect='auto', origin='lower', 
                               extent=[0, diff_to_noisy.shape[1], 0, N_MELS], 
                               cmap='RdBu_r', vmin=-2, vmax=2)
        axes[1, 0].set_title(f'Difference (Denoised - Noisy)\n(Keyword: {keyword})')
        axes[1, 0].set_xlabel('Time Frames')
        axes[1, 0].set_ylabel('Mel Frequency Bins')
        plt.colorbar(im3, ax=axes[1, 0])
        col_idx = 1
    
    # 绘制频谱切片对比
    mid_freq = N_MELS // 2
    time_frames = np.arange(noisy_spec.shape[1])
    
    axes[1, col_idx].plot(time_frames, noisy_spec[mid_freq, :], 'r-', alpha=0.7, label='Noisy')
    axes[1, col_idx].plot(time_frames, enhanced_spec[mid_freq, :], 'b-', alpha=0.7, label='Denoised')
    if clean_spec is not None:
        axes[1, col_idx].plot(time_frames, clean_spec[mid_freq, :], 'g-', alpha=0.7, label='Original Clean')
    axes[1, col_idx].set_title(f'Frequency Slice Comparison\n(Mel Bin {mid_freq}, Keyword: {keyword})')
    axes[1, col_idx].set_xlabel('Time Frames')
    axes[1, col_idx].set_ylabel('Log-Mel Value')
    axes[1, col_idx].legend()
    axes[1, col_idx].grid(True, alpha=0.3)
    
    # 绘制频谱分布直方图
    if clean_spec is not None:
        axes[1, 2].hist(noisy_spec.flatten(), bins=50, alpha=0.5, label='Noisy', color='red')
        axes[1, 2].hist(enhanced_spec.flatten(), bins=50, alpha=0.5, label='Denoised', color='blue')
        axes[1, 2].hist(clean_spec.flatten(), bins=50, alpha=0.5, label='Clean', color='green')
        axes[1, 2].set_title('Spectrogram Value Distribution')
        axes[1, 2].set_xlabel('Log-Mel Value')
        axes[1, 2].set_ylabel('Frequency')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    clean_suffix = "_with_clean" if clean_spec is not None else ""
    filename = f'spectrogram_comparison_{keyword}_sample{sample_idx+1:02d}{clean_suffix}.png'
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  频谱对比图已保存: {filename}")

# ---------- 改进的训练函数 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='./datasets/GSCD_10dB/train', help='train folder containing clean/ and noisy/')
    parser.add_argument('--test_dir', default='./datasets/GSCD_10dB/test', help='test folder containing noisy/ with keyword subdirectories')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--mode', choices=['train', 'test'], default='train', 
                       help='mode: train or test')
    parser.add_argument('--weights', default=f'./{CKPT}/best.weights.h5', help='path to model weights for testing or continuing training')
    parser.add_argument('--continue_training', action='store_true', help='continue training from existing weights')
    parser.add_argument('--include_clean', action='store_true', help='include clean audio references in testing for comparison')
    args = parser.parse_args()

    if args.mode == 'train':
        if not args.data_dir:
            parser.error("--data_dir is required for training")
        
        # 1. 扫描数据集
        pairs, label_mapping = scan_gscd(args.data_dir)
        print(f"Training with {len(label_mapping)} keywords: {list(label_mapping.keys())}")
        
        train_pl, val_pl = train_test_split(pairs, test_size=0.2, random_state=42)
        train_ds = build_dataset(train_pl)
        val_ds = build_dataset(val_pl, shuffle=False)
        
        # 2. 创建模型
        model = BinaryJointModel()
        
        # 检查是否需要继续训练
        if args.continue_training and os.path.exists(args.weights):
            print(f"Continuing training from weights: {args.weights}")
            model.load_weights(args.weights)
        else:
            print("Starting training from scratch")
        
        # 3. 定义损失函数
        mse_loss = tf.keras.losses.MeanSquaredError()
        ce_loss = tf.keras.losses.SparseCategoricalCrossentropy()
        multi_scale_loss = MultiScaleSpectralLoss()
        perceptual_loss = PerceptualLoss()
        
        # 4. 优化器
        optimizer = tf.keras.optimizers.Adam(1e-3)
        
        # 5. 训练循环
        best_val_acc = 0.0
        
        for epoch in range(args.epochs):
            print(f"\nEpoch {epoch+1}/{args.epochs}")
            
            # 训练步骤
            epoch_loss = tf.keras.metrics.Mean()
            epoch_acc = tf.keras.metrics.SparseCategoricalAccuracy()
            
            for step, (noisy_logmel, clean_logmel, labels) in enumerate(train_ds):
                with tf.GradientTape() as tape:
                    # 前向传播
                    pred, enhanced_logmel = model(noisy_logmel, training=True)
                    
                    # 计算多任务损失
                    ce_loss_value = ce_loss(labels, pred)
                    mse_loss_value = mse_loss(clean_logmel, enhanced_logmel)
                    multi_scale_loss_value = multi_scale_loss(clean_logmel, enhanced_logmel)
                    perceptual_loss_value = perceptual_loss(clean_logmel, enhanced_logmel)
                    
                    # 组合损失
                    total_loss = (ce_loss_value * ALPHA + 
                                mse_loss_value * (1 - ALPHA) + 
                                multi_scale_loss_value * BETA +
                                perceptual_loss_value * GAMMA)
                
                # 反向传播
                grads = tape.gradient(total_loss, model.trainable_variables)
                optimizer.apply_gradients(zip(grads, model.trainable_variables))
                
                # 更新指标
                epoch_loss.update_state(total_loss)
                epoch_acc.update_state(labels, pred)
                
                if step % 50 == 0:
                    print(f"  Step {step}, Loss: {epoch_loss.result():.4f}, Acc: {epoch_acc.result():.4f}")
            
            # 验证步骤
            val_acc = tf.keras.metrics.SparseCategoricalAccuracy()
            val_loss = tf.keras.metrics.Mean()
            
            for noisy_logmel, clean_logmel, labels in val_ds:
                pred, enhanced_logmel = model(noisy_logmel, training=False)
                
                # 计算验证损失
                ce_val = ce_loss(labels, pred)
                mse_val = mse_loss(clean_logmel, enhanced_logmel)
                multi_scale_val = multi_scale_loss(clean_logmel, enhanced_logmel)
                perceptual_val = perceptual_loss(clean_logmel, enhanced_logmel)
                
                total_val_loss = (ce_val * ALPHA + 
                                mse_val * (1 - ALPHA) + 
                                multi_scale_val * BETA +
                                perceptual_val * GAMMA)
                
                val_loss.update_state(total_val_loss)
                val_acc.update_state(labels, pred)
            
            print(f"Epoch {epoch+1} Summary:")
            print(f"  Train Loss: {epoch_loss.result():.4f}, Train Acc: {epoch_acc.result():.4f}")
            print(f"  Val Loss: {val_loss.result():.4f}, Val Acc: {val_acc.result():.4f}")
            
            # 保存最佳模型
            if val_acc.result() > best_val_acc:
                best_val_acc = val_acc.result()
                model.save_weights(f'./{CKPT}/best.weights.h5')
                print(f"  Saved new best model with val_acc: {best_val_acc:.4f}")
            
            # 每10个epoch保存一次
            if (epoch + 1) % 10 == 0:
                model.save_weights(f'./{CKPT}/epoch_{epoch+1:03d}.weights.h5')
        
        # 保存最终模型
        model.save_weights(f'./{CKPT}/final.weights.h5')
        print(f"Training completed. Final model saved to ./{CKPT}/final.weights.h5")
        
        # 打印模型参数统计
        print(f"\nModel Parameter Statistics:")
        print(f"  Denoiser parameters: {model.den.count_params():,}")
        print(f"  KWS Classifier parameters: {model.kws.count_params():,}")
        print(f"  Total parameters: {model.den.count_params() + model.kws.count_params():,}")
        
    elif args.mode == 'test':
        if not args.test_dir:
            parser.error("--test_dir is required for testing")
        if not os.path.exists(args.weights):
            parser.error(f"Weights file not found: {args.weights}")
        
        print(f"Testing model with weights: {args.weights}")
        accuracy, preds, labels = test_model(args.test_dir, args.weights, args.include_clean)
        print(f"Test completed with accuracy: {accuracy:.4f}")

if __name__ == '__main__':
    main()