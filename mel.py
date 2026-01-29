#!/usr/bin/env python3
"""
GSCD 目录结构适配版
CNN+LSTM 去噪 Log-Mel Spectrogram + 二值化CNN 关键词识别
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
EPOCHS = 100
ALPHA = 0.2       # MSE vs CE 权重

# 关键词列表 - 使用你的实际关键词
CLASS_NAMES = ['left', 'right', 'up', 'down', 'yes', 'no', 'stop', 'go', 'on', 'off']

# 修改保存路径
CKPT = f'logmel_SE4+KWS_{NUM_CLASSES}item_0dB_weights_binaryNN'
LOGS = f'logmel_SE4+KWS_{NUM_CLASSES}item_0dB_logs'
TEST_RESULTS = f'logmel_SE4+KWS_{NUM_CLASSES}item_0dB_test_results'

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

def map_fn_test(noisy_path, label):
    noisy_logmel = extract_log_mel_spectrogram(read_wave(noisy_path))
    label = tf.cast(label, tf.int32)
    return noisy_logmel, label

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
        # 调整输入维度为 N_MELS
        self.c1 = Conv1D(16, 3, padding='same', activation='relu')
        self.gru = GRU(16, return_sequences=True)
        # 输出维度改为 N_MELS
        self.output_layer = Conv1D(N_MELS, 1, padding='same', activation='linear')
    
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
        self.den = Denoiser()
        self.kws = BinaryKWSclassifier()
        
    def call(self, x):
        clean = self.den(x)
        pred = self.kws(clean)
        return pred, clean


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
    for noisy_logmel, _ in test_ds.take(1):
        _ = model(noisy_logmel, training=False)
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
                try:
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
                try:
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
    
    # 继续原有的测试流程
    # 加载权重
    model.load_weights(weights_path)
    print(f"Loaded weights from {weights_path}")
    
    # 3. 评估模型
    test_acc = tf.metrics.SparseCategoricalAccuracy()
    all_preds = []
    all_labels = []
    
    # 创建频谱可视化目录
    spec_output_dir = os.path.join(TEST_RESULTS, 'spectrogram_comparisons')
    os.makedirs(spec_output_dir, exist_ok=True)
    
    # 选择几个样本进行频谱可视化
    sample_count = 0
    max_samples_to_plot = 10  # 最多保存5个样本的频谱图
    
    for batch_idx, (noisy_logmel, labels) in enumerate(test_ds):
        pred, enhanced_logmel = model(noisy_logmel, training=False)
        test_acc.update_state(labels, pred)
        
        # 收集预测和标签用于详细分析
        all_preds.extend(tf.argmax(pred, axis=1).numpy())
        all_labels.extend(labels.numpy())
        
        # 保存频谱对比图（只对前几个batch的每个样本保存）
        if sample_count < max_samples_to_plot:
            batch_size = noisy_logmel.shape[0]
            for i in range(min(batch_size, max_samples_to_plot - sample_count)):
                # 获取单个样本
                noisy_spec = noisy_logmel[i].numpy()
                enhanced_spec = enhanced_logmel[i].numpy()
                true_label = labels[i].numpy()
                keyword = class_names[true_label]
                
                # 绘制频谱对比图
                plot_spectrogram_comparison(noisy_spec, enhanced_spec, keyword, 
                                          sample_count, spec_output_dir)
                sample_count += 1
    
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
        f.write(f"\n频谱对比图保存到: {spec_output_dir}\n")
    
    return accuracy, all_preds, all_labels

def plot_spectrogram_comparison(noisy_spec, enhanced_spec, keyword, sample_idx, output_dir):
    """绘制对数梅尔频谱对比图"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 确保频谱是2D的
    if len(noisy_spec.shape) == 1:
        noisy_spec = noisy_spec.reshape(-1, N_MELS).T
    elif noisy_spec.shape[0] != N_MELS:
        noisy_spec = noisy_spec.T
    
    if len(enhanced_spec.shape) == 1:
        enhanced_spec = enhanced_spec.reshape(-1, N_MELS).T
    elif enhanced_spec.shape[0] != N_MELS:
        enhanced_spec = enhanced_spec.T
    
    # 计算差异
    difference = enhanced_spec - noisy_spec
    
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
    
    # 绘制差异图
    im3 = axes[1, 0].imshow(difference, aspect='auto', origin='lower', 
                           extent=[0, difference.shape[1], 0, N_MELS], 
                           cmap='RdBu_r', vmin=-2, vmax=2)
    axes[1, 0].set_title(f'Difference (Denoised - Noisy)\n(Keyword: {keyword})')
    axes[1, 0].set_xlabel('Time Frames')
    axes[1, 0].set_ylabel('Mel Frequency Bins')
    plt.colorbar(im3, ax=axes[1, 0])
    
    # 绘制频谱切片对比（选择中间频率）
    mid_freq = N_MELS // 2
    time_frames = np.arange(noisy_spec.shape[1])
    
    axes[1, 1].plot(time_frames, noisy_spec[mid_freq, :], 'r-', alpha=0.7, label='Noisy')
    axes[1, 1].plot(time_frames, enhanced_spec[mid_freq, :], 'b-', alpha=0.7, label='Denoised')
    axes[1, 1].set_title(f'Frequency Slice Comparison\n(Mel Bin {mid_freq}, Keyword: {keyword})')
    axes[1, 1].set_xlabel('Time Frames')
    axes[1, 1].set_ylabel('Log-Mel Value')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    filename = f'spectrogram_comparison_{keyword}_sample{sample_idx+1:02d}.png'
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  频谱对比图已保存: {filename}")

# ---------- 训练 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='./datasets/train_10item_0dB', help='train folder containing clean/ and noisy/')
    parser.add_argument('--test_dir', default='./datasets/test_10item_0dB', help='test folder containing noisy/ with left/ and right/ subdirectories')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--mode', choices=['train', 'test'], default='train', 
                       help='mode: train or test')
    parser.add_argument('--weights', default=f'./{CKPT}/final.weights.h5', help='path to model weights for testing')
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
        opt = tf.keras.optimizers.Adam(1e-4, clipvalue=0.5)
        
        train_acc = tf.metrics.SparseCategoricalAccuracy()
        val_acc = tf.metrics.SparseCategoricalAccuracy()
        writer = tf.summary.create_file_writer(LOGS)

        @tf.function
        def train_step(n_logmel, c_logmel, lab):
            with tf.GradientTape() as tape:
                pred, denoi = model(n_logmel, training=True)
                mse = loss_mse(c_logmel, denoi)
                ce = loss_ce(lab, pred)
                loss = ALPHA * mse + (1 - ALPHA) * ce
            grads = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            train_acc.update_state(lab, pred)
            return loss

        @tf.function
        def val_step(n_logmel, c_logmel, lab):
            pred, denoi = model(n_logmel, training=False)
            mse = loss_mse(c_logmel, denoi)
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
            for n_logmel, c_logmel, lab in train_ds:
                loss = train_step(n_logmel, c_logmel, lab)
                train_loss += loss
                train_count += 1
            
            val_loss = 0
            val_count = 0
            for n_logmel, c_logmel, lab in val_ds:
                loss = val_step(n_logmel, c_logmel, lab)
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