#!/usr/bin/env python3
"""
GSCD 目录结构适配版 - 分离训练版本
CNN+LSTM 去噪 MFCC + 二值化CNN 关键词识别
支持分别训练降噪网络和KWS分类器，更适合终端部署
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
NUM_CLASSES = 10
BATCH = 32
EPOCHS = 100
ALPHA = 0.5

# 训练模式
TRAIN_MODE = 'separate'  # 'joint' 或 'separate'

# 关键词列表
CLASS_NAMES = ['left', 'right', 'up', 'down', 'yes', 'no', 'stop', 'go', 'on', 'off']

# 修改保存路径
DENOISER_CKPT = f'sep_module/denoiser_mfcc_{NUM_CLASSES}item_0dB_weights'
KWS_CKPT = f'sep_module/kws_mfcc_{NUM_CLASSES}item_clean_weights'
JOINT_CKPT = f'sep_module/joint_mfcc_{NUM_CLASSES}item_0dB_weights'
LOGS = f'sep_module/separate_training_mfcc_logs'
TEST_RESULTS = f'sep_module/separate_test_mfcc_results'

os.makedirs(DENOISER_CKPT, exist_ok=True)
os.makedirs(KWS_CKPT, exist_ok=True)
os.makedirs(JOINT_CKPT, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)
os.makedirs(TEST_RESULTS, exist_ok=True)

# ---------- reproducibility ----------
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# ---------- 二值化函数 ----------
def binarize(x):
    """二值化函数，使用直通估计器(STE)技巧"""
    binary_w = tf.sign(x)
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
        binary_kernel = binarize(self.kernel)
        outputs = tf.nn.conv2d(
            inputs,
            binary_kernel,
            strides=[1, self.strides[0], self.strides[1], 1],
            padding=self.padding.upper()
        )
        outputs = tf.nn.bias_add(outputs, self.bias)
        return outputs
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'strides': self.strides,
            'padding': self.padding
        })
        return config
    
    def count_params(self):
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
        binary_kernel = binarize(self.kernel)
        outputs = tf.matmul(inputs, binary_kernel)
        outputs = tf.nn.bias_add(outputs, self.bias)
        return outputs
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'units': self.units
        })
        return config
    
    def count_params(self):
        kernel_params = np.prod(self.kernel.shape.as_list())
        bias_params = np.prod(self.bias.shape.as_list())
        return kernel_params + bias_params

# ---------- 工具函数 ----------
def read_wave(path):
    audio = tf.io.read_file(path)
    audio, _ = tf.audio.decode_wav(audio, desired_channels=1)
    return tf.squeeze(audio, axis=-1)

def fix_len(audio, L=SR):
    audio = tf.squeeze(audio)
    audio_len = tf.shape(audio)[0]
    audio = tf.cond(audio_len > L,
                    lambda: audio[:L],
                    lambda: tf.pad(audio, [[0, L - audio_len]]))
    return audio

# ---------- 8位量化函数 ----------
def quantize_to_8bit(x, min_val=-100.0, max_val=100.0):
    """将MFCC特征量化为8位整数表示"""
    x_quantized = tf.clip_by_value(x, min_val, max_val)
    x_quantized = (x_quantized - min_val) / (max_val - min_val) * 255.0
    x_quantized = tf.cast(tf.round(x_quantized), tf.float32)
    x_quantized = (x_quantized / 255.0) * 2.0 - 1.0
    return x_quantized

# ---------- MFCC提取函数 ----------
def extract_mfcc(audio):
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
    
    # 添加8位量化
    mfcc_8bit = quantize_to_8bit(mfcc)
    return mfcc_8bit

# ---------- 数据集映射函数 ----------
def map_fn_denoiser(noisy_path, clean_path):
    """降噪网络专用映射函数"""
    noisy_mfcc = extract_mfcc(read_wave(noisy_path))
    clean_mfcc = extract_mfcc(read_wave(clean_path))
    return noisy_mfcc, clean_mfcc

def map_fn_kws(clean_path, label):
    """KWS分类器专用映射函数"""
    clean_mfcc = extract_mfcc(read_wave(clean_path))
    label = tf.cast(label, tf.int32)
    return clean_mfcc, label

def map_fn_joint(noisy_path, clean_path, label):
    """联合训练映射函数"""
    noisy_mfcc = extract_mfcc(read_wave(noisy_path))
    clean_mfcc = extract_mfcc(read_wave(clean_path))
    label = tf.cast(label, tf.int32)
    return noisy_mfcc, clean_mfcc, label

def build_denoiser_dataset(noisy_paths, clean_paths, shuffle=True):
    """构建降噪训练数据集"""
    ds = tf.data.Dataset.from_tensor_slices((list(noisy_paths), list(clean_paths)))
    ds = ds.map(map_fn_denoiser, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle: ds = ds.shuffle(1000)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

def build_kws_dataset(clean_paths, labels, shuffle=True):
    """构建KWS训练数据集"""
    ds = tf.data.Dataset.from_tensor_slices((list(clean_paths), list(labels)))
    ds = ds.map(map_fn_kws, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle: ds = ds.shuffle(1000)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

def build_joint_dataset(noisy_paths, clean_paths, labels, shuffle=True):
    """构建联合训练数据集"""
    ds = tf.data.Dataset.from_tensor_slices((list(noisy_paths), list(clean_paths), list(labels)))
    ds = ds.map(map_fn_joint, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle: ds = ds.shuffle(1000)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

# ---------- 扫描数据集函数 ----------
def scan_gscd(data_dir):
    """扫描训练数据集，支持多个关键词"""
    pairs = []
    
    clean_base_dir = './datasets/train_10item_clean/clean'
    noisy_base_dir = os.path.join(data_dir, 'noisy')
    
    if not os.path.exists(clean_base_dir) or not os.path.exists(noisy_base_dir):
        raise ValueError(f"Missing clean or noisy directory in {data_dir}")
    
    keywords = [d for d in os.listdir(clean_base_dir) 
                if os.path.isdir(os.path.join(clean_base_dir, d))]
    
    print(f"[INFO] Found keywords: {keywords}")
    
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

        clean_files = {os.path.splitext(f)[0]: os.path.join(clean_dir, f)
                       for f in os.listdir(clean_dir) if f.lower().endswith('.wav')}

        noisy_files = {}
        for f in os.listdir(noisy_dir):
            if f.lower().endswith('.wav'):
                base_name = f.split('+')[0]
                if base_name not in noisy_files:
                    noisy_files[base_name] = []
                noisy_files[base_name].append(os.path.join(noisy_dir, f))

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

def scan_clean_only(data_dir):
    """扫描只有干净音频的数据集"""
    clean_base_dir = os.path.join(data_dir, 'clean')
    
    if not os.path.exists(clean_base_dir):
        raise ValueError(f"Missing clean directory in {data_dir}")
    
    keywords = [d for d in os.listdir(clean_base_dir) 
                if os.path.isdir(os.path.join(clean_base_dir, d))]
    
    print(f"[INFO] Found clean keywords: {keywords}")
    
    keyword_to_label = {keyword: idx for idx, keyword in enumerate(keywords)}
    clean_files = []
    labels = []
    
    for keyword in keywords:
        clean_dir = os.path.join(clean_base_dir, keyword)
        if not os.path.isdir(clean_dir):
            continue
            
        files = [os.path.join(clean_dir, f) 
                for f in os.listdir(clean_dir) if f.lower().endswith('.wav')]
        clean_files.extend(files)
        labels.extend([keyword_to_label[keyword]] * len(files))
        
        print(f"[INFO] {keyword}: found {len(files)} clean files")
    
    print(f"[INFO] Total clean files: {len(clean_files)}")
    return clean_files, labels, keyword_to_label

def scan_test_gscd(data_dir):
    """扫描测试数据集"""
    pairs = []
    
    noisy_base_dir = os.path.join(data_dir, 'noisy')
    
    if not os.path.exists(noisy_base_dir):
        raise ValueError(f"Missing noisy directory in {data_dir}")
    
    keywords = [d for d in os.listdir(noisy_base_dir) 
                if os.path.isdir(os.path.join(noisy_base_dir, d))]
    
    print(f"[INFO] Found test keywords: {keywords}")
    
    keyword_to_label = {keyword: idx for idx, keyword in enumerate(keywords)}
    
    for keyword in keywords:
        noisy_dir = os.path.join(noisy_base_dir, keyword)
        
        if not os.path.isdir(noisy_dir):
            print(f"[WARN] Missing test directory for {keyword}: {noisy_dir}")
            continue

        noisy_files = [os.path.join(noisy_dir, f) 
                      for f in os.listdir(noisy_dir) if f.lower().endswith('.wav')]
        
        label = keyword_to_label[keyword]
        for noisy_path in noisy_files:
            pairs.append((noisy_path, label))
        
        print(f"[INFO] {keyword}: found {len(noisy_files)} test files")
    
    print(f"[INFO] Total test files: {len(pairs)}")
    return pairs, keyword_to_label

# ---------- 模型定义 ----------
class Denoiser(Model):
    def __init__(self):
        super().__init__()
        self.c1 = Conv1D(16, 3, padding='same', activation='relu')
        self.gru = GRU(16, return_sequences=True)
        self.output_layer = Conv1D(N_MFCC, 1, padding='same', activation='linear')
    
    def call(self, x):
        x = self.c1(x)
        x = self.gru(x)
        return self.output_layer(x)
    
    def count_params(self):
        total = 0
        for layer in self.layers:
            if hasattr(layer, 'count_params'):
                total += layer.count_params()
        return total

class BinaryKWSclassifier(Model):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.reshape = Reshape((-1, N_MFCC, 1))
        
        self.conv1 = BinaryConv2D(10, (8, 4), padding='same')
        self.bn1 = BatchNormalization(scale=False)
        self.relu1 = ReLU()
        
        self.dw_conv = DepthwiseConv2D((3, 3), use_bias=False, padding='same')
        self.bn2 = BatchNormalization(scale=False)
        self.relu2 = ReLU()
        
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

# ---------- 训练函数 ----------
def train_denoiser(data_dir, epochs=EPOCHS, continue_training=False):
    """单独训练降噪网络"""
    print("=== Training Denoiser ===")
    
    # 扫描数据
    pairs, _ = scan_gscd(data_dir)
    noisy_paths = [p[0] for p in pairs]
    clean_paths = [p[1] for p in pairs]
    
    train_noisy, val_noisy, train_clean, val_clean = train_test_split(
        noisy_paths, clean_paths, test_size=0.2, random_state=42)
    
    train_ds = build_denoiser_dataset(train_noisy, train_clean)
    val_ds = build_denoiser_dataset(val_noisy, val_clean, shuffle=False)
    
    # 创建模型
    denoiser = Denoiser()
    
    # 构建模型
    dummy_input = tf.random.normal([1, 100, N_MFCC])
    _ = denoiser(dummy_input)
    
    # 继续训练
    weights_path = f'./{DENOISER_CKPT}/best.weights.h5'
    if continue_training and os.path.exists(weights_path):
        try:
            # 保存整个模型而不是权重
            denoiser = tf.keras.models.load_model(weights_path, custom_objects={'Denoiser': Denoiser})
            print(f"Continuing training from {weights_path}")
        except Exception as e:
            print(f"Warning: Could not load model for continuing training: {e}")
            print("Starting training from scratch")
    
    # 损失函数和优化器
    mse_loss = tf.keras.losses.MeanSquaredError()
    optimizer = tf.keras.optimizers.Adam(1e-3)
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        
        # 训练
        epoch_loss = tf.keras.metrics.Mean()
        for step, (noisy, clean) in enumerate(train_ds):
            with tf.GradientTape() as tape:
                enhanced = denoiser(noisy, training=True)
                loss = mse_loss(clean, enhanced)
            
            grads = tape.gradient(loss, denoiser.trainable_variables)
            optimizer.apply_gradients(zip(grads, denoiser.trainable_variables))
            epoch_loss.update_state(loss)
            
            if step % 50 == 0:
                print(f"  Step {step}, Loss: {epoch_loss.result():.4f}")
        
        # 验证
        val_loss = tf.keras.metrics.Mean()
        for noisy, clean in val_ds:
            enhanced = denoiser(noisy, training=False)
            loss = mse_loss(clean, enhanced)
            val_loss.update_state(loss)
        
        print(f"Epoch {epoch+1} Summary:")
        print(f"  Train Loss: {epoch_loss.result():.4f}")
        print(f"  Val Loss: {val_loss.result():.4f}")
        
        # 保存最佳模型
        if val_loss.result() < best_val_loss:
            best_val_loss = val_loss.result()
            # 保存整个模型
            denoiser.save(weights_path)
            print(f"  Saved new best denoiser with val_loss: {best_val_loss:.4f}")
    
    # 保存最终模型
    denoiser.save(f'./{DENOISER_CKPT}/final.weights.h5')
    print(f"Denoiser training completed. Model saved to ./{DENOISER_CKPT}/")
    print(f"Denoiser parameters: {denoiser.count_params():,}")

def train_kws(data_dir, epochs=EPOCHS, continue_training=False):
    """单独训练KWS分类器"""
    print("=== Training KWS Classifier ===")
    
    # 扫描干净数据
    clean_files, labels, label_mapping = scan_clean_only(data_dir)
    
    train_clean, val_clean, train_labels, val_labels = train_test_split(
        clean_files, labels, test_size=0.2, random_state=42)
    
    train_ds = build_kws_dataset(train_clean, train_labels)
    val_ds = build_kws_dataset(val_clean, val_labels, shuffle=False)
    
    # 创建模型
    kws = BinaryKWSclassifier()
    
    # 构建模型
    dummy_input = tf.random.normal([1, 100, N_MFCC])
    _ = kws(dummy_input)
    
    # 继续训练
    weights_path = f'./{KWS_CKPT}/best.weights.h5'
    if continue_training and os.path.exists(weights_path):
        try:
            # 保存整个模型而不是权重
            custom_objects = {
                'BinaryConv2D': BinaryConv2D,
                'BinaryDense': BinaryDense,
                'BinaryKWSclassifier': BinaryKWSclassifier
            }
            kws = tf.keras.models.load_model(weights_path, custom_objects=custom_objects)
            print(f"Continuing training from {weights_path}")
        except Exception as e:
            print(f"Warning: Could not load model for continuing training: {e}")
            print("Starting training from scratch")
    
    # 损失函数和优化器
    ce_loss = tf.keras.losses.SparseCategoricalCrossentropy()
    optimizer = tf.keras.optimizers.Adam(1e-4, clipvalue=0.5)
    
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        
        # 训练
        epoch_loss = tf.keras.metrics.Mean()
        epoch_acc = tf.keras.metrics.SparseCategoricalAccuracy()
        
        for step, (clean, labels) in enumerate(train_ds):
            with tf.GradientTape() as tape:
                pred = kws(clean, training=True)
                loss = ce_loss(labels, pred)
            
            grads = tape.gradient(loss, kws.trainable_variables)
            optimizer.apply_gradients(zip(grads, kws.trainable_variables))
            
            epoch_loss.update_state(loss)
            epoch_acc.update_state(labels, pred)
            
            if step % 50 == 0:
                print(f"  Step {step}, Loss: {epoch_loss.result():.4f}, Acc: {epoch_acc.result():.4f}")
        
        # 验证
        val_acc = tf.keras.metrics.SparseCategoricalAccuracy()
        for clean, labels in val_ds:
            pred = kws(clean, training=False)
            val_acc.update_state(labels, pred)
        
        print(f"Epoch {epoch+1} Summary:")
        print(f"  Train Loss: {epoch_loss.result():.4f}, Train Acc: {epoch_acc.result():.4f}")
        print(f"  Val Acc: {val_acc.result():.4f}")
        
        # 保存最佳模型
        if val_acc.result() > best_val_acc:
            best_val_acc = val_acc.result()
            # 保存整个模型
            kws.save(weights_path)
            print(f"  Saved new best KWS with val_acc: {best_val_acc:.4f}")
    
    # 保存最终模型
    kws.save(f'./{KWS_CKPT}/final.weights.h5')
    print(f"KWS training completed. Model saved to ./{KWS_CKPT}/")
    print(f"KWS parameters: {kws.count_params():,}")
    print(f"Label mapping: {label_mapping}")

def train_joint(data_dir, epochs=EPOCHS, continue_training=False):
    """联合训练（原有方式）"""
    print("=== Joint Training ===")
    
    pairs, label_mapping = scan_gscd(data_dir)
    train_pairs, val_pairs = train_test_split(pairs, test_size=0.2, random_state=42)
    
    train_ds = build_joint_dataset(
        [p[0] for p in train_pairs], [p[1] for p in train_pairs], [p[2] for p in train_pairs])
    val_ds = build_joint_dataset(
        [p[0] for p in val_pairs], [p[1] for p in val_pairs], [p[2] for p in val_pairs], shuffle=False)
    
    model = BinaryJointModel()
    
    # 构建模型
    dummy_input = tf.random.normal([1, 100, N_MFCC])
    _ = model(dummy_input)
    
    weights_path = f'./{JOINT_CKPT}/best.weights.h5'
    if continue_training and os.path.exists(weights_path):
        try:
            custom_objects = {
                'BinaryConv2D': BinaryConv2D,
                'BinaryDense': BinaryDense,
                'BinaryKWSclassifier': BinaryKWSclassifier,
                'Denoiser': Denoiser,
                'BinaryJointModel': BinaryJointModel
            }
            model = tf.keras.models.load_model(weights_path, custom_objects=custom_objects)
            print(f"Continuing training from {weights_path}")
        except Exception as e:
            print(f"Warning: Could not load model for continuing training: {e}")
            print("Starting training from scratch")
    
    # 损失函数
    mse_loss = tf.keras.losses.MeanSquaredError()
    ce_loss = tf.keras.losses.SparseCategoricalCrossentropy()
    optimizer = tf.keras.optimizers.Adam(1e-4, clipvalue=0.5)
    
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        
        epoch_loss = tf.keras.metrics.Mean()
        epoch_acc = tf.keras.metrics.SparseCategoricalAccuracy()
        
        for step, (noisy, clean, labels) in enumerate(train_ds):
            with tf.GradientTape() as tape:
                pred, enhanced = model(noisy, training=True)
                
                mse = mse_loss(clean, enhanced)
                ce = ce_loss(labels, pred)
                total_loss = ALPHA * mse + (1 - ALPHA) * ce
            
            grads = tape.gradient(total_loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            
            epoch_loss.update_state(total_loss)
            epoch_acc.update_state(labels, pred)
            
            if step % 50 == 0:
                print(f"  Step {step}, Loss: {epoch_loss.result():.4f}, Acc: {epoch_acc.result():.4f}")
        
        # 验证
        val_acc = tf.keras.metrics.SparseCategoricalAccuracy()
        for noisy, clean, labels in val_ds:
            pred, enhanced = model(noisy, training=False)
            val_acc.update_state(labels, pred)
        
        print(f"Epoch {epoch+1} Summary:")
        print(f"  Train Loss: {epoch_loss.result():.4f}, Train Acc: {epoch_acc.result():.4f}")
        print(f"  Val Acc: {val_acc.result():.4f}")
        
        if val_acc.result() > best_val_acc:
            best_val_acc = val_acc.result()
            model.save(weights_path)
            print(f"  Saved new best model with val_acc: {best_val_acc:.4f}")
    
    model.save(f'./{JOINT_CKPT}/final.weights.h5')
    print(f"Joint training completed. Model saved to ./{JOINT_CKPT}/")
    print(f"Total parameters: {model.den.count_params() + model.kws.count_params():,}")

# ---------- 测试函数 ----------
def test_model(test_data_dir, denoiser_weights, kws_weights):
    """测试分离训练的模型"""
    print("=== Testing Separate Models ===")
    
    # 扫描测试数据
    test_pairs, label_mapping = scan_test_gscd(test_data_dir)
    idx_to_keyword = {v: k for k, v in label_mapping.items()}
    class_names = [idx_to_keyword[i] for i in range(len(idx_to_keyword))]
    
    # 加载预训练模型
    try:
        # 加载降噪模型
        denoiser = tf.keras.models.load_model(denoiser_weights, custom_objects={'Denoiser': Denoiser})
        print(f"Loaded denoiser from {denoiser_weights}")
        
        # 加载KWS模型
        custom_objects = {
            'BinaryConv2D': BinaryConv2D,
            'BinaryDense': BinaryDense,
            'BinaryKWSclassifier': BinaryKWSclassifier
        }
        kws = tf.keras.models.load_model(kws_weights, custom_objects=custom_objects)
        print(f"Loaded KWS classifier from {kws_weights}")
        
        # 冻结KWS分类器
        kws.trainable = False
        print("KWS classifier is frozen")
        
    except Exception as e:
        print(f"Error loading models: {e}")
        return 0.0, [], []
    
    # 构建测试数据集
    test_ds = build_joint_dataset(
        [p[0] for p in test_pairs], 
        [p[0] for p in test_pairs],  # 用带噪代替干净
        [p[1] for p in test_pairs])
    
    # 评估
    test_acc = tf.metrics.SparseCategoricalAccuracy()
    all_preds = []
    all_labels = []
    
    for batch_data in test_ds:
        noisy, _, labels = batch_data
        # 分别调用两个模型
        cleaned = denoiser(noisy, training=False)
        pred = kws(cleaned, training=False)
        test_acc.update_state(labels, pred)
        all_preds.extend(tf.argmax(pred, axis=1).numpy())
        all_labels.extend(labels.numpy())
    
    accuracy = test_acc.result().numpy()
    print(f"Test Accuracy: {accuracy:.4f}")
    
    # 绘制混淆矩阵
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
    plt.savefig(os.path.join(TEST_RESULTS, 'confusion_matrix_separate.png'))
    plt.show()
    
    # 分类报告
    report = classification_report(all_labels, all_preds, target_names=class_names)
    print("Classification Report:")
    print(report)
    
    # 保存结果
    with open(os.path.join(TEST_RESULTS, 'test_results_separate.txt'), 'w') as f:
        f.write(f"Test Accuracy: {accuracy:.4f}\n\n")
        f.write("Model Configuration:\n")
        f.write(f"  Denoiser: {denoiser_weights}\n")
        f.write(f"  KWS Classifier: {kws_weights}\n")
        f.write(f"  KWS Frozen: True\n\n")
        f.write("Label Mapping:\n")
        for keyword, idx in label_mapping.items():
            f.write(f"  {keyword}: {idx}\n")
        f.write("\nClassification Report:\n")
        f.write(report)
    
    return accuracy, all_preds, all_labels

# ---------- 主函数 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train_denoiser', 'train_kws', 'train_joint', 'test'], 
                       required=True, help='Training or testing mode')
    parser.add_argument('--data_dir', default='./datasets/train_10item_clean',
                       help='Training data directory')
    parser.add_argument('--test_dir', default='./datasets/test_10item_0dB', 
                       help='Test data directory')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--denoiser_weights', 
                       default=f'./{DENOISER_CKPT}/best.weights.h5', 
                       help='Path to denoiser weights')
    parser.add_argument('--kws_weights', 
                       default=f'./{KWS_CKPT}/best.weights.h5', 
                       help='Path to KWS classifier weights')
    parser.add_argument('--joint_weights', 
                       default=f'./{JOINT_CKPT}/best.weights.h5', 
                       help='Path to joint model weights')
    parser.add_argument('--continue_training', action='store_true', 
                       help='Continue training from existing weights')
    
    args = parser.parse_args()

    if args.mode == 'train_denoiser':
        train_denoiser(args.data_dir, args.epochs, args.continue_training)
    
    elif args.mode == 'train_kws':
        train_kws(args.data_dir, args.epochs, args.continue_training)
    
    elif args.mode == 'train_joint':
        train_joint(args.data_dir, args.epochs, args.continue_training)
    
    elif args.mode == 'test':
        # 测试分离训练的模型
        if not os.path.exists(args.denoiser_weights):
            print(f"Denoiser weights not found: {args.denoiser_weights}")
            return
        if not os.path.exists(args.kws_weights):
            print(f"KWS weights not found: {args.kws_weights}")
            return
        
        accuracy, preds, labels = test_model(args.test_dir, args.denoiser_weights, args.kws_weights)
        print(f"Testing completed with accuracy: {accuracy:.4f}")

if __name__ == '__main__':
    main()