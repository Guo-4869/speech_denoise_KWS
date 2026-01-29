#!/usr/bin/env python3
"""
GSCD 目录结构适配版
CNN+LSTM 去噪 MFCC + TDSCN 关键词识别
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
EPOCHS = 200
ALPHA = 0.1

# TDSCN 特定参数
TDSCN_DILATION_RATES = [1, 2, 4, 8]  # 膨胀率序列
TDSCN_NUM_FILTERS = 64  # 基础滤波器数量
TDSCN_KERNEL_SIZE = 3   # 时序卷积核大小

# 修改保存路径
CKPT = f'bSE+TDSCN_{NUM_CLASSES}item_0dB_weights'
LOGS = f'bSE+TDSCN_{NUM_CLASSES}item_0dB_logs'
TEST_RESULTS = f'bSE+TDSCN_{NUM_CLASSES}item_0dB_test_results'

os.makedirs(CKPT, exist_ok=True)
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

# ---------- TDSCN 专用层 - 简化版本 ----------
class TemporalDepthwiseConv1D(Layer):
    """时序深度可分离卷积层 - 简化版本"""
    def __init__(self, kernel_size, dilation_rate=1, padding='same', **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.padding = padding
        
    def build(self, input_shape):
        # 深度卷积：每个输入通道一个滤波器
        self.depthwise_kernel = self.add_weight(
            shape=(self.kernel_size, input_shape[-1], 1),
            initializer='glorot_uniform',
            trainable=True,
            name='depthwise_kernel'
        )
        self.bias = self.add_weight(
            shape=(input_shape[-1],),
            initializer='zeros',
            trainable=True,
            name='bias'
        )
        
    def call(self, inputs):
        # 使用 tf.nn.conv1d 实现深度可分离卷积
        # 将深度卷积核转换为适合 conv1d 的格式
        outputs = tf.nn.conv1d(
            input=inputs,
            filters=self.depthwise_kernel,
            stride=1,
            padding=self.padding.upper(),
            dilations=self.dilation_rate
        )
        outputs = tf.nn.bias_add(outputs, self.bias)
        return outputs

class BinaryTemporalConv1D(Layer):
    """二值化时序卷积层"""
    def __init__(self, filters, kernel_size, dilation_rate=1, padding='same', **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.padding = padding
        
    def build(self, input_shape):
        self.kernel = self.add_weight(
            shape=(self.kernel_size, input_shape[-1], self.filters),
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
        
        outputs = tf.nn.conv1d(
            input=inputs,
            filters=binary_kernel,
            stride=1,
            padding=self.padding.upper(),
            dilations=self.dilation_rate
        )
        outputs = tf.nn.bias_add(outputs, self.bias)
        return outputs

class TDSCNBlock(Layer):
    """TDSCN 基础块：时序深度卷积 + 逐点卷积"""
    def __init__(self, filters, kernel_size, dilation_rate=1, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        
        # 时序深度卷积
        self.temporal_conv = TemporalDepthwiseConv1D(
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding='same'
        )
        self.bn1 = BatchNormalization(scale=False)
        self.relu1 = ReLU()
        
        # 逐点卷积（1x1卷积用于通道混合）
        self.pointwise_conv = BinaryTemporalConv1D(
            filters=filters,
            kernel_size=1,
            dilation_rate=1,
            padding='same'
        )
        self.bn2 = BatchNormalization(scale=False)
        self.relu2 = ReLU()
        
    def call(self, inputs):
        # 时序深度卷积路径
        x = self.temporal_conv(inputs)
        x = self.bn1(x)
        x = self.relu1(x)
        
        # 逐点卷积路径
        x = self.pointwise_conv(x)
        x = self.bn2(x)
        x = self.relu2(x)
        
        return x

# ---------- 二值化层 ----------
class BinaryConv2D(Layer):
    def __init__(self, filters, kernel_size, strides=(1, 1), padding='same', **kwargs):
        super().__init__(**kwargs)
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
    
    def count_params(self):
        kernel_params = np.prod(self.kernel.shape.as_list())
        bias_params = np.prod(self.bias.shape.as_list())
        return kernel_params + bias_params

class BinaryDense(Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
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
    
    def count_params(self):
        kernel_params = np.prod(self.kernel.shape.as_list())
        bias_params = np.prod(self.bias.shape.as_list())
        return kernel_params + bias_params

# ---------- TDSCN 分类器 ----------
class TDSCNClassifier(Model):
    """时序深度可分离卷积网络分类器"""
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        
        # 输入: (batch, time, mfcc)
        
        # 初始投影层，将MFCC特征映射到更高维度
        self.initial_proj = BinaryTemporalConv1D(
            filters=TDSCN_NUM_FILTERS,
            kernel_size=1,
            dilation_rate=1,
            padding='same'
        )
        self.bn0 = BatchNormalization(scale=False)
        self.relu0 = ReLU()
        
        # TDSCN 块序列，使用不同的膨胀率来捕获多尺度时序信息
        self.tdscn_blocks = []
        for i, dilation_rate in enumerate(TDSCN_DILATION_RATES):
            block = TDSCNBlock(
                filters=TDSCN_NUM_FILTERS,
                kernel_size=TDSCN_KERNEL_SIZE,
                dilation_rate=dilation_rate,
                name=f'tdscn_block_{i}'
            )
            self.tdscn_blocks.append(block)
        
        # 残差连接
        self.residual_conv = BinaryTemporalConv1D(
            filters=TDSCN_NUM_FILTERS,
            kernel_size=1,
            dilation_rate=1,
            padding='same'
        )
        self.bn_residual = BatchNormalization(scale=False)
        
        # 全局时序池化
        self.global_avg_pool = GlobalAveragePooling1D()
        self.dropout1 = Dropout(0.3)
        
        # 分类头
        self.dense1 = BinaryDense(64)
        self.bn1 = BatchNormalization(scale=False)
        self.relu1 = ReLU()
        self.dropout2 = Dropout(0.2)
        
        self.dense2 = BinaryDense(num_classes)
        self.bn2 = BatchNormalization(scale=False)
        self.softmax = Activation('softmax')
    
    def call(self, x):
        # 输入形状: (batch, time, mfcc)
        
        # 初始投影
        x = self.initial_proj(x)
        x = self.bn0(x)
        x = self.relu0(x)
        
        # 保存残差连接
        residual = self.residual_conv(x)
        residual = self.bn_residual(residual)
        
        # TDSCN 块序列
        for block in self.tdscn_blocks:
            x = block(x)
        
        # 残差连接
        x = x + residual
        x = tf.nn.relu(x)
        
        # 全局池化和分类
        x = self.global_avg_pool(x)
        x = self.dropout1(x)
        
        x = self.dense1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.dropout2(x)
        
        x = self.dense2(x)
        x = self.bn2(x)
        x = self.softmax(x)
        
        return x
    
    def count_params(self):
        """计算总参数数量"""
        total = 0
        for layer in self.layers:
            if hasattr(layer, 'count_params'):
                total += layer.count_params()
        return total

# ---------- 其他组件保持不变 ----------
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

class BinaryJointModel(Model):
    def __init__(self):
        super().__init__()
        self.den = Denoiser()
        self.kws = TDSCNClassifier()  # 使用TDSCN替代DSCNN
    
    def call(self, x):
        clean = self.den(x)
        pred = self.kws(clean)
        return pred, clean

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

def quantize_to_8bit(x, min_val=-100.0, max_val=100.0):
    x_quantized = tf.clip_by_value(x, min_val, max_val)
    x_quantized = (x_quantized - min_val) / (max_val - min_val) * 255.0
    x_quantized = tf.cast(tf.round(x_quantized), tf.float32)
    x_quantized = (x_quantized / 255.0) * 2.0 - 1.0
    return x_quantized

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
    mfcc_8bit = quantize_to_8bit(mfcc)
    return mfcc_8bit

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

# ---------- 数据集扫描函数 ----------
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

def scan_test_gscd(data_dir):
    """扫描测试数据集，支持多个关键词"""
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
    print(f"[INFO] Test label mapping: {keyword_to_label}")
    return pairs, keyword_to_label

# ---------- 训练函数 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='./datasets/train_10item_0dB', help='train folder containing clean/ and noisy/')
    parser.add_argument('--test_dir', default='./datasets/test_10item_0dB', help='test folder containing noisy/ with keyword subdirectories')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--mode', choices=['train', 'test'], default='train', 
                       help='mode: train or test')
    parser.add_argument('--weights', default='./bSE+TDSCN_10item_0dB_weights/final.weights.h5', help='path to model weights for testing')
    args = parser.parse_args()

    if args.mode == 'train':
        if not args.data_dir:
            parser.error("--data_dir is required for training")
        
        pairs, label_mapping = scan_gscd(args.data_dir)
        print(f"Training TDSCN with {len(label_mapping)} keywords: {list(label_mapping.keys())}")
        
        train_pl, val_pl = train_test_split(pairs, test_size=0.2, random_state=42)
        train_ds = build_dataset(train_pl, True)
        val_ds = build_dataset(val_pl, False)

        model = BinaryJointModel()
        
        # 打印模型信息
        print("\n" + "="*50)
        print("TDSCN 模型信息")
        print("="*50)
        print(f"输入形状: (batch, time_frames, {N_MFCC})")
        print(f"TDSCN 配置:")
        print(f"  - 膨胀率序列: {TDSCN_DILATION_RATES}")
        print(f"  - 基础滤波器数: {TDSCN_NUM_FILTERS}")
        print(f"  - 时序卷积核大小: {TDSCN_KERNEL_SIZE}")
        print(f"  - 时序感受野: {sum(TDSCN_DILATION_RATES) * (TDSCN_KERNEL_SIZE - 1) + 1} 帧")
        print("="*50)
        
        # 构建模型
        print("构建模型中...")
        for n_mfcc, c_mfcc, lab in train_ds.take(1):
            _ = model(n_mfcc, training=False)
            print(f"输入形状: {n_mfcc.shape}")
            print(f"输出形状: {model(n_mfcc, training=False)[0].shape}")
            break
        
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

        # 训练循环
        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []
        
        print("开始训练...")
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
            
            train_losses.append(train_loss/train_count)
            val_losses.append(val_loss/val_count)
            train_accs.append(train_acc.result())
            val_accs.append(val_acc.result())
            
            train_acc.reset_state()
            val_acc.reset_state()

            if epoch % 10 == 0:
                model.save_weights(os.path.join(CKPT, f'epoch_{epoch:03d}.weights.h5'))
        
        model.save_weights(os.path.join(CKPT, 'final.weights.h5'))
        print("TDSCN Training Finished!")
        
        # 绘制训练过程
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='Training Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.title('TDSCN Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(train_accs, label='Training Accuracy')
        plt.plot(val_accs, label='Validation Accuracy')
        plt.title('TDSCN Training and Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(LOGS, 'tdscn_training_history.png'))
        plt.show()
        
    elif args.mode == 'test':
        if not args.test_dir or not args.weights:
            parser.error("--test_dir and --weights are required for testing")
        
        # 测试函数需要相应更新
        print("测试功能需要相应更新，请先完成训练")

if __name__ == '__main__':
    main()