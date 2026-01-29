#!/usr/bin/env python3
"""
RC + FS-CNN 混合架构关键词识别
RC作为低功耗前置时序处理器，FS-CNN作为轻量化分类器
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
SR = 8000  # 使用8kHz采样率，与FS-CNN论文一致
NUM_CLASSES = 10   # 关键词数量
BATCH = 32
EPOCHS = 100
ALPHA = 0.2       # RC增强特征与原始特征的混合权重

# RC参数
RC_SIZE = 100     # 蓄水池大小（神经元数量）
RC_CONNECTIVITY = 0.1  # 连接稀疏度
RC_SPECTRAL_RADIUS = 0.9  # 谱半径，控制稳定性
RC_LEAK_RATE = 0.1  # 泄漏率

# FS-CNN参数
FS_WINDOW_SIZE = 20  # FS-CNN第一层卷积核大小
FS_STRIDE = 8        # 重叠采样步长
FS_CHANNELS = 32     # 第一层输出通道数

# 保存路径
CKPT = f'RC+FS-CNN_{NUM_CLASSES}item_weights'
LOGS = f'RC+FS-CNN_{NUM_CLASSES}item_logs'
TEST_RESULTS = f'RC+FS-CNN_{NUM_CLASSES}item_test_results'

os.makedirs(CKPT, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)
os.makedirs(TEST_RESULTS, exist_ok=True)

# ---------- 可复现性 ----------
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# ---------- RC层（Reservoir Computing Layer） ----------
class ReservoirLayer(tf.keras.layers.Layer):
    """
    模拟储层计算层 - 固定随机权重，只有输出层可训练
    低功耗、低存储开销的时序特征处理器
    """
    def __init__(self, reservoir_size=RC_SIZE, connectivity=RC_CONNECTIVITY,
                 spectral_radius=RC_SPECTRAL_RADIUS, leak_rate=RC_LEAK_RATE, **kwargs):
        super().__init__(**kwargs)
        self.reservoir_size = reservoir_size
        self.connectivity = connectivity
        self.spectral_radius = spectral_radius
        self.leak_rate = leak_rate
        self.stateful = False  # 是否保持状态（批处理中使用无状态）
        
    def build(self, input_shape):
        input_dim = input_shape[-1]
        
        # 固定随机输入权重矩阵 Win (reservoir_size × input_dim)
        self.W_in = self.add_weight(
            name='W_in',
            shape=(input_dim, self.reservoir_size),
            initializer=tf.keras.initializers.RandomUniform(-0.1, 0.1),
            trainable=False  # 固定权重，降低存储需求
        )
        
        # 固定随机递归权重矩阵 W_res (reservoir_size × reservoir_size)
        # 创建稀疏连接
        W_res = np.random.randn(self.reservoir_size, self.reservoir_size)
        mask = np.random.rand(self.reservoir_size, self.reservoir_size) < self.connectivity
        W_res = W_res * mask
        
        # 归一化以确保谱半径控制稳定性
        if self.reservoir_size > 0:
            radius = np.max(np.abs(np.linalg.eigvals(W_res)))
            if radius > 0:
                W_res = W_res * (self.spectral_radius / radius)
        
        self.W_res = tf.Variable(W_res.astype(np.float32), trainable=False, name='W_res')
        
        # 可训练的输出权重
        self.W_out = self.add_weight(
            name='W_out',
            shape=(self.reservoir_size, self.reservoir_size),  # 映射到相同维度以便与输入连接
            initializer='glorot_uniform',
            trainable=True
        )
        
        # 初始化储层状态
        self.reservoir_state = tf.Variable(
            tf.zeros((1, self.reservoir_size)),
            trainable=False
        )
        
        # 泄漏率参数
        self.leak_rate_var = tf.Variable([self.leak_rate], trainable=True, dtype=tf.float32)
        
    def call(self, inputs, training=None, reset_state=False):
        """
        输入: (batch_size, timesteps, input_dim)
        输出: (batch_size, timesteps, reservoir_size)
        """
        batch_size = tf.shape(inputs)[0]
        timesteps = tf.shape(inputs)[1]
        
        # 如果重置状态或批处理大小变化，重新初始化状态
        if reset_state or self.reservoir_state.shape[0] != batch_size:
            self.reservoir_state = tf.Variable(
                tf.zeros((batch_size, self.reservoir_size)),
                trainable=False
            )
        
        # 初始化输出序列
        outputs = tf.TensorArray(tf.float32, size=timesteps)
        
        # 时间步循环（可以优化为向量化操作，但为了清晰保持循环）
        for t in range(timesteps):
            # 当前时间步的输入
            x_t = inputs[:, t, :]  # (batch_size, input_dim)
            
            # 计算储层更新
            # 输入部分: x_t * W_in
            input_part = tf.matmul(x_t, self.W_in)  # (batch_size, reservoir_size)
            
            # 递归部分: state * W_res
            recurrent_part = tf.matmul(self.reservoir_state, self.W_res)  # (batch_size, reservoir_size)
            
            # 总输入（使用tanh非线性）
            total_input = input_part + recurrent_part
            new_state = tf.nn.tanh(total_input)
            
            # 泄漏积分器：state = (1-leak)*state + leak*new_state
            leak = tf.nn.sigmoid(self.leak_rate_var[0])  # 确保在[0,1]范围内
            self.reservoir_state = (1 - leak) * self.reservoir_state + leak * new_state
            
            # 储层输出（可训练线性变换）
            reservoir_output = tf.matmul(self.reservoir_state, self.W_out)
            
            # 保存输出
            outputs = outputs.write(t, reservoir_output)
        
        # 堆叠时间步
        output_sequence = tf.transpose(outputs.stack(), [1, 0, 2])  # (batch_size, timesteps, reservoir_size)
        
        return output_sequence
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'reservoir_size': self.reservoir_size,
            'connectivity': self.connectivity,
            'spectral_radius': self.spectral_radius,
            'leak_rate': self.leak_rate
        })
        return config

# ---------- 快速采样CNN（Fast-Sampling CNN）----------
class FastSamplingCNN(Model):
    """
    轻量化快速采样CNN，直接从时域信号学习特征
    参考论文中的FS-CNN，但进一步简化以降低计算负担
    """
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        
        # 输入: (batch, time, features) -> 为CNN添加通道维度
        self.reshape = Reshape((-1, 1, 1))  # (batch, time, 1, 1)
        
        # Conv1: 快速采样卷积层，直接从原始/RC增强信号学习
        self.conv1 = Conv2D(
            filters=FS_CHANNELS,
            kernel_size=(FS_WINDOW_SIZE, 1),  # 只在时间维度卷积
            strides=(FS_STRIDE, 1),
            padding='valid',
            activation='relu'
        )
        self.bn1 = BatchNormalization()
        
        # Conv2: 进一步提取时序特征
        self.conv2 = Conv2D(
            filters=FS_CHANNELS * 2,
            kernel_size=(5, 1),
            padding='same',
            activation='relu'
        )
        self.bn2 = BatchNormalization()
        self.pool1 = MaxPooling2D(pool_size=(2, 1))
        
        # Conv3: 深度可分离卷积以降低参数量
        self.depthwise = DepthwiseConv2D(
            kernel_size=(3, 1),
            padding='same',
            depth_multiplier=1,
            use_bias=False
        )
        self.bn3 = BatchNormalization()
        self.pointwise = Conv2D(
            filters=FS_CHANNELS * 2,
            kernel_size=(1, 1),
            padding='same',
            activation='relu'
        )
        self.bn4 = BatchNormalization()
        self.pool2 = MaxPooling2D(pool_size=(2, 1))
        
        # 全局平均池化，减少参数
        self.global_pool = GlobalAveragePooling2D()
        
        # 分类头
        self.dropout = Dropout(0.3)
        self.fc1 = Dense(32, activation='relu')
        self.fc2 = Dense(num_classes, activation='softmax')
        
    def call(self, inputs):
        # 输入维度: (batch, time, features)
        x = self.reshape(inputs)  # (batch, time, 1, 1)
        
        # Conv1
        x = self.conv1(x)
        x = self.bn1(x)
        
        # Conv2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.pool1(x)
        
        # Conv3: 深度可分离
        x = self.depthwise(x)
        x = self.bn3(x)
        x = self.pointwise(x)
        x = self.bn4(x)
        x = self.pool2(x)
        
        # 分类
        x = self.global_pool(x)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.fc2(x)
        
        return x

# ---------- RC-FS-CNN 混合模型 ----------
class RCFSCNNJointModel(Model):
    """
    RC + FS-CNN 混合模型
    RC作为低功耗前置处理器，FS-CNN作为高效分类器
    支持抗噪训练和低存储部署
    """
    def __init__(self, use_rc=True, rc_alpha=ALPHA, num_classes=NUM_CLASSES):
        super().__init__()
        self.use_rc = use_rc
        self.rc_alpha = rc_alpha
        
        if self.use_rc:
            # RC层：固定随机权重，低功耗时序处理器
            self.rc_layer = ReservoirLayer(
                reservoir_size=RC_SIZE,
                connectivity=RC_CONNECTIVITY,
                spectral_radius=RC_SPECTRAL_RADIUS,
                leak_rate=RC_LEAK_RATE
            )
            
            # 特征混合层：融合原始信号和RC增强特征
            self.feature_mixer = Dense(1, activation='sigmoid')
        
        # FS-CNN分类器
        self.fs_cnn = FastSamplingCNN(num_classes=num_classes)
        
        # 可选的降噪辅助层
        self.denoise_helper = Conv1D(
            filters=1,
            kernel_size=3,
            padding='same',
            activation='tanh'
        )
        
    def call(self, inputs, training=None):
        """
        输入: (batch, time, 1) - 原始时域语音信号
        输出: 分类概率
        """
        batch_size = tf.shape(inputs)[0]
        timesteps = tf.shape(inputs)[1]
        
        # 可选的简单降噪
        if training:
            denoised = self.denoise_helper(inputs)
            x = 0.7 * inputs + 0.3 * denoised  # 混合原始和降噪信号
        else:
            x = inputs
        
        if self.use_rc:
            # RC处理：获取时序增强特征
            rc_features = self.rc_layer(x, training=training, reset_state=True)
            
            # 特征混合：自适应融合原始信号和RC特征
            # 简单加权平均
            mixed_features = self.rc_alpha * rc_features + (1 - self.rc_alpha) * x
            
            # 使用FS-CNN分类
            predictions = self.fs_cnn(mixed_features)
        else:
            # 直接使用FS-CNN（基线）
            predictions = self.fs_cnn(x)
        
        return predictions
    
    def analyze_storage_requirements(self):
        """分析模型存储需求"""
        print("\n" + "="*80)
        print("模型存储需求分析")
        print("="*80)
        
        total_params = 0
        rc_params = 0
        cnn_params = 0
        trainable_params = 0
        non_trainable_params = 0
        
        for layer in self.layers:
            layer_params = layer.count_params()
            total_params += layer_params
            
            if 'rc_layer' in layer.name:
                rc_params += layer_params
            elif 'fs_cnn' in layer.name:
                cnn_params += layer_params
            
            # 统计可训练参数
            if hasattr(layer, 'trainable_weights'):
                trainable_params += sum([tf.size(w).numpy() for w in layer.trainable_weights])
                non_trainable_params += sum([tf.size(w).numpy() for w in layer.non_trainable_weights])
        
        print(f"总参数量: {total_params:,}")
        print(f"  RC层参数: {rc_params:,} (其中 {rc_params - trainable_params:,} 固定随机)")
        print(f"  FS-CNN参数: {cnn_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
        print(f"  不可训练参数: {non_trainable_params:,}")
        
        # 存储需求估算（不同精度）
        storage_fp32 = total_params * 4  # bytes
        storage_fp16 = total_params * 2  # bytes
        storage_int8 = total_params * 1  # bytes
        
        # RC的特殊性：大部分权重是固定的，可以进一步压缩
        rc_fixed_ratio = (rc_params - trainable_params) / rc_params if rc_params > 0 else 0
        print(f"\nRC层固定权重比例: {rc_fixed_ratio:.1%}")
        
        print(f"\n存储需求估算:")
        print(f"  FP32精度:  {storage_fp32:>8,} bytes ({storage_fp32/1024:>7.2f} KB)")
        print(f"  FP16精度:  {storage_fp16:>8,} bytes ({storage_fp16/1024:>7.2f} KB)")
        print(f"  INT8量化:  {storage_int8:>8,} bytes ({storage_int8/1024:>7.2f} KB)")
        
        # 极低功耗场景估算（RC固定权重+CNN量化）
        minimal_storage = (non_trainable_params * 1) + (trainable_params * 2)  # 固定权重1位，可训练权重2位
        print(f"  极低功耗配置: {minimal_storage/8:>8.1f} bytes ({minimal_storage/(8*1024):>7.3f} KB)")
        
        return total_params, trainable_params

# ---------- 数据处理 ----------
def read_wave(path):
    """读取WAV文件"""
    audio = tf.io.read_file(path)
    audio, _ = tf.audio.decode_wav(audio, desired_channels=1)
    return tf.squeeze(audio, axis=-1)

def preprocess_audio(audio, target_sr=SR, duration=1.0):
    """
    音频预处理：重采样、归一化、固定长度
    返回时域信号，直接用于FS-CNN
    """
    # 如果原始采样率不同，进行重采样（简化版本，实际中可能需要插值）
    # 这里假设音频已经是目标采样率
    
    # 归一化
    audio = audio / (tf.reduce_max(tf.abs(audio)) + 1e-6)
    
    # 固定长度
    target_length = int(target_sr * duration)
    audio_len = tf.shape(audio)[0]
    
    if audio_len > target_length:
        # 随机裁剪
        start = tf.random.uniform([], 0, audio_len - target_length, dtype=tf.int32)
        audio = audio[start:start + target_length]
    else:
        # 补零
        padding = target_length - audio_len
        audio = tf.pad(audio, [[0, padding]])
    
    # 添加通道维度 (time, 1)
    audio = tf.expand_dims(audio, axis=-1)
    
    return audio

def extract_time_domain_features(audio, sr=SR):
    """
    提取时域特征，直接用于FS-CNN
    返回原始波形，可能带简单预处理
    """
    # 简单的预加重滤波器（增强高频）
    preemph = 0.97
    audio = audio[1:] - preemph * audio[:-1]
    audio = tf.pad(audio, [[1, 0]])  # 保持长度
    
    # 分帧（可选，FS-CNN可以直接处理连续信号）
    frame_length = int(sr * 0.025)  # 25ms
    frame_step = int(sr * 0.010)    # 10ms
    
    frames = tf.signal.frame(audio, frame_length, frame_step)
    
    # 添加简单的时域特征：能量、过零率
    energy = tf.reduce_mean(tf.square(frames), axis=1)
    zcr = tf.reduce_mean(tf.cast(frames[:, 1:] * frames[:, :-1] < 0, tf.float32), axis=1)
    
    # 合并特征
    features = tf.stack([energy, zcr], axis=-1)
    
    return features

def map_fn(noisy_path, clean_path, label):
    """
    数据映射函数：读取音频并预处理
    支持RC+FS-CNN的直接时域输入
    """
    # 读取音频
    noisy_audio = read_wave(noisy_path)
    clean_audio = read_wave(clean_path)
    
    # 预处理
    noisy_audio = preprocess_audio(noisy_audio)
    clean_audio = preprocess_audio(clean_audio)
    
    # 标签
    label = tf.cast(label, tf.int32)
    
    # 对于训练，我们使用带噪音频作为输入，干净音频作为参考（可选）
    # 对于RC+FS-CNN，主要使用带噪音频作为输入
    return noisy_audio, clean_audio, label

def map_fn_test(noisy_path, label):
    """测试数据映射"""
    noisy_audio = read_wave(noisy_path)
    noisy_audio = preprocess_audio(noisy_audio)
    label = tf.cast(label, tf.int32)
    return noisy_audio, label

# ---------- 数据集构建 ----------
def build_dataset(paths_labels, shuffle=True):
    """构建训练数据集"""
    noisy, clean, labels = zip(*paths_labels)
    ds = tf.data.Dataset.from_tensor_slices((list(noisy), list(clean), list(labels)))
    ds = ds.map(map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(1000)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

def build_test_dataset(noisy_paths, labels):
    """构建测试数据集"""
    ds = tf.data.Dataset.from_tensor_slices((list(noisy_paths), list(labels)))
    ds = ds.map(map_fn_test, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

# ---------- 数据集扫描（复用你的代码，但修改为时域处理）----------
def scan_gscd(data_dir):
    """扫描训练数据集，支持多个关键词"""
    pairs = []
    
    clean_base_dir = './datasets/train_10item_clean/clean'
    noisy_base_dir = os.path.join(data_dir, 'noisy')
    
    if not os.path.exists(clean_base_dir) or not os.path.exists(noisy_base_dir):
        raise ValueError(f"Missing clean or noisy directory in {data_dir}")
    
    # 获取所有关键词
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

        # 获取clean文件
        clean_files = {os.path.splitext(f)[0]: os.path.join(clean_dir, f)
                       for f in os.listdir(clean_dir) if f.lower().endswith('.wav')}

        # 获取noisy文件（按基础名分组）
        noisy_files = {}
        for f in os.listdir(noisy_dir):
            if f.lower().endswith('.wav'):
                base_name = f.split('+')[0]
                if base_name not in noisy_files:
                    noisy_files[base_name] = []
                noisy_files[base_name].append(os.path.join(noisy_dir, f))

        # 匹配clean和noisy文件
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
    print(f"[INFO] Test label mapping: {keyword_to_label}")
    return pairs, keyword_to_label

# ---------- 训练函数 ----------
def train_model(model, train_ds, val_ds, epochs=EPOCHS):
    """训练RC+FS-CNN模型"""
    
    # 损失函数和优化器
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
    
    # 对于RC+FS-CNN，使用较低学习率
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=1e-4,
        clipnorm=1.0  # 梯度裁剪，提高稳定性
    )
    
    # 指标
    train_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()
    val_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()
    
    # 学习率调度器
    lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )
    
    # 训练历史记录
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }
    
    print("开始训练RC+FS-CNN模型...")
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        
        # 训练阶段
        train_loss = 0
        train_batches = 0
        
        for noisy_audio, clean_audio, labels in train_ds:
            with tf.GradientTape() as tape:
                # 前向传播
                predictions = model(noisy_audio, training=True)
                
                # 计算损失
                loss = loss_fn(labels, predictions)
                
                # 可选的：添加RC状态正则化（鼓励稀疏激活）
                if hasattr(model, 'rc_layer'):
                    rc_weights = model.rc_layer.W_res
                    # Frobenius范数正则化
                    reg_loss = 1e-4 * tf.reduce_sum(tf.square(rc_weights))
                    loss += reg_loss
            
            # 反向传播
            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
            
            train_loss += loss
            train_batches += 1
            
            # 更新训练指标
            train_acc_metric.update_state(labels, predictions)
        
        avg_train_loss = train_loss / train_batches
        train_acc = train_acc_metric.result()
        
        # 验证阶段
        val_loss = 0
        val_batches = 0
        
        for noisy_audio, clean_audio, labels in val_ds:
            predictions = model(noisy_audio, training=False)
            loss = loss_fn(labels, predictions)
            val_loss += loss
            val_batches += 1
            
            val_acc_metric.update_state(labels, predictions)
        
        avg_val_loss = val_loss / val_batches
        val_acc = val_acc_metric.result()
        
        # 记录历史
        history['train_loss'].append(avg_train_loss.numpy())
        history['val_loss'].append(avg_val_loss.numpy())
        history['train_acc'].append(train_acc.numpy())
        history['val_acc'].append(val_acc.numpy())
        
        # 打印进度
        print(f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # 重置指标
        train_acc_metric.reset_state()
        val_acc_metric.reset_state()
        
        # 保存检查点
        if (epoch + 1) % 10 == 0:
            model.save_weights(os.path.join(CKPT, f'epoch_{epoch+1:03d}.weights.h5'))
    
    # 保存最终模型
    model.save_weights(os.path.join(CKPT, 'final.weights.h5'))
    
    # 绘制训练曲线
    plot_training_history(history)
    
    return history

def plot_training_history(history):
    """绘制训练历史"""
    plt.figure(figsize=(12, 5))
    
    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_acc'], label='Val Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(LOGS, 'training_history.png'), dpi=150)
    plt.show()

# ---------- 测试函数 ----------
def test_model(test_data_dir, weights_path, use_rc=True):
    """测试RC+FS-CNN模型"""
    
    # 1. 扫描测试数据
    test_pairs, label_mapping = scan_test_gscd(test_data_dir)
    
    # 反转标签映射
    idx_to_keyword = {v: k for k, v in label_mapping.items()}
    class_names = [idx_to_keyword[i] for i in range(len(idx_to_keyword))]
    
    # 构建测试数据集
    test_ds = build_test_dataset([p[0] for p in test_pairs], [p[1] for p in test_pairs])
    
    # 2. 创建并加载模型
    model = RCFSCNNJointModel(use_rc=use_rc)
    
    # 构建模型（通过一次前向传播）
    for noisy_audio, _ in test_ds.take(1):
        _ = model(noisy_audio, training=False)
        break
    
    # 加载权重
    model.load_weights(weights_path)
    print(f"Loaded weights from {weights_path}")
    
    # 3. 分析存储需求
    total_params, trainable_params = model.analyze_storage_requirements()
    
    # 4. 评估模型
    test_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()
    all_preds = []
    all_labels = []
    
    for noisy_audio, labels in test_ds:
        predictions = model(noisy_audio, training=False)
        test_acc_metric.update_state(labels, predictions)
        
        # 收集预测结果
        all_preds.extend(tf.argmax(predictions, axis=1).numpy())
        all_labels.extend(labels.numpy())
    
    accuracy = test_acc_metric.result().numpy()
    print(f"\n测试准确率: {accuracy:.4f}")
    
    # 5. 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title(f'混淆矩阵 (准确率: {accuracy:.4f})')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(TEST_RESULTS, 'confusion_matrix.png'), dpi=150)
    plt.show()
    
    # 6. 分类报告
    report = classification_report(all_labels, all_preds,
                                  target_names=class_names)
    print("分类报告:")
    print(report)
    
    # 7. 保存结果
    with open(os.path.join(TEST_RESULTS, 'test_results.txt'), 'w') as f:
        f.write(f"模型类型: RC+FS-CNN (使用RC: {use_rc})\n")
        f.write(f"测试准确率: {accuracy:.4f}\n")
        f.write(f"总参数量: {total_params:,}\n")
        f.write(f"可训练参数量: {trainable_params:,}\n")
        f.write(f"关键词数量: {len(class_names)}\n")
        f.write("\n关键词映射:\n")
        for keyword, idx in label_mapping.items():
            f.write(f"  {keyword}: {idx}\n")
        f.write("\n分类报告:\n")
        f.write(report)
        f.write("\n\n混淆矩阵:\n")
        f.write(str(cm))
    
    return accuracy, all_preds, all_labels

# ---------- 抗噪性能测试 ----------
def test_noise_robustness(model, test_ds, noise_levels=[0, 5, 10, 15, 20]):
    """
    测试模型在不同噪声水平下的性能
    noise_levels: 信噪比(dB)列表，0表示无噪声
    """
    print("\n" + "="*80)
    print("抗噪性能测试")
    print("="*80)
    
    results = {}
    
    for snr_db in noise_levels:
        print(f"\n测试SNR: {snr_db} dB")
        
        # 创建带指定噪声的测试数据集
        # 这里简化处理，实际中需要在数据加载时添加噪声
        
        acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()
        
        for audio, labels in test_ds:
            if snr_db > 0:
                # 添加高斯白噪声
                signal_power = tf.reduce_mean(tf.square(audio))
                noise_power = signal_power / (10 ** (snr_db / 10))
                noise = tf.random.normal(tf.shape(audio), 0, tf.sqrt(noise_power))
                noisy_audio = audio + noise
            else:
                noisy_audio = audio
            
            # 预测
            predictions = model(noisy_audio, training=False)
            acc_metric.update_state(labels, predictions)
        
        accuracy = acc_metric.result().numpy()
        results[snr_db] = accuracy
        print(f"准确率: {accuracy:.4f}")
        
        acc_metric.reset_state()
    
    # 绘制抗噪曲线
    plt.figure(figsize=(8, 5))
    snr_levels = list(results.keys())
    accuracies = list(results.values())
    
    plt.plot(snr_levels, accuracies, 'o-', linewidth=2, markersize=8)
    plt.xlabel('信噪比 (dB)')
    plt.ylabel('准确率')
    plt.title('模型抗噪性能')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(TEST_RESULTS, 'noise_robustness.png'), dpi=150)
    plt.show()
    
    return results

# ---------- 主函数 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser(description='RC+FS-CNN关键词识别')
    parser.add_argument('--data_dir', default='./datasets/train_10item_0dB',
                       help='训练数据目录，包含clean/和noisy/子目录')
    parser.add_argument('--test_dir', default='./datasets/test_10item_0dB',
                       help='测试数据目录，包含noisy/子目录')
    parser.add_argument('--epochs', type=int, default=EPOCHS,
                       help='训练轮数')
    parser.add_argument('--batch', type=int, default=BATCH,
                       help='批大小')
    parser.add_argument('--mode', choices=['train', 'test', 'analyze'],
                       default='train', help='运行模式')
    parser.add_argument('--weights', default=None,
                       help='模型权重路径（测试模式使用）')
    parser.add_argument('--use_rc', action='store_true', default=True,
                       help='是否使用RC层（对比实验用）')
    parser.add_argument('--rc_size', type=int, default=100,
                       help='RC蓄水池大小')
    parser.add_argument('--test_noise', action='store_true',
                       help='测试抗噪性能')
    
    args = parser.parse_args()
    
    # 更新RC参数
    # global RC_SIZE = 100
    RC_SIZE = args.rc_size
    
    if args.mode == 'train':
        if not args.data_dir:
            parser.error("训练模式需要--data_dir参数")
        
        print("="*80)
        print("RC+FS-CNN关键词识别模型训练")
        print("="*80)
        print(f"使用RC: {args.use_rc}")
        print(f"RC大小: {RC_SIZE}")
        print(f"采样率: {SR} Hz")
        print(f"关键词数量: {NUM_CLASSES}")
        
        # 1. 扫描数据
        pairs, label_mapping = scan_gscd(args.data_dir)
        print(f"训练关键词: {list(label_mapping.keys())}")
        
        # 2. 分割数据集
        train_pairs, val_pairs = train_test_split(pairs, test_size=0.2, random_state=42)
        train_ds = build_dataset(train_pairs, shuffle=True)
        val_ds = build_dataset(val_pairs, shuffle=False)
        
        # 3. 创建模型
        model = RCFSCNNJointModel(use_rc=args.use_rc)
        
        # 4. 训练
        history = train_model(model, train_ds, val_ds, epochs=args.epochs)
        
        print("\n训练完成!")
        
        # 5. 可选：在测试集上快速评估
        if args.test_dir:
            print("\n在测试集上评估...")
            test_accuracy, _, _ = test_model(args.test_dir, 
                                           os.path.join(CKPT, 'final.weights.h5'),
                                           use_rc=args.use_rc)
            print(f"测试集准确率: {test_accuracy:.4f}")
    
    elif args.mode == 'test':
        if not args.test_dir or not args.weights:
            parser.error("测试模式需要--test_dir和--weights参数")
        
        print("="*80)
        print("RC+FS-CNN关键词识别模型测试")
        print("="*80)
        
        # 测试模型
        accuracy, preds, labels = test_model(args.test_dir, args.weights, use_rc=args.use_rc)
        
        # 可选：抗噪测试
        if args.test_noise:
            print("\n进行抗噪性能测试...")
            
            # 重新加载模型
            model = RCFSCNNJointModel(use_rc=args.use_rc)
            
            # 构建测试数据集用于抗噪测试
            test_pairs, _ = scan_test_gscd(args.test_dir)
            test_ds = build_test_dataset([p[0] for p in test_pairs], [p[1] for p in test_pairs])
            
            # 通过一次前向传播构建模型
            for audio, _ in test_ds.take(1):
                _ = model(audio, training=False)
                break
            
            model.load_weights(args.weights)
            
            # 执行抗噪测试
            noise_results = test_noise_robustness(model, test_ds)
            
            print("\n抗噪测试结果:")
            for snr, acc in noise_results.items():
                print(f"  SNR {snr} dB: {acc:.4f}")
    
    elif args.mode == 'analyze':
        # 仅分析模型结构，不训练
        print("="*80)
        print("RC+FS-CNN模型结构分析")
        print("="*80)
        
        model = RCFSCNNJointModel(use_rc=args.use_rc)
        
        # 创建虚拟输入以构建模型
        dummy_input = tf.random.normal([1, SR, 1])  # 1秒音频
        _ = model(dummy_input, training=False)
        
        # 打印模型摘要
        model.summary()
        
        # 分析存储需求
        total_params, trainable_params = model.analyze_storage_requirements()
        
        # 与基线FS-CNN对比
        print("\n" + "="*80)
        print("与基线FS-CNN对比分析")
        print("="*80)
        
        baseline_model = FastSamplingCNN()
        _ = baseline_model(dummy_input)
        baseline_params = baseline_model.count_params()
        
        print(f"基线FS-CNN参数量: {baseline_params:,}")
        print(f"RC+FS-CNN参数量: {total_params:,}")
        print(f"参数量增加: {total_params/baseline_params:.2f}x")
        print(f"RC固定参数比例: {(total_params - trainable_params)/total_params:.1%}")
        
        # 计算复杂度估算
        print(f"\n计算复杂度估算:")
        print(f"  RC层计算: O({RC_SIZE}^2) ≈ {RC_SIZE**2:,} 次乘加")
        print(f"  FS-CNN计算: ~{baseline_params:,} 次乘加")
        print(f"  总计算量: ~{RC_SIZE**2 + baseline_params:,} 次乘加")
        
        # 理论功耗估算（基于操作数）
        # 简化估算：功耗 ∝ 计算量 + 存储访问
        rc_power_est = RC_SIZE**2 * 0.01  # 假设单位计算功耗
        cnn_power_est = baseline_params * 0.01
        total_power_est = rc_power_est + cnn_power_est
        
        print(f"\n理论功耗估算（相对值）:")
        print(f"  RC层功耗: {rc_power_est:.1f}")
        print(f"  FS-CNN功耗: {cnn_power_est:.1f}")
        print(f"  总功耗: {total_power_est:.1f}")
        print(f"  相比纯FS-CNN: {total_power_est/cnn_power_est:.2f}x")

if __name__ == '__main__':
    main()