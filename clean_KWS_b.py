#!/usr/bin/env python3
"""
GSCD 目录结构适配版
二值化神经网络（BNN）关键词识别
支持多个关键词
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
# NUM_CLASSES 现在会动态设置
BATCH = 32
EPOCHS = 150      # BNN通常需要更多训练轮次
CKPT = 'clean_bnn_10item_weights'
LOGS = 'clean_bnn_10item_logs'
TEST_RESULTS = 'clean_bnn_10item_test_results'
os.makedirs(CKPT, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)
os.makedirs(TEST_RESULTS, exist_ok=True)

# ----------  reproducibility ----------
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# ---------- 二值化函数 ----------
def binarize(x):
    """二值化函数：将输入转换为 -1 或 +1"""
    # 使用直通估计器（Straight-Through Estimator）保持梯度流
    return x + tf.stop_gradient(tf.sign(x) - x)

# ---------- 二值化层 ----------
class BinaryDense(Layer):
    """二值化全连接层"""
    def __init__(self, units, **kwargs):
        super(BinaryDense, self).__init__(**kwargs)
        self.units = units
        
    def build(self, input_shape):
        # 创建浮点权重（用于训练更新）
        self.kernel = self.add_weight(
            name='kernel',
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        # 创建浮点偏置（可选，BNN通常不使用偏置）
        self.bias = self.add_weight(
            name='bias',
            shape=(self.units,),
            initializer='zeros',
            trainable=False  # BNN通常不使用偏置
        )
        super(BinaryDense, self).build(input_shape)
        
    def call(self, inputs):
        # 二值化权重
        binary_kernel = binarize(self.kernel)
        # 执行矩阵乘法
        output = tf.matmul(inputs, binary_kernel)
        return output
    
    def get_config(self):
        config = super(BinaryDense, self).get_config()
        config.update({'units': self.units})
        return config

class BinaryConv2D(Layer):
    """二值化2D卷积层"""
    def __init__(self, filters, kernel_size, strides=(1, 1), padding='same', **kwargs):
        super(BinaryConv2D, self).__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        
    def build(self, input_shape):
        # 创建浮点卷积核
        self.kernel = self.add_weight(
            name='kernel',
            shape=(*self.kernel_size, input_shape[-1], self.filters),
            initializer='glorot_uniform',
            trainable=True
        )
        super(BinaryConv2D, self).build(input_shape)
        
    def call(self, inputs):
        # 二值化卷积核
        binary_kernel = binarize(self.kernel)
        # 执行卷积操作
        output = tf.nn.conv2d(
            inputs, 
            binary_kernel, 
            strides=[1, *self.strides, 1], 
            padding=self.padding.upper()
        )
        return output
    
    def get_config(self):
        config = super(BinaryConv2D, self).get_config()
        config.update({
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'strides': self.strides,
            'padding': self.padding
        })
        return config

class BinaryDepthwiseConv2D(Layer):
    """二值化深度可分离卷积层"""
    def __init__(self, kernel_size, strides=(1, 1), padding='same', **kwargs):
        super(BinaryDepthwiseConv2D, self).__init__(**kwargs)
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        
    def build(self, input_shape):
        # 创建浮点深度卷积核
        self.kernel = self.add_weight(
            name='kernel',
            shape=(*self.kernel_size, input_shape[-1], 1),  # 深度卷积核形状
            initializer='glorot_uniform',
            trainable=True
        )
        super(BinaryDepthwiseConv2D, self).build(input_shape)
        
    def call(self, inputs):
        # 二值化卷积核
        binary_kernel = binarize(self.kernel)
        # 执行深度卷积操作
        output = tf.nn.depthwise_conv2d(
            inputs, 
            binary_kernel, 
            strides=[1, *self.strides, 1], 
            padding=self.padding.upper()
        )
        return output
    
    def get_config(self):
        config = super(BinaryDepthwiseConv2D, self).get_config()
        config.update({
            'kernel_size': self.kernel_size,
            'strides': self.strides,
            'padding': self.padding
        })
        return config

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
    return mfcc

def map_fn_train(clean_path, label):
    clean_mfcc = extract_mfcc(read_wave(clean_path))
    label = tf.cast(label, tf.int32)
    return clean_mfcc, label

def map_fn_test(clean_path, label):
    clean_mfcc = extract_mfcc(read_wave(clean_path))
    label = tf.cast(label, tf.int32)
    return clean_mfcc, label

def build_dataset(clean_paths, labels, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((list(clean_paths), list(labels)))
    ds = ds.map(map_fn_train, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle: ds = ds.shuffle(1000)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

def build_test_dataset(clean_paths, labels):
    ds = tf.data.Dataset.from_tensor_slices((list(clean_paths), list(labels)))
    ds = ds.map(map_fn_test, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

# ---------- 扫描 GSCD 目录 ----------
def scan_gscd(data_dir):
    """扫描数据目录，自动检测所有关键词类别"""
    pairs = []
    
    # 获取clean目录下的所有子目录（每个子目录代表一个关键词）
    clean_dir = os.path.join(data_dir, 'clean')
    if not os.path.isdir(clean_dir):
        raise ValueError(f"Missing clean directory: {clean_dir}")
    
    # 获取所有关键词类别
    keyword_classes = [d for d in os.listdir(clean_dir) 
                      if os.path.isdir(os.path.join(clean_dir, d))]
    keyword_classes.sort()  # 按字母顺序排序以确保一致性
    
    if not keyword_classes:
        raise ValueError(f"No keyword classes found in {clean_dir}")
    
    print(f"[INFO] Found {len(keyword_classes)} keyword classes: {keyword_classes}")
    
    # 为每个类别分配标签
    label_map = {keyword: idx for idx, keyword in enumerate(keyword_classes)}
    
    # 扫描每个类别的文件
    for keyword in keyword_classes:
        keyword_dir = os.path.join(clean_dir, keyword)
        clean_files = [os.path.join(keyword_dir, f) 
                      for f in os.listdir(keyword_dir) if f.lower().endswith('.wav')]
        
        label = label_map[keyword]
        for clean_path in clean_files:
            pairs.append((clean_path, label))
        
        print(f"[INFO] {keyword}: found {len(clean_files)} clean files, label={label}")
    
    print(f"[INFO] Total clean files: {len(pairs)}")
    return pairs, keyword_classes, label_map

def scan_test_gscd(data_dir, expected_classes):
    """扫描测试数据目录，使用与训练集相同的类别映射"""
    pairs = []
    
    clean_dir = os.path.join(data_dir, 'clean')
    if not os.path.isdir(clean_dir):
        raise ValueError(f"Missing clean directory: {clean_dir}")
    
    # 使用预期的类别映射
    label_map = {keyword: idx for idx, keyword in enumerate(expected_classes)}
    
    print(f"[INFO] Testing with {len(expected_classes)} keyword classes: {expected_classes}")
    
    # 扫描每个类别的文件
    for keyword in expected_classes:
        keyword_dir = os.path.join(clean_dir, keyword)
        if not os.path.isdir(keyword_dir):
            print(f"[WARNING] Missing test directory for keyword: {keyword}")
            continue
            
        clean_files = [os.path.join(keyword_dir, f) 
                      for f in os.listdir(keyword_dir) if f.lower().endswith('.wav')]
        
        label = label_map[keyword]
        for clean_path in clean_files:
            pairs.append((clean_path, label))
        
        print(f"[INFO] {keyword}: found {len(clean_files)} test files, label={label}")
    
    print(f"[INFO] Total test files: {len(pairs)}")
    return pairs

# ---------- 二值化KWS模型 ----------
class BNN_KWSclassifier(Model):
    def __init__(self, num_classes):
        super(BNN_KWSclassifier, self).__init__()
        self.num_classes = num_classes
        
        # 添加通道维度
        self.reshape = Reshape((-1, N_MFCC, 1))
        
        # 第一层二值化卷积
        self.conv1 = BinaryConv2D(10, (8, 4), padding='same')
        self.bn1 = BatchNormalization(scale=False)
        self.relu1 = ReLU()
        
        # 二值化深度可分离卷积
        self.dw_conv = BinaryDepthwiseConv2D((3, 3), padding='same')
        self.bn2 = BatchNormalization(scale=False)
        self.relu2 = ReLU()
        
        # 二值化逐点卷积
        self.pw_conv = BinaryConv2D(10, (1, 1), padding='same')
        self.bn3 = BatchNormalization(scale=False)
        self.relu3 = ReLU()
        
        # 最大池化
        self.pool = MaxPooling2D((3, 2))
        self.bn4 = BatchNormalization(scale=False)
        self.relu4 = ReLU()
        
        # 展平
        self.flatten = Flatten()
        
        # 二值化全连接层 - 输出单元数改为num_classes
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

# ---------- 测试函数 ----------
def test_model(test_data_dir, weights_path, keyword_classes):
    """在测试数据集上评估模型性能"""
    # 1. 扫描测试数据集
    test_pairs = scan_test_gscd(test_data_dir, keyword_classes)
    test_ds = build_test_dataset([p[0] for p in test_pairs], [p[1] for p in test_pairs])
    
    # 2. 创建并加载模型
    model = BNN_KWSclassifier(num_classes=len(keyword_classes))
    
    # 创建虚拟输入以构建模型
    for clean_mfcc, _ in test_ds.take(1):
        _ = model(clean_mfcc, training=False)
        break
    
    # 打印模型信息
    print("=" * 50)
    print("BNN KWS Model Summary:")
    print("=" * 50)
    model.summary()
    print(f"Number of classes: {len(keyword_classes)}")
    print(f"Classes: {keyword_classes}")
    print("\n")
    
    # 加载权重
    model.load_weights(weights_path)
    print(f"Loaded weights from {weights_path}")
    
    # 3. 评估模型
    test_acc = tf.metrics.SparseCategoricalAccuracy()
    all_preds = []
    all_labels = []
    
    for clean_mfcc, labels in test_ds:
        pred = model(clean_mfcc, training=False)
        test_acc.update_state(labels, pred)
        
        # 收集预测和标签用于详细分析
        all_preds.extend(tf.argmax(pred, axis=1).numpy())
        all_labels.extend(labels.numpy())
    
    accuracy = test_acc.result().numpy()
    print(f"Test Accuracy: {accuracy:.4f}")
    
    # 4. 绘制混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(max(8, len(keyword_classes)), max(6, len(keyword_classes))))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=keyword_classes, 
                yticklabels=keyword_classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'BNN Confusion Matrix (Accuracy: {accuracy:.4f})')
    plt.tight_layout()
    plt.savefig(os.path.join(TEST_RESULTS, 'confusion_matrix.png'))
    plt.show()
    
    # 5. 生成分类报告
    report = classification_report(all_labels, all_preds, 
                                  target_names=keyword_classes)
    print("Classification Report:")
    print(report)
    
    # 6. 保存结果
    with open(os.path.join(TEST_RESULTS, 'test_results.txt'), 'w') as f:
        f.write(f"Test Accuracy: {accuracy:.4f}\n\n")
        f.write(f"Number of classes: {len(keyword_classes)}\n")
        f.write(f"Classes: {keyword_classes}\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(cm))
    
    return accuracy, all_preds, all_labels

# ---------- 训练 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='./datasets/train_10item', help='train folder containing clean/ with keyword subdirectories')
    parser.add_argument('--test_dir', default='./datasets/test_10item', help='test folder containing clean/ with keyword subdirectories')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--mode', choices=['train', 'test'], default='train', 
                       help='mode: train or test')
    parser.add_argument('--weights', default='./clean_bnn_10item_weights/final.weights.h5', help='path to model weights for testing')
    args = parser.parse_args()

    if args.mode == 'train':
        if not args.data_dir:
            parser.error("--data_dir is required for training")
        
        # 1. 扫描数据集并获取类别信息
        pairs, keyword_classes, label_map = scan_gscd(args.data_dir)
        NUM_CLASSES = len(keyword_classes)
        print(f"[INFO] Training with {NUM_CLASSES} classes: {keyword_classes}")
        
        # 保存类别映射信息
        with open(os.path.join(CKPT, 'keyword_classes.txt'), 'w') as f:
            for keyword in keyword_classes:
                f.write(f"{keyword}\n")
        
        train_pl, val_pl = train_test_split(pairs, test_size=0.2, random_state=42)
        train_ds = build_dataset([p[0] for p in train_pl], [p[1] for p in train_pl], True)
        val_ds = build_dataset([p[0] for p in val_pl], [p[1] for p in val_pl], False)

        # 2. 模型 - 使用动态的类别数量
        model = BNN_KWSclassifier(num_classes=NUM_CLASSES)
        loss_ce = tf.keras.losses.SparseCategoricalCrossentropy()
        # 使用较低的学习率，BNN训练更稳定
        opt = tf.keras.optimizers.Adam(1e-4)
        train_acc = tf.metrics.SparseCategoricalAccuracy()
        val_acc = tf.metrics.SparseCategoricalAccuracy()
        writer = tf.summary.create_file_writer(LOGS)

        @tf.function
        def train_step(clean_mfcc, lab):
            with tf.GradientTape() as tape:
                pred = model(clean_mfcc, training=True)
                loss = loss_ce(lab, pred)
            grads = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            train_acc.update_state(lab, pred)
            return loss

        @tf.function
        def val_step(clean_mfcc, lab):
            pred = model(clean_mfcc, training=False)
            val_acc.update_state(lab, pred)
            return loss_ce(lab, pred)

        # 3. 训练循环
        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []
        
        for epoch in range(1, args.epochs + 1):
            train_loss = 0
            train_count = 0
            for clean_mfcc, lab in train_ds:
                loss = train_step(clean_mfcc, lab)
                train_loss += loss
                train_count += 1
            
            val_loss = 0
            val_count = 0
            for clean_mfcc, lab in val_ds:
                loss = val_step(clean_mfcc, lab)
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
        plt.title(f'BNN Training and Validation Loss ({NUM_CLASSES} classes)')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(train_accs, label='Training Accuracy')
        plt.plot(val_accs, label='Validation Accuracy')
        plt.title(f'BNN Training and Validation Accuracy ({NUM_CLASSES} classes)')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(LOGS, 'training_history.png'))
        plt.show()
        
    elif args.mode == 'test':
        if not args.test_dir or not args.weights:
            parser.error("--test_dir and --weights are required for testing")
        
        # 加载训练时保存的类别信息
        classes_file = os.path.join(CKPT, 'keyword_classes.txt')
        if not os.path.exists(classes_file):
            # 如果找不到保存的类别文件，从测试数据中推断
            print("[WARNING] keyword_classes.txt not found, inferring from test data")
            test_pairs_temp, keyword_classes, _ = scan_gscd(args.test_dir)
        else:
            with open(classes_file, 'r') as f:
                keyword_classes = [line.strip() for line in f.readlines()]
        
        # 测试模型
        test_model(args.test_dir, args.weights, keyword_classes)

if __name__ == '__main__':
    main()