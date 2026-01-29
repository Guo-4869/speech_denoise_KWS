#!/usr/bin/env python3
"""
GSCD 目录结构适配版
二值化神经网络（BNN）关键词识别 - 多关键词版本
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
# 不再固定为2个类别，将在运行时动态确定
BATCH = 32
EPOCHS = 100
CKPT = 'bnn_10item_-10dB_weights'
LOGS = 'bnn_10item_-10dB_logs'
TEST_RESULTS = 'bnn_10item_-10dB_test_results'
os.makedirs(CKPT, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)
os.makedirs(TEST_RESULTS, exist_ok=True)

# ---------- 全局变量 ----------
NUM_CLASSES = None  # 将在运行时确定
KEYWORD_LABELS = {}  # 关键词到标签的映射
LABEL_KEYWORDS = {}  # 标签到关键词的映射

# ----------  reproducibility ----------
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# ---------- 二值化函数 ----------
def binarize(x):
    """二值化函数：将输入转换为 -1 或 +1"""
    return x + tf.stop_gradient(tf.sign(x) - x)

# ---------- 二值化层 ----------
class BinaryDense(Layer):
    """二值化全连接层"""
    def __init__(self, units, **kwargs):
        super(BinaryDense, self).__init__(**kwargs)
        self.units = units
        
    def build(self, input_shape):
        self.kernel = self.add_weight(
            name='kernel',
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        self.bias = self.add_weight(
            name='bias',
            shape=(self.units,),
            initializer='zeros',
            trainable=False
        )
        super(BinaryDense, self).build(input_shape)
        
    def call(self, inputs):
        binary_kernel = binarize(self.kernel)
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
        self.kernel = self.add_weight(
            name='kernel',
            shape=(*self.kernel_size, input_shape[-1], self.filters),
            initializer='glorot_uniform',
            trainable=True
        )
        super(BinaryConv2D, self).build(input_shape)
        
    def call(self, inputs):
        binary_kernel = binarize(self.kernel)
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
        self.kernel = self.add_weight(
            name='kernel',
            shape=(*self.kernel_size, input_shape[-1], 1),
            initializer='glorot_uniform',
            trainable=True
        )
        super(BinaryDepthwiseConv2D, self).build(input_shape)
        
    def call(self, inputs):
        binary_kernel = binarize(self.kernel)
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

def map_fn_train(noisy_path, label):
    noisy_mfcc = extract_mfcc(read_wave(noisy_path))
    label = tf.cast(label, tf.int32)
    return noisy_mfcc, label

def map_fn_test(noisy_path, label):
    noisy_mfcc = extract_mfcc(read_wave(noisy_path))
    label = tf.cast(label, tf.int32)
    return noisy_mfcc, label

def build_dataset(noisy_paths, labels, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((list(noisy_paths), list(labels)))
    ds = ds.map(map_fn_train, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle: ds = ds.shuffle(1000)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

def build_test_dataset(noisy_paths, labels):
    ds = tf.data.Dataset.from_tensor_slices((list(noisy_paths), list(labels)))
    ds = ds.map(map_fn_test, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

# ---------- 扫描 GSCD 目录（多关键词版本） ----------
def scan_gscd(data_dir):
    """扫描数据集目录，自动检测所有关键词类别"""
    global NUM_CLASSES, KEYWORD_LABELS, LABEL_KEYWORDS
    
    pairs = []
    
    # 获取所有关键词类别（noisy目录下的所有子目录）
    noisy_base_dir = os.path.join(data_dir, 'noisy')
    if not os.path.exists(noisy_base_dir):
        raise ValueError(f"Noisy directory not found: {noisy_base_dir}")
    
    # 获取所有关键词类别
    keywords = [d for d in os.listdir(noisy_base_dir) 
                if os.path.isdir(os.path.join(noisy_base_dir, d))]
    keywords.sort()  # 按字母顺序排序以确保一致性
    
    if not keywords:
        raise ValueError(f"No keyword categories found in {noisy_base_dir}")
    
    # 创建关键词到标签的映射
    KEYWORD_LABELS = {keyword: idx for idx, keyword in enumerate(keywords)}
    LABEL_KEYWORDS = {idx: keyword for idx, keyword in enumerate(keywords)}
    NUM_CLASSES = len(keywords)
    
    print(f"[INFO] Found {NUM_CLASSES} keyword categories: {keywords}")
    print(f"[INFO] Label mapping: {KEYWORD_LABELS}")
    
    # 扫描每个关键词类别的数据
    for keyword in keywords:
        clean_dir = './datasets/train_10item_0dB/clean'
        noisy_dir = os.path.join(data_dir, 'noisy', keyword)
        
        if not os.path.isdir(noisy_dir):
            print(f"[WARN] Noisy directory not found: {noisy_dir}")
            continue
            
        # 如果有clean数据也扫描，但主要使用noisy数据
        clean_files = {}
        if os.path.isdir(clean_dir):
            clean_files = {os.path.splitext(f)[0]: os.path.join(clean_dir, f)
                          for f in os.listdir(clean_dir) if f.lower().endswith('.wav')}
        else:
            print(f"[WARN] Clean directory not found: {clean_dir}")

        # 扫描noisy文件
        noisy_files = {}
        for f in os.listdir(noisy_dir):
            if f.lower().endswith('.wav'):
                # 提取基础名（去掉噪声标识部分）
                base_name = f.split('+')[0] if '+' in f else os.path.splitext(f)[0]
                if base_name not in noisy_files:
                    noisy_files[base_name] = []
                noisy_files[base_name].append(os.path.join(noisy_dir, f))

        # 匹配文件
        keyword_pairs = []
        if clean_files:
            # 如果有clean文件，按基础名匹配
            for base_name, clean_path in clean_files.items():
                if base_name in noisy_files:
                    for noisy_path in noisy_files[base_name]:
                        label = KEYWORD_LABELS[keyword]
                        keyword_pairs.append((noisy_path, clean_path, label))
                else:
                    print(f"[WARN] {keyword}: no noisy match for {base_name}")
        else:
            # 如果没有clean文件，直接使用所有noisy文件
            for base_name, noisy_paths in noisy_files.items():
                for noisy_path in noisy_paths:
                    label = KEYWORD_LABELS[keyword]
                    keyword_pairs.append((noisy_path, None, label))
        
        pairs += keyword_pairs
        print(f"[INFO] {keyword}: matched {len(keyword_pairs)} pairs")
    
    print(f"[INFO] Total pairs: {len(pairs)}")
    return pairs

def scan_test_gscd(data_dir):
    """扫描测试数据集目录"""
    pairs = []
    
    # 获取所有关键词类别
    noisy_base_dir = os.path.join(data_dir, 'noisy')
    if not os.path.exists(noisy_base_dir):
        raise ValueError(f"Noisy directory not found: {noisy_base_dir}")
    
    keywords = [d for d in os.listdir(noisy_base_dir) 
                if os.path.isdir(os.path.join(noisy_base_dir, d))]
    keywords.sort()
    
    # 扫描每个关键词类别的数据
    for keyword in keywords:
        noisy_dir = os.path.join(data_dir, 'noisy', keyword)
        
        if not os.path.isdir(noisy_dir):
            print(f"[WARN] Noisy directory not found: {noisy_dir}")
            continue

        # 获取所有noisy文件
        noisy_files = [os.path.join(noisy_dir, f) 
                      for f in os.listdir(noisy_dir) if f.lower().endswith('.wav')]
        
        label = KEYWORD_LABELS.get(keyword, -1)
        if label == -1:
            print(f"[WARN] Unknown keyword in test set: {keyword}")
            continue
            
        for noisy_path in noisy_files:
            pairs.append((noisy_path, label))
        
        print(f"[INFO] {keyword}: found {len(noisy_files)} test files")
    
    print(f"[INFO] Total test files: {len(pairs)}")
    return pairs

# ---------- 二值化KWS模型（多分类版本） ----------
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
        
        # 二值化全连接层 - 输出单元数改为动态的num_classes
        self.dense = BinaryDense(self.num_classes)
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
def test_model(test_data_dir, weights_path):
    """在测试数据集上评估模型性能"""
    # 1. 扫描测试数据集
    test_pairs = scan_test_gscd(test_data_dir)
    test_ds = build_test_dataset([p[0] for p in test_pairs], [p[1] for p in test_pairs])
    
    # 2. 创建并加载模型
    model = BNN_KWSclassifier(NUM_CLASSES)
    
    # 创建虚拟输入以构建模型
    for noisy_mfcc, _ in test_ds.take(1):
        _ = model(noisy_mfcc, training=False)
        break
    
    # 打印模型信息
    print("=" * 50)
    print("BNN KWS Model Summary:")
    print("=" * 50)
    model.summary()
    print(f"Number of classes: {NUM_CLASSES}")
    print(f"Keyword labels: {KEYWORD_LABELS}")
    print("\n")
    
    # 加载权重
    model.load_weights(weights_path)
    print(f"Loaded weights from {weights_path}")
    
    # 3. 评估模型
    test_acc = tf.metrics.SparseCategoricalAccuracy()
    all_preds = []
    all_labels = []
    
    for noisy_mfcc, labels in test_ds:
        pred = model(noisy_mfcc, training=False)
        test_acc.update_state(labels, pred)
        
        # 收集预测和标签用于详细分析
        all_preds.extend(tf.argmax(pred, axis=1).numpy())
        all_labels.extend(labels.numpy())
    
    accuracy = test_acc.result().numpy()
    print(f"Test Accuracy: {accuracy:.4f}")
    
    # 4. 绘制混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    
    # 获取关键词名称列表，按标签顺序排列
    class_names = [LABEL_KEYWORDS[i] for i in range(NUM_CLASSES)]
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'BNN Confusion Matrix (Accuracy: {accuracy:.4f})')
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
        f.write(f"Number of classes: {NUM_CLASSES}\n")
        f.write(f"Keyword mapping: {KEYWORD_LABELS}\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(cm))
    
    return accuracy, all_preds, all_labels

# ---------- 保存和加载关键词映射 ----------
def save_label_mapping():
    """保存关键词标签映射到文件"""
    mapping_file = os.path.join(CKPT, 'label_mapping.npy')
    np.save(mapping_file, {
        'KEYWORD_LABELS': KEYWORD_LABELS,
        'LABEL_KEYWORDS': LABEL_KEYWORDS,
        'NUM_CLASSES': NUM_CLASSES
    })
    print(f"[INFO] Saved label mapping to {mapping_file}")

def load_label_mapping():
    """从文件加载关键词标签映射"""
    global KEYWORD_LABELS, LABEL_KEYWORDS, NUM_CLASSES
    mapping_file = os.path.join(CKPT, 'label_mapping.npy')
    
    if os.path.exists(mapping_file):
        mapping = np.load(mapping_file, allow_pickle=True).item()
        KEYWORD_LABELS = mapping['KEYWORD_LABELS']
        LABEL_KEYWORDS = mapping['LABEL_KEYWORDS']
        NUM_CLASSES = mapping['NUM_CLASSES']
        print(f"[INFO] Loaded label mapping from {mapping_file}")
        print(f"[INFO] Number of classes: {NUM_CLASSES}")
        print(f"[INFO] Keyword mapping: {KEYWORD_LABELS}")
    else:
        print(f"[WARN] Label mapping file not found: {mapping_file}")

# ---------- 训练 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='./datasets/GSCD_-10dB/train', help='train folder containing noisy/ with keyword subdirectories')
    parser.add_argument('--test_dir', default='./datasets/GSCD_-10dB/test', help='test folder containing noisy/ with keyword subdirectories')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--mode', choices=['train', 'test'], default='train', 
                       help='mode: train or test')
    parser.add_argument('--weights', default='./bnn_10item_-10dB_weights/final.weights.h5', help='path to model weights for testing')
    args = parser.parse_args()

    if args.mode == 'train':
        if not args.data_dir:
            parser.error("--data_dir is required for training")
        
        # 1. 扫描数据集并确定类别数量
        pairs = scan_gscd(args.data_dir)
        
        # 保存标签映射
        save_label_mapping()
        
        train_pl, val_pl = train_test_split(pairs, test_size=0.2, random_state=42)
        train_ds = build_dataset([p[0] for p in train_pl], [p[2] for p in train_pl], True)
        val_ds = build_dataset([p[0] for p in val_pl], [p[2] for p in val_pl], False)

        # 2. 模型 - 使用动态的类别数量
        model = BNN_KWSclassifier(NUM_CLASSES)
        loss_ce = tf.keras.losses.SparseCategoricalCrossentropy()
        opt = tf.keras.optimizers.Adam(1e-4)
        train_acc = tf.metrics.SparseCategoricalAccuracy()
        val_acc = tf.metrics.SparseCategoricalAccuracy()
        writer = tf.summary.create_file_writer(LOGS)

        @tf.function
        def train_step(noisy_mfcc, lab):
            with tf.GradientTape() as tape:
                pred = model(noisy_mfcc, training=True)
                loss = loss_ce(lab, pred)
            grads = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            train_acc.update_state(lab, pred)
            return loss

        @tf.function
        def val_step(noisy_mfcc, lab):
            pred = model(noisy_mfcc, training=False)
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
            for noisy_mfcc, lab in train_ds:
                loss = train_step(noisy_mfcc, lab)
                train_loss += loss
                train_count += 1
            
            val_loss = 0
            val_count = 0
            for noisy_mfcc, lab in val_ds:
                loss = val_step(noisy_mfcc, lab)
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
        
        # 首先加载标签映射
        load_label_mapping()
        
        if NUM_CLASSES is None:
            raise ValueError("Label mapping not found. Please train the model first or provide label mapping.")
        
        # 测试模型
        test_model(args.test_dir, args.weights)

if __name__ == '__main__':
    main()