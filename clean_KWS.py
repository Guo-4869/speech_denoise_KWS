#!/usr/bin/env python3
"""
GSCD 目录结构适配版
仅KWS关键词识别网络（无MFCC增强）
仅使用clean音频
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
NUM_CLASSES = 10   # 根据你的关键词数量修改
CLASS_NAMES = ['left', 'right', 'up', 'down', 'yes', 'no', 'stop', 'go', 'on', 'off']  # 根据实际情况修改
BATCH = 32
EPOCHS = 100
CKPT = f'kws_clean_{NUM_CLASSES}item_weights'
LOGS = f'kws_clean_{NUM_CLASSES}item_logs'
TEST_RESULTS = f'kws_clean_{NUM_CLASSES}item_test_results'
os.makedirs(CKPT, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)
os.makedirs(TEST_RESULTS, exist_ok=True)

# ----------  reproducibility ----------
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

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
    """扫描训练数据集，支持多个关键词"""
    pairs = []
    
    # 获取所有关键词目录
    clean_base_dir = os.path.join(data_dir, 'clean')
    
    # 更详细的错误信息
    if not os.path.exists(data_dir):
        print(f"[ERROR] Data directory does not exist: {data_dir}")
        print(f"[INFO] Current working directory: {os.getcwd()}")
        print(f"[INFO] Creating directory structure...")
        
        # 创建目录结构
        os.makedirs(clean_base_dir, exist_ok=True)
        for keyword in CLASS_NAMES[:NUM_CLASSES]:
            keyword_dir = os.path.join(clean_base_dir, keyword)
            os.makedirs(keyword_dir, exist_ok=True)
            print(f"[INFO] Created directory: {keyword_dir}")
        
        print(f"[INFO] Please add your WAV files to the appropriate keyword directories.")
        raise ValueError(f"Data directory created but empty. Please add your data to: {data_dir}")
    
    if not os.path.exists(clean_base_dir):
        print(f"[ERROR] Missing clean directory in {data_dir}")
        print(f"[INFO] Creating clean directory...")
        os.makedirs(clean_base_dir, exist_ok=True)
        for keyword in CLASS_NAMES[:NUM_CLASSES]:
            keyword_dir = os.path.join(clean_base_dir, keyword)
            os.makedirs(keyword_dir, exist_ok=True)
        raise ValueError(f"Clean directory created but empty. Please add your data to: {clean_base_dir}")
    
    # 获取所有关键词（子目录名）
    try:
        keywords = [d for d in os.listdir(clean_base_dir) 
                   if os.path.isdir(os.path.join(clean_base_dir, d))]
    except Exception as e:
        raise ValueError(f"Cannot list contents of clean directory {clean_base_dir}: {e}")
    
    if not keywords:
        raise ValueError(f"No keyword subdirectories found in {clean_base_dir}")
    
    print(f"[INFO] Found keywords: {keywords}")
    
    # 创建关键词到标签的映射
    keyword_to_label = {keyword: idx for idx, keyword in enumerate(keywords)}
    
    for keyword in keywords:
        clean_dir = os.path.join(clean_base_dir, keyword)
        
        if not os.path.isdir(clean_dir):
            print(f"[WARN] Missing clean directory for {keyword}: {clean_dir}")
            continue

        # 获取所有干净音频文件
        try:
            clean_files = [os.path.join(clean_dir, f) 
                          for f in os.listdir(clean_dir) if f.lower().endswith('.wav')]
        except Exception as e:
            print(f"[ERROR] Cannot list files in {clean_dir}: {e}")
            continue
        
        if not clean_files:
            print(f"[WARN] No WAV files found in {clean_dir}")
            continue
        
        label = keyword_to_label[keyword]
        for clean_path in clean_files:
            pairs.append((clean_path, label))
        
        print(f"[INFO] {keyword}: found {len(clean_files)} clean files")
    
    if not pairs:
        raise ValueError(f"No valid training pairs found in {data_dir}")
    
    print(f"[INFO] Total clean files: {len(pairs)}")
    print(f"[INFO] Label mapping: {keyword_to_label}")
    return pairs, keyword_to_label

def scan_test_gscd(data_dir):
    """扫描测试数据集，支持多个关键词"""
    pairs = []
    
    # 获取所有关键词目录
    clean_base_dir = os.path.join(data_dir, 'clean')
    
    # 更详细的错误信息
    if not os.path.exists(data_dir):
        raise ValueError(f"Test data directory does not exist: {data_dir}")
    
    if not os.path.exists(clean_base_dir):
        raise ValueError(f"Missing clean directory in {data_dir}")
    
    # 获取所有关键词（子目录名）
    try:
        keywords = [d for d in os.listdir(clean_base_dir) 
                   if os.path.isdir(os.path.join(clean_base_dir, d))]
    except Exception as e:
        raise ValueError(f"Cannot list contents of clean directory {clean_base_dir}: {e}")
    
    if not keywords:
        raise ValueError(f"No keyword subdirectories found in {clean_base_dir}")
    
    print(f"[INFO] Found test keywords: {keywords}")
    
    # 创建关键词到标签的映射
    keyword_to_label = {keyword: idx for idx, keyword in enumerate(keywords)}
    
    for keyword in keywords:
        clean_dir = os.path.join(clean_base_dir, keyword)
        
        if not os.path.isdir(clean_dir):
            print(f"[WARN] Missing test directory for {keyword}: {clean_dir}")
            continue

        # 获取所有测试音频文件
        try:
            clean_files = [os.path.join(clean_dir, f) 
                          for f in os.listdir(clean_dir) if f.lower().endswith('.wav')]
        except Exception as e:
            print(f"[ERROR] Cannot list files in {clean_dir}: {e}")
            continue
        
        if not clean_files:
            print(f"[WARN] No WAV files found in {clean_dir}")
            continue
        
        label = keyword_to_label[keyword]
        for clean_path in clean_files:
            pairs.append((clean_path, label))
        
        print(f"[INFO] {keyword}: found {len(clean_files)} test files")
    
    if not pairs:
        raise ValueError(f"No valid test pairs found in {data_dir}")
    
    print(f"[INFO] Total test files: {len(pairs)}")
    print(f"[INFO] Test label mapping: {keyword_to_label}")
    return pairs, keyword_to_label

# ---------- 模型 ----------
class KWSclassifier(Model):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # 添加通道维度 (batch, time, mfcc) -> (batch, time, mfcc, 1)
        self.reshape = Reshape((-1, N_MFCC, 1))
        
        # 第一层卷积
        self.conv1 = Conv2D(10, (8, 4), use_bias=False, padding='same')
        self.bn1 = BatchNormalization(scale=False)
        self.relu1 = ReLU()
        
        # 深度可分离卷积
        self.dw_conv = DepthwiseConv2D((3, 3), use_bias=False, padding='same')
        self.bn2 = BatchNormalization(scale=False)
        self.relu2 = ReLU()
        
        # 逐点卷积
        self.pw_conv = Conv2D(10, (1, 1), use_bias=False, padding='same')
        self.bn3 = BatchNormalization(scale=False)
        self.relu3 = ReLU()
        
        # 最大池化
        self.pool = MaxPooling2D((3, 2))
        self.bn4 = BatchNormalization(scale=False)
        self.relu4 = ReLU()
        
        # 展平
        self.flatten = Flatten()
        
        # 全连接层 - 修改为支持多分类
        self.dense = Dense(num_classes, use_bias=False)  # 修改为NUM_CLASSES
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
    """在测试数据集上评估模型性能，支持多分类"""
    # 1. 扫描测试数据集
    test_pairs, label_mapping = scan_test_gscd(test_data_dir)
    
    # 反转标签映射，用于显示
    idx_to_keyword = {v: k for k, v in label_mapping.items()}
    class_names = [idx_to_keyword[i] for i in range(len(idx_to_keyword))]
    
    test_ds = build_test_dataset([p[0] for p in test_pairs], [p[1] for p in test_pairs])
    
    # 2. 创建并加载模型
    model = KWSclassifier()
    
    # 创建虚拟输入以构建模型
    for clean_mfcc, _ in test_ds.take(1):
        _ = model(clean_mfcc, training=False)
        break
    
    # 打印模型信息
    print("=" * 50)
    print("KWS Model Summary:")
    print("=" * 50)
    model.summary()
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
    parser.add_argument('--weights', default=f'./{CKPT}/final.weights.h5', help='path to model weights for testing')
    args = parser.parse_args()

    # 打印当前工作目录
    print(f"[INFO] Current working directory: {os.getcwd()}")
    
    if args.mode == 'train':
        if not args.data_dir:
            parser.error("--data_dir is required for training")
        
        # 1. 扫描数据集
        try:
            pairs, label_mapping = scan_gscd(args.data_dir)
            print(f"Training with {len(label_mapping)} keywords: {list(label_mapping.keys())}")
            
            train_pl, val_pl = train_test_split(pairs, test_size=0.2, random_state=42)
            train_ds = build_dataset([p[0] for p in train_pl], [p[1] for p in train_pl], True)
            val_ds = build_dataset([p[0] for p in val_pl], [p[1] for p in val_pl], False)
        except ValueError as e:
            print(f"[ERROR] {e}")
            return

        # 2. 模型
        model = KWSclassifier()
        loss_ce = tf.keras.losses.SparseCategoricalCrossentropy()
        opt = tf.keras.optimizers.Adam(1e-3)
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