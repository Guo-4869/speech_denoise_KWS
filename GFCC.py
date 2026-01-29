#!/usr/bin/env python3
"""
GFCC + 时频掩码学习的抗噪声关键词识别系统 - 轻量级PyTorch版本
"""
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
from scipy.fftpack import dct

# 设置中文字体 
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  
# # 用来正常显示中文标签 
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# ---------- 超参 ----------
SR = 16000
N_GFCC = 13
FRAME_LEN = 1024
FRAME_STEP = 512
NUM_CLASSES = 10
BATCH_SIZE = 32
EPOCHS = 50
ALPHA = 0.3
AUDIO_LENGTH = 16000
LEARNING_RATE = 1e-4

# ---------- 保存路径 ----------
CKPT = f'GFCC_MASK_{NUM_CLASSES}item_weights_light'
LOGS = f'GFCC_MASK_{NUM_CLASSES}item_logs_light'
TEST_RESULTS = f'GFCC_MASK_{NUM_CLASSES}item_test_results_light'

os.makedirs(CKPT, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)
os.makedirs(TEST_RESULTS, exist_ok=True)

# ---------- 可复现性 ----------
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

# ---------- 设备设置 ----------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# ---------- 简化的Gammatone滤波器组 ----------
class LightGammatoneFilterbank:
    def __init__(self, sr=16000, n_filters=40, low_freq=80, high_freq=7600):  # 减少滤波器数量
        self.sr = sr
        self.n_filters = n_filters
        self.low_freq = low_freq
        self.high_freq = high_freq
        
    def erb_space(self):
        """简化的ERB尺度转换"""
        # 使用对数尺度替代复杂的ERB计算
        low_mel = 2595 * np.log10(1 + self.low_freq / 700)
        high_mel = 2595 * np.log10(1 + self.high_freq / 700)
        mel_centers = np.linspace(low_mel, high_mel, self.n_filters)
        freq_centers = 700 * (10**(mel_centers / 2595) - 1)
        return freq_centers
    
    def create_filterbank(self, fft_size=512):
        """创建简化的Gammatone滤波器组"""
        freq_centers = self.erb_space()
        filterbank = []
        
        for fc in freq_centers:
            # 简化的三角滤波器
            freqs = np.linspace(0, self.sr//2, fft_size//2 + 1)
            lower = fc * 0.8
            upper = fc * 1.2
            
            # 三角滤波器响应
            filter_response = np.zeros_like(freqs)
            for i, f in enumerate(freqs):
                if lower <= f <= fc:
                    filter_response[i] = (f - lower) / (fc - lower)
                elif fc < f <= upper:
                    filter_response[i] = (upper - f) / (upper - fc)
            
            filterbank.append(filter_response)
        
        return np.array(filterbank), freq_centers

# ---------- GFCC特征提取 ----------
def extract_gfcc(audio, n_gfcc=N_GFCC):
    """提取GFCC特征"""
    if len(audio) > AUDIO_LENGTH:
        audio = audio[:AUDIO_LENGTH]
    elif len(audio) < AUDIO_LENGTH:
        audio = np.pad(audio, (0, AUDIO_LENGTH - len(audio)))
    
    try:
        # 计算STFT
        frames = librosa.util.frame(audio, frame_length=FRAME_LEN, hop_length=FRAME_STEP)
        stft = np.fft.rfft(frames, axis=0)
        magnitude_spectrum = np.abs(stft)
        
        # 创建简化的Gammatone滤波器组
        gfbank = LightGammatoneFilterbank(sr=SR, n_filters=40)  # 减少滤波器数量
        gammatone_filters, _ = gfbank.create_filterbank(fft_size=FRAME_LEN)
        
        # 应用Gammatone滤波器组
        gammatone_spectrum = np.dot(magnitude_spectrum.T, gammatone_filters.T)
        
        # 压缩动态范围
        gammatone_spectrum = np.log(gammatone_spectrum + 1e-6)
        
        # 计算GFCC
        gfcc = dct(gammatone_spectrum, type=2, axis=1, norm='ortho')[:, :n_gfcc]
        
        return gfcc.astype(np.float32)
    
    except Exception as e:
        print(f"GFCC提取错误: {e}")
        time_frames = (AUDIO_LENGTH - FRAME_LEN) // FRAME_STEP + 1
        return np.zeros((time_frames, n_gfcc), dtype=np.float32)

# ---------- 轻量级时频掩码网络 ----------
class LightTimeFrequencyMask(nn.Module):
    def __init__(self, freq_bins=N_GFCC):
        super().__init__()
        
        # 极简编码器-解码器
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, (3, 3), padding=(1, 1)),  # 减少通道数
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 8, (3, 3), padding=(1, 1)),  # 进一步减少
            nn.BatchNorm2d(8),
            nn.ReLU(),
        )
        
        self.decoder = nn.Sequential(
            nn.Conv2d(8, 16, (3, 3), padding=(1, 1)),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 1, (1, 1)),
            nn.Sigmoid(),
        )
        
    def forward(self, x):
        encoded = self.encoder(x)
        mask = self.decoder(encoded)
        enhanced = x * mask
        return enhanced, mask

# ---------- 轻量级特征增强网络 ----------
class LightFeatureEnhancer(nn.Module):
    def __init__(self, input_dim=N_GFCC, output_dim=N_GFCC):
        super().__init__()
        
        # 使用GRU替代LSTM，减少参数
        self.gru = nn.GRU(input_dim, 32, batch_first=True, bidirectional=False)  # 单方向，减少单元数
        
        # 简化的卷积层
        self.conv1d = nn.Sequential(
            nn.Conv1d(32, 16, 3, padding=1),  # 减少通道数
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, output_dim, 1),
        )
        
        # 残差连接
        self.residual_conv = nn.Conv1d(input_dim, output_dim, 1)
        
    def forward(self, x):
        # x: (batch, time, features)
        residual = self.residual_conv(x.transpose(1, 2)).transpose(1, 2)
        
        # GRU处理
        gru_out, _ = self.gru(x)  # (batch, time, 32)
        
        # 卷积处理
        x = gru_out.transpose(1, 2)  # (batch, 32, time)
        x = self.conv1d(x)
        x = x.transpose(1, 2)  # (batch, time, features)
        
        # 残差连接
        enhanced = x + residual
        return enhanced

# ---------- 轻量级分类网络 ----------
class LightGFCCClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        
        # 极简卷积特征提取
        self.conv_layers = nn.Sequential(
            # (batch, 1, time, gfcc)
            nn.Conv2d(1, 16, (3, 3), padding=(1, 1)),  # 减少通道数
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            
            nn.Conv2d(16, 32, (3, 3), padding=(1, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            
            nn.Conv2d(32, 64, (3, 3), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        
        # 简化的分类头
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),  # 减少神经元数量
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )
    
    def forward(self, x):
        features = self.conv_layers(x)
        predictions = self.classifier(features)
        return predictions

# ---------- 完整的轻量级联合模型 ----------
class LightGFCCMaskJointModel(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.feature_enhancer = LightFeatureEnhancer()
        self.time_freq_mask = LightTimeFrequencyMask()
        self.classifier = LightGFCCClassifier(num_classes)
        
    def forward(self, noisy_audio, clean_audio=None):
        batch_size = len(noisy_audio)
        
        # 提取GFCC特征
        noisy_gfcc_list = []
        clean_gfcc_list = []
        
        for i in range(batch_size):
            try:
                noisy_audio_data, _ = librosa.load(noisy_audio[i], sr=SR)
                noisy_gfcc = extract_gfcc(noisy_audio_data)
                noisy_gfcc_list.append(noisy_gfcc)
                
                if clean_audio is not None:
                    clean_audio_data, _ = librosa.load(clean_audio[i], sr=SR)
                    clean_gfcc = extract_gfcc(clean_audio_data)
                    clean_gfcc_list.append(clean_gfcc)
            except Exception as e:
                print(f"处理音频文件错误 {noisy_audio[i]}: {e}")
                time_frames = (AUDIO_LENGTH - FRAME_LEN) // FRAME_STEP + 1
                noisy_gfcc_list.append(np.zeros((time_frames, N_GFCC), dtype=np.float32))
                if clean_audio is not None:
                    clean_gfcc_list.append(np.zeros((time_frames, N_GFCC), dtype=np.float32))
        
        # 转换为张量
        noisy_gfcc_tensor = torch.tensor(np.array(noisy_gfcc_list), device=device)
        
        if clean_audio is not None:
            clean_gfcc_tensor = torch.tensor(np.array(clean_gfcc_list), device=device)
        else:
            clean_gfcc_tensor = None
        
        # 特征增强
        enhanced_gfcc = self.feature_enhancer(noisy_gfcc_tensor)
        
        # 准备时频掩码输入
        gfcc_4d = enhanced_gfcc.unsqueeze(1)  # (batch, 1, time, gfcc)
        
        # 应用时频掩码
        final_features, mask = self.time_freq_mask(gfcc_4d)
        
        # 分类
        predictions = self.classifier(final_features)
        
        if clean_audio is not None:
            return predictions, enhanced_gfcc, clean_gfcc_tensor
        else:
            return predictions

# ---------- 计算参数量 ----------
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ---------- 数据集类 ----------
class AudioDataset(Dataset):
    def __init__(self, pairs, is_training=True):
        self.pairs = pairs
        self.is_training = is_training
        
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        if self.is_training:
            noisy_path, clean_path, label = self.pairs[idx]
            return noisy_path, clean_path, label
        else:
            noisy_path, label = self.pairs[idx]
            return noisy_path, label

# ---------- 数据集扫描函数 ----------
def scan_gscd(data_dir):
    """扫描训练数据集，支持多个关键词"""
    pairs = []
    
    clean_base_dir = os.path.join(data_dir, 'clean')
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
def train_model(model, train_loader, val_loader, optimizer, criterion_ce, criterion_mse, epochs):
    """训练模型"""
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    for epoch in range(1, epochs + 1):
        # 训练阶段
        model.train()
        train_total_loss = 0
        train_ce_loss = 0
        train_mse_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (noisy_paths, clean_paths, labels) in enumerate(train_loader):
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            predictions, enhanced_gfcc, clean_gfcc = model(noisy_paths, clean_paths)
            
            ce_loss = criterion_ce(predictions, labels)
            mse_loss = criterion_mse(enhanced_gfcc, clean_gfcc)
            total_loss = (1 - ALPHA) * ce_loss + ALPHA * mse_loss
            
            total_loss.backward()
            optimizer.step()
            
            train_total_loss += total_loss.item()
            train_ce_loss += ce_loss.item()
            train_mse_loss += mse_loss.item()
            
            _, predicted = predictions.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            if batch_idx % 20 == 0:  # 减少打印频率
                print(f'Epoch: {epoch} [{batch_idx * len(labels)}/{len(train_loader.dataset)} '
                      f'({100. * batch_idx / len(train_loader):.0f}%)]\t'
                      f'Loss: {total_loss.item():.6f}')
        
        # 验证阶段
        model.eval()
        val_total_loss = 0
        val_ce_loss = 0
        val_mse_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for noisy_paths, clean_paths, labels in val_loader:
                labels = labels.to(device)
                
                predictions, enhanced_gfcc, clean_gfcc = model(noisy_paths, clean_paths)
                
                ce_loss = criterion_ce(predictions, labels)
                mse_loss = criterion_mse(enhanced_gfcc, clean_gfcc)
                total_loss = (1 - ALPHA) * ce_loss + ALPHA * mse_loss
                
                val_total_loss += total_loss.item()
                val_ce_loss += ce_loss.item()
                val_mse_loss += mse_loss.item()
                
                _, predicted = predictions.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        # 计算准确率
        train_acc = 100. * train_correct / train_total
        val_acc = 100. * val_correct / val_total
        
        train_losses.append(train_total_loss / len(train_loader))
        val_losses.append(val_total_loss / len(val_loader))
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        print(f'Epoch: {epoch}')
        print(f'训练损失: {train_total_loss/len(train_loader):.4f}, '
              f'准确率: {train_acc:.2f}%')
        print(f'验证损失: {val_total_loss/len(val_loader):.4f}, '
              f'准确率: {val_acc:.2f}%')
        print('-' * 40)
        
        # 每20个epoch保存一次
        if epoch % 20 == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_total_loss / len(train_loader),
                'val_loss': val_total_loss / len(val_loader),
                'train_acc': train_acc,
                'val_acc': val_acc
            }
            torch.save(checkpoint, os.path.join(CKPT, f'epoch_{epoch:03d}.pth'))
    
    # 保存最终模型
    torch.save(model.state_dict(), os.path.join(CKPT, 'final_model.pth'))
    
    # 绘制训练曲线
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='训练损失')
    plt.plot(val_losses, label='验证损失')
    plt.title('训练和验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='训练准确率')
    plt.plot(val_accs, label='验证准确率')
    plt.title('训练和验证准确率')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(LOGS, 'training_history.png'))
    plt.show()
    
    return model

# ---------- 测试函数 ----------
def test_model(model, test_loader, label_mapping):
    """测试模型"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for noisy_paths, labels in test_loader:
            labels = labels.to(device)
            
            predictions = model(noisy_paths)
            
            _, predicted = predictions.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = 100. * np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_preds)
    print(f'测试准确率: {accuracy:.2f}%')
    
    idx_to_keyword = {v: k for k, v in label_mapping.items()}
    class_names = [idx_to_keyword[i] for i in range(len(idx_to_keyword))]
    
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title(f'混淆矩阵 (准确率: {accuracy:.2f}%)')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(TEST_RESULTS, 'gfcc_mask_confusion_matrix.png'))
    plt.show()
    
    report = classification_report(all_labels, all_preds, target_names=class_names)
    print("分类报告:")
    print(report)
    
    with open(os.path.join(TEST_RESULTS, 'gfcc_mask_test_results.txt'), 'w') as f:
        f.write(f"测试准确率: {accuracy:.2f}%\n\n")
        f.write("标签映射:\n")
        for keyword, idx in label_mapping.items():
            f.write(f"  {keyword}: {idx}\n")
        f.write("\n分类报告:\n")
        f.write(report)
        f.write("\n\n混淆矩阵:\n")
        f.write(str(cm))
    
    return accuracy, all_preds, all_labels



# ---------- 测试函数（增加特征可视化） ----------
def test_model_with_visualization(model, test_loader, label_mapping):
    """测试模型并展示GFCC特征降噪前后对比"""
    model.eval()
    all_preds = []
    all_labels = []
    
    # 创建可视化目录
    vis_dir = os.path.join(TEST_RESULTS, 'feature_visualization')
    os.makedirs(vis_dir, exist_ok=True)
    
    # 存储特征对比数据
    feature_comparisons = []
    
    with torch.no_grad():
        for batch_idx, (noisy_paths, labels) in enumerate(test_loader):
            labels = labels.to(device)
            
            # 获取模型中间特征
            batch_size = len(noisy_paths)
            
            # 提取原始GFCC特征
            noisy_gfcc_list = []
            for i in range(batch_size):
                try:
                    noisy_audio_data, _ = librosa.load(noisy_paths[i], sr=SR)
                    noisy_gfcc = extract_gfcc(noisy_audio_data)
                    noisy_gfcc_list.append(noisy_gfcc)
                except Exception as e:
                    print(f"处理音频文件错误 {noisy_paths[i]}: {e}")
                    time_frames = (AUDIO_LENGTH - FRAME_LEN) // FRAME_STEP + 1
                    noisy_gfcc_list.append(np.zeros((time_frames, N_GFCC), dtype=np.float32))
            
            noisy_gfcc_tensor = torch.tensor(np.array(noisy_gfcc_list), device=device)
            
            # 通过模型获取增强后的特征
            enhanced_gfcc = model.feature_enhancer(noisy_gfcc_tensor)
            
            # 应用时频掩码
            gfcc_4d = enhanced_gfcc.unsqueeze(1)
            final_features, mask = model.time_freq_mask(gfcc_4d)
            
            # 分类预测
            predictions = model.classifier(final_features)
            
            _, predicted = predictions.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # 每批次选择几个样本进行可视化
            if batch_idx < 3:  # 只可视化前3个批次
                for i in range(min(2, batch_size)):  # 每个批次选2个样本
                    feature_comparisons.append({
                        'noisy_gfcc': noisy_gfcc_tensor[i].cpu().numpy(),
                        'enhanced_gfcc': enhanced_gfcc[i].cpu().numpy(),
                        'final_features': final_features[i, 0].cpu().numpy(),  # 移除通道维度
                        'mask': mask[i, 0].cpu().numpy(),
                        'predicted': predicted[i].item(),
                        'true_label': labels[i].item(),
                        'audio_path': noisy_paths[i]
                    })
    
    # 生成特征对比可视化
    visualize_feature_comparisons(feature_comparisons, label_mapping, vis_dir)
    
    # 原有测试结果计算
    accuracy = 100. * np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_preds)
    print(f'测试准确率: {accuracy:.2f}%')
    
    # 原有混淆矩阵和分类报告
    idx_to_keyword = {v: k for k, v in label_mapping.items()}
    class_names = [idx_to_keyword[i] for i in range(len(idx_to_keyword))]
    
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title(f'混淆矩阵 (准确率: {accuracy:.2f}%)')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(TEST_RESULTS, 'gfcc_mask_confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    report = classification_report(all_labels, all_preds, target_names=class_names)
    print("分类报告:")
    print(report)
    
    # 保存测试结果
    with open(os.path.join(TEST_RESULTS, 'gfcc_mask_test_results.txt'), 'w') as f:
        f.write(f"测试准确率: {accuracy:.2f}%\n\n")
        f.write("标签映射:\n")
        for keyword, idx in label_mapping.items():
            f.write(f"  {keyword}: {idx}\n")
        f.write("\n分类报告:\n")
        f.write(report)
        f.write("\n\n混淆矩阵:\n")
        f.write(str(cm))
    
    return accuracy, all_preds, all_labels

# ---------- 特征对比可视化函数 ----------
def visualize_feature_comparisons(feature_comparisons, label_mapping, save_dir):
    """可视化GFCC特征降噪前后对比"""
    
    idx_to_keyword = {v: k for k, v in label_mapping.items()}
    
    for i, comp in enumerate(feature_comparisons[:6]):  # 最多显示6个样本
        plt.figure(figsize=(15, 10))
        
        # 子图1: 原始噪声GFCC特征
        plt.subplot(2, 2, 1)
        plt.imshow(comp['noisy_gfcc'].T, aspect='auto', origin='lower', cmap='viridis')
        plt.colorbar(label='幅度')
        plt.title('原始噪声GFCC特征')
        plt.xlabel('时间帧')
        plt.ylabel('GFCC系数')
        
        # 子图2: 增强后的GFCC特征
        plt.subplot(2, 2, 2)
        plt.imshow(comp['enhanced_gfcc'].T, aspect='auto', origin='lower', cmap='viridis')
        plt.colorbar(label='幅度')
        plt.title('特征增强后GFCC')
        plt.xlabel('时间帧')
        plt.ylabel('GFCC系数')
        
        # 子图3: 时频掩码
        plt.subplot(2, 2, 3)
        plt.imshow(comp['mask'].T, aspect='auto', origin='lower', cmap='hot')
        plt.colorbar(label='掩码权重')
        plt.title('时频掩码')
        plt.xlabel('时间帧')
        plt.ylabel('GFCC系数')
        
        # 子图4: 最终特征
        plt.subplot(2, 2, 4)
        plt.imshow(comp['final_features'].T, aspect='auto', origin='lower', cmap='viridis')
        plt.colorbar(label='幅度')
        plt.title('最终增强GFCC特征')
        plt.xlabel('时间帧')
        plt.ylabel('GFCC系数')
        
        # 添加标题信息
        audio_name = os.path.basename(comp['audio_path'])
        true_label = idx_to_keyword[comp['true_label']]
        pred_label = idx_to_keyword[comp['predicted']]
        correct = "✓" if comp['true_label'] == comp['predicted'] else "✗"
        
        plt.suptitle(f'样本 {i+1}: {audio_name}\n'
                    f'真实: {true_label} | 预测: {pred_label} {correct}', 
                    fontsize=14, y=1.02)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'feature_comparison_{i+1}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    # 创建特征差异统计图
    plt.figure(figsize=(12, 8))
    
    # 计算特征差异
    differences = []
    for comp in feature_comparisons:
        diff = np.mean(np.abs(comp['final_features'] - comp['noisy_gfcc']))
        differences.append(diff)
    
    plt.subplot(2, 2, 1)
    plt.hist(differences, bins=20, alpha=0.7, color='skyblue')
    plt.xlabel('平均特征变化幅度')
    plt.ylabel('频次')
    plt.title('特征增强幅度分布')
    
    # 显示特征维度变化
    plt.subplot(2, 2, 2)
    sample_idx = 0
    time_frames = len(feature_comparisons[sample_idx]['noisy_gfcc'])
    time_axis = np.arange(time_frames)
    
    for coeff in range(min(3, N_GFCC)):  # 显示前3个GFCC系数
        plt.plot(time_axis, feature_comparisons[sample_idx]['noisy_gfcc'][:, coeff], 
                label=f'原始 GFCC-{coeff}', alpha=0.7)
        plt.plot(time_axis, feature_comparisons[sample_idx]['final_features'][:, coeff], 
                label=f'增强 GFCC-{coeff}', alpha=0.7)
    
    plt.xlabel('时间帧')
    plt.ylabel('GFCC系数值')
    plt.title('GFCC系数时序变化对比')
    plt.legend()
    
    # 显示掩码统计
    plt.subplot(2, 2, 3)
    mask_values = np.concatenate([comp['mask'].flatten() for comp in feature_comparisons])
    plt.hist(mask_values, bins=50, alpha=0.7, color='orange')
    plt.xlabel('掩码权重值')
    plt.ylabel('频次')
    plt.title('时频掩码权重分布')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'feature_statistics.png'), 
               dpi=300, bbox_inches='tight')
    plt.show()

# ---------- 主函数 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='./datasets/train_10item_0dB', 
                       help='train folder containing clean/ and noisy/')
    parser.add_argument('--test_dir', default='./datasets/test_10item_0dB', 
                       help='test folder containing noisy/ with keyword subdirectories')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--mode', choices=['train', 'test','test_display'], default='test_display', 
                       help='mode: train or test')
    parser.add_argument('--weights', default='./GFCC_MASK_10item_weights_light/final_model.pth',help='path to model weights for testing')
    
    args = parser.parse_args()

    if args.mode == 'train':
        if not args.data_dir:
            parser.error("--data_dir is required for training")
        
        # 扫描数据集
        pairs, label_mapping = scan_gscd(args.data_dir)
        print(f"Training with {len(label_mapping)} keywords: {list(label_mapping.keys())}")
        
        train_pairs, val_pairs = train_test_split(pairs, test_size=0.2, random_state=42)
        
        # 创建数据加载器
        train_dataset = AudioDataset(train_pairs, is_training=True)
        val_dataset = AudioDataset(val_pairs, is_training=True)
        
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=1)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=1)
        
        # 创建模型
        model = LightGFCCMaskJointModel().to(device)
        
        # 计算参数量
        total_params = count_parameters(model)
        print(f"模型总参数量: {total_params:,}")
        
        # 损失函数和优化器
        criterion_ce = nn.CrossEntropyLoss()
        criterion_mse = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        
        print("开始训练轻量级GFCC+时频掩码模型...")
        print(f"训练样本: {len(train_pairs)}")
        print(f"验证样本: {len(val_pairs)}")
        
        # 训练模型
        model = train_model(model, train_loader, val_loader, optimizer, criterion_ce, criterion_mse, args.epochs)
        print("训练完成!")
        
    # elif args.mode == 'test':
    #     if not args.test_dir or not args.weights:
    #         parser.error("--test_dir and --weights are required for testing")
        
    #     # 扫描测试数据
    #     test_pairs, label_mapping = scan_test_gscd(args.test_dir)
        
    #     # 创建数据加载器
    #     test_dataset = AudioDataset(test_pairs, is_training=False)
    #     test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=1)
        
    #     # 创建并加载模型
    #     model = LightGFCCMaskJointModel().to(device)
    #     model.load_state_dict(torch.load(args.weights, map_location=device))
    #     print(f"加载权重: {args.weights}")
        
    #     # 计算参数量
    #     total_params = count_parameters(model)
    #     print(f"模型总参数量: {total_params:,}")
        
    #     # 测试模型
    #     test_model(model, test_loader, label_mapping)

    elif args.mode == 'test_display':
        if not args.test_dir or not args.weights:
            parser.error("--test_dir and --weights are required for testing")
        
        # 扫描测试数据
        test_pairs, label_mapping = scan_test_gscd(args.test_dir)
        
        # 创建数据加载器
        test_dataset = AudioDataset(test_pairs, is_training=False)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=1)
        
        # 创建并加载模型
        model = LightGFCCMaskJointModel().to(device)
        model.load_state_dict(torch.load(args.weights, map_location=device))
        print(f"加载权重: {args.weights}")
        
        # 计算参数量
        total_params = count_parameters(model)
        print(f"模型总参数量: {total_params:,}")
        
        # 使用增强的测试函数（包含可视化）
        test_model_with_visualization(model, test_loader, label_mapping)

if __name__ == '__main__':
    main()