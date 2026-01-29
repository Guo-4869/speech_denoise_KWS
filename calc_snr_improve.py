#!/usr/bin/env python3
"""
MFCC特征还原为时域音频并计算信噪比提升
修复版本
"""

import os
import numpy as np
import tensorflow as tf
import librosa
import soundfile as sf
from scipy import signal
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# ---------- 参数设置 ----------
SR = 16000
N_MFCC = 13
FRAME_LEN = 1024
FRAME_STEP = 512

def calculate_snr(clean_signal, noisy_signal):
    """
    计算信噪比(SNR)
    """
    # 确保信号长度一致
    min_len = min(len(clean_signal), len(noisy_signal))
    clean_signal = clean_signal[:min_len]
    noisy_signal = noisy_signal[:min_len]
    
    # 计算噪声
    noise = noisy_signal - clean_signal
    
    # 计算信号功率和噪声功率
    signal_power = np.mean(clean_signal ** 2)
    noise_power = np.mean(noise ** 2)
    
    # 避免除以零
    if noise_power == 0:
        return float('inf')
    
    # 计算SNR (dB)
    snr = 10 * np.log10(signal_power / noise_power)
    return snr

def mfcc_to_audio(mfcc_features, sr=SR, n_mfcc=13, n_fft=1024, hop_length=512):
    """
    将MFCC特征还原为时域音频
    注意：这是一个近似过程，因为MFCC丢失了相位信息
    """
    # MFCC转回mel频谱
    n_mels = 80  # 与提取MFCC时保持一致
    
    # 创建mel滤波器矩阵
    mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)
    inv_mel_basis = np.linalg.pinv(mel_basis)
    
    # 近似还原log-mel频谱 (使用伪逆)
    log_mel_approx = np.dot(inv_mel_basis, mfcc_features.T)
    
    # 还原mel频谱
    mel_spectrogram = np.exp(log_mel_approx)
    
    # 使用Griffin-Lim算法还原音频
    audio_reconstructed = librosa.feature.inverse.mel_to_audio(
        mel_spectrogram, 
        sr=sr, 
        n_fft=n_fft, 
        hop_length=hop_length,
        n_iter=32
    )
    
    return audio_reconstructed

def griffin_lim_from_mfcc(mfcc_features, sr=SR, n_fft=1024, hop_length=512, n_iter=50):
    """
    使用Griffin-Lim算法从MFCC特征重建音频
    """
    n_mels = 80
    
    # 创建mel滤波器矩阵
    mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)
    inv_mel_basis = np.linalg.pinv(mel_basis)
    
    # 近似还原mel频谱
    log_mel_approx = np.dot(inv_mel_basis, mfcc_features.T)
    mel_spectrogram = np.exp(log_mel_approx)
    
    # 使用Griffin-Lim算法
    stft_matrix = librosa.feature.inverse.mel_to_stft(
        mel_spectrogram, 
        sr=sr, 
        n_fft=n_fft, 
        power=2.0
    )
    
    # 随机初始化相位
    angles = np.exp(2j * np.pi * np.random.rand(*stft_matrix.shape))
    
    for i in range(n_iter):
        # 重建带相位的STFT
        stft_complex = stft_matrix * angles
        
        # 逆STFT得到音频
        y = librosa.istft(stft_complex, hop_length=hop_length)
        
        # 计算新的STFT
        stft_new = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
        
        # 更新相位，保持幅度
        angles = np.exp(1j * np.angle(stft_new))
    
    # 最终重建
    stft_complex = stft_matrix * angles
    audio_reconstructed = librosa.istft(stft_complex, hop_length=hop_length)
    
    return audio_reconstructed

def read_and_preprocess_audio(audio_path, target_length=SR):
    """
    读取并预处理音频
    """
    audio, sr = librosa.load(audio_path, sr=SR)
    
    # 固定长度
    if len(audio) > target_length:
        audio = audio[:target_length]
    else:
        padding = target_length - len(audio)
        audio = np.pad(audio, (0, padding))
    
    return audio

def extract_mfcc_features(audio, sr=SR, n_mfcc=13, n_fft=1024, hop_length=512):
    """
    提取MFCC特征
    """
    mfcc = librosa.feature.mfcc(
        y=audio, 
        sr=sr, 
        n_mfcc=n_mfcc, 
        n_fft=n_fft, 
        hop_length=hop_length
    )
    return mfcc

def evaluate_denoising_performance(clean_audio_path, noisy_audio_path, denoised_mfcc, output_dir="snr_results"):
    """
    评估去噪性能：计算SNR提升
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取原始音频
    clean_audio = read_and_preprocess_audio(clean_audio_path)
    noisy_audio = read_and_preprocess_audio(noisy_audio_path)
    
    # 从去噪后的MFCC重建音频
    print("正在从MFCC重建音频...")
    denoised_audio = griffin_lim_from_mfcc(denoised_mfcc.numpy())
    
    # 确保长度一致
    min_len = min(len(clean_audio), len(noisy_audio), len(denoised_audio))
    clean_audio = clean_audio[:min_len]
    noisy_audio = noisy_audio[:min_len]
    denoised_audio = denoised_audio[:min_len]
    
    # 计算SNR
    original_snr = calculate_snr(clean_audio, noisy_audio)
    enhanced_snr = calculate_snr(clean_audio, denoised_audio)
    snr_improvement = enhanced_snr - original_snr
    
    print(f"原始SNR: {original_snr:.2f} dB")
    print(f"增强后SNR: {enhanced_snr:.2f} dB")
    print(f"SNR提升: {snr_improvement:.2f} dB")
    
    # 保存重建的音频
    base_name = os.path.splitext(os.path.basename(noisy_audio_path))[0]
    sf.write(os.path.join(output_dir, f"{base_name}_clean.wav"), clean_audio, SR)
    sf.write(os.path.join(output_dir, f"{base_name}_noisy.wav"), noisy_audio, SR)
    sf.write(os.path.join(output_dir, f"{base_name}_denoised.wav"), denoised_audio, SR)
    
    # 绘制波形图
    plt.figure(figsize=(15, 10))
    
    plt.subplot(3, 1, 1)
    plt.plot(clean_audio)
    plt.title('Clean Audio')
    plt.xlabel('Sample')
    plt.ylabel('Amplitude')
    
    plt.subplot(3, 1, 2)
    plt.plot(noisy_audio, 'orange')
    plt.title(f'Noisy Audio (SNR: {original_snr:.2f} dB)')
    plt.xlabel('Sample')
    plt.ylabel('Amplitude')
    
    plt.subplot(3, 1, 3)
    plt.plot(denoised_audio, 'green')
    plt.title(f'Denoised Audio (SNR: {enhanced_snr:.2f} dB, Improvement: {snr_improvement:.2f} dB)')
    plt.xlabel('Sample')
    plt.ylabel('Amplitude')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{base_name}_comparison.png"), dpi=300, bbox_inches='tight')
    plt.show()
    
    return {
        'original_snr': original_snr,
        'enhanced_snr': enhanced_snr,
        'snr_improvement': snr_improvement,
        'clean_audio': clean_audio,
        'noisy_audio': noisy_audio,
        'denoised_audio': denoised_audio
    }

def batch_evaluate_denoiser(model, test_data_dir, num_samples=10, output_dir="snr_evaluation"):
    """
    批量评估去噪器性能 - 修复版本
    """
    # 直接从joint_quant导入需要的函数
    import sys
    import os
    # 添加当前目录到路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(current_dir)
    
    from joint_quant import scan_gscd, read_wave, extract_mfcc
    
    # 扫描测试数据
    pairs, label_mapping = scan_gscd(test_data_dir)
    
    print(f"找到 {len(pairs)} 个样本")
    
    # 修复：使用索引而不是直接选择多维数组
    if len(pairs) == 0:
        print("错误：没有找到测试样本")
        return []
    
    # 随机选择样本索引
    num_to_select = min(num_samples, len(pairs))
    selected_indices = np.random.choice(len(pairs), num_to_select, replace=False)
    selected_pairs = [pairs[i] for i in selected_indices]
    
    results = []
    
    for i, (noisy_path, clean_path, label) in enumerate(selected_pairs):
        print(f"\n处理样本 {i+1}/{len(selected_pairs)}: {os.path.basename(noisy_path)}")
        
        try:
            # 提取MFCC特征
            noisy_audio = read_wave(noisy_path)
            noisy_mfcc = extract_mfcc(noisy_audio)
            
            # 添加批次维度
            noisy_mfcc_batch = tf.expand_dims(noisy_mfcc, 0)
            
            # 通过去噪器
            pred, denoised_mfcc = model(noisy_mfcc_batch, training=False)
            
            # 移除批次维度
            denoised_mfcc = tf.squeeze(denoised_mfcc, 0)
            
            # 评估性能
            result = evaluate_denoising_performance(
                clean_path, 
                noisy_path, 
                denoised_mfcc, 
                output_dir
            )
            
            results.append(result)
            
        except Exception as e:
            print(f"处理样本 {noisy_path} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 统计结果
    if results:
        original_snrs = [r['original_snr'] for r in results]
        enhanced_snrs = [r['enhanced_snr'] for r in results]
        improvements = [r['snr_improvement'] for r in results]
        
        print(f"\n{'='*50}")
        print("批量评估结果统计")
        print(f"{'='*50}")
        print(f"处理样本数量: {len(results)}")
        print(f"平均原始SNR: {np.mean(original_snrs):.2f} ± {np.std(original_snrs):.2f} dB")
        print(f"平均增强SNR: {np.mean(enhanced_snrs):.2f} ± {np.std(enhanced_snrs):.2f} dB")
        print(f"平均SNR提升: {np.mean(improvements):.2f} ± {np.std(improvements):.2f} dB")
        print(f"最大SNR提升: {np.max(improvements):.2f} dB")
        print(f"最小SNR提升: {np.min(improvements):.2f} dB")
        
        # 绘制SNR提升统计图
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.boxplot([original_snrs, enhanced_snrs], labels=['Original', 'Enhanced'])
        plt.title('SNR Comparison')
        plt.ylabel('SNR (dB)')
        
        plt.subplot(1, 2, 2)
        plt.hist(improvements, bins=10, alpha=0.7, edgecolor='black')
        plt.axvline(np.mean(improvements), color='red', linestyle='--', label=f'Mean: {np.mean(improvements):.2f} dB')
        plt.title('SNR Improvement Distribution')
        plt.xlabel('SNR Improvement (dB)')
        plt.ylabel('Frequency')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'snr_statistics.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # 保存统计结果
        with open(os.path.join(output_dir, 'snr_summary.txt'), 'w') as f:
            f.write("SNR Evaluation Summary\n")
            f.write("=" * 50 + "\n")
            f.write(f"Number of samples: {len(results)}\n")
            f.write(f"Average original SNR: {np.mean(original_snrs):.2f} ± {np.std(original_snrs):.2f} dB\n")
            f.write(f"Average enhanced SNR: {np.mean(enhanced_snrs):.2f} ± {np.std(enhanced_snrs):.2f} dB\n")
            f.write(f"Average SNR improvement: {np.mean(improvements):.2f} ± {np.std(improvements):.2f} dB\n")
            f.write(f"Max SNR improvement: {np.max(improvements):.2f} dB\n")
            f.write(f"Min SNR improvement: {np.min(improvements):.2f} dB\n")
        
        return results
    else:
        print("没有成功处理的样本")
        return []

def main():
    """
    主函数：加载模型并评估SNR提升
    """
    import argparse
    import sys
    import os
    
    # 添加当前目录到路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(current_dir)
    
    from joint_quant import BinaryJointModel
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights_path', default='./bSE3+KWS_10item_0dB_weights_binaryNN/final.weights.h5' , help='Path to model weights')
    parser.add_argument('--test_dir', default='./datasets/test_10item_0dB', help='Test dataset directory')
    parser.add_argument('--num_samples', type=int, default=100, help='Number of samples to evaluate')
    parser.add_argument('--output_dir', default='snr_evaluation_results', help='Output directory for results')
    
    args = parser.parse_args()
    
    # 创建模型
    print("正在创建模型...")
    model = BinaryJointModel()
    
    # 构建模型（需要虚拟输入）
    dummy_input = tf.random.normal([1, 30, 13])  # 时间步长100，MFCC维度13
    _ = model(dummy_input, training=False)
    
    # 加载权重
    print(f"正在加载权重: {args.weights_path}")
    try:
        model.load_weights(args.weights_path)
        print("权重加载成功！")
    except Exception as e:
        print(f"权重加载失败: {e}")
        return
    
    # 批量评估
    print("开始评估去噪性能...")
    results = batch_evaluate_denoiser(
        model, 
        args.test_dir, 
        args.num_samples, 
        args.output_dir
    )
    
    print(f"\n评估完成！结果保存在: {args.output_dir}")

# 简单的测试函数
def test_single_sample():
    """
    测试单个样本
    """
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(current_dir)
    
    from joint_quant import BinaryJointModel, read_wave, extract_mfcc
    
    # 创建模型
    model = BinaryJointModel()
    dummy_input = tf.random.normal([1, 100, 13])
    _ = model(dummy_input, training=False)
    
    # 加载权重
    weights_path = './bSE3+KWS_10item_0dB_weights_binaryNN/final.weights.h5'
    model.load_weights(weights_path)
    
    # 测试单个文件
    test_dir = './datasets/test_10item_0dB'
    pairs, _ = scan_gscd(test_dir)
    
    if pairs:
        noisy_path, clean_path, label = pairs[0]
        print(f"测试样本: {os.path.basename(noisy_path)}")
        
        # 处理样本
        noisy_audio = read_wave(noisy_path)
        noisy_mfcc = extract_mfcc(noisy_audio)
        noisy_mfcc_batch = tf.expand_dims(noisy_mfcc, 0)
        
        pred, denoised_mfcc = model(noisy_mfcc_batch, training=False)
        denoised_mfcc = tf.squeeze(denoised_mfcc, 0)
        
        result = evaluate_denoising_performance(clean_path, noisy_path, denoised_mfcc)
        print(f"SNR提升: {result['snr_improvement']:.2f} dB")

if __name__ == '__main__':
    # 使用命令行参数
    main()
    
    # 或者取消注释下面这行来测试单个样本
    # test_single_sample()