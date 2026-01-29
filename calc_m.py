#!/usr/bin/env python3
"""
优化版的MFCC到音频恢复及语音质量评估工具
增加超时控制和进度显示
"""

import os
import numpy as np
import tensorflow as tf
import librosa
import scipy.fftpack as fft
from scipy import signal
import matplotlib.pyplot as plt
import threading
import time
import warnings
warnings.filterwarnings('ignore')

# 尝试导入质量评估库，如果不可用则提供备用方案
try:
    from pypesq import pesq
    PESQ_AVAILABLE = False
except ImportError:
    print("警告: 未找到pypesq，PESQ计算将使用备用方法")
    PESQ_AVAILABLE = False

try:
    from pystoi import stoi
    STOI_AVAILABLE = True
except ImportError:
    print("警告: 未找到pystoi，STOI计算将使用备用方法")
    STOI_AVAILABLE = False

# ---------- 超时控制装饰器 ----------

def timeout(seconds=10):
    def decorator(func):
        def wrapper(*args, **kwargs):
            result = [None]
            exception = [None]
            
            def target():
                try:
                    result[0] = func(*args, **kwargs)
                except Exception as e:
                    exception[0] = e
            
            thread = threading.Thread(target=target)
            thread.daemon = True
            thread.start()
            thread.join(seconds)
            
            if thread.is_alive():
                print(f"  {func.__name__} 计算超时，使用默认值")
                return None
            elif exception[0] is not None:
                print(f"  {func.__name__} 计算错误: {exception[0]}")
                return None
            else:
                return result[0]
        return wrapper
    return decorator

# ---------- MFCC到音频恢复函数（保持不变） ----------

def create_dct_matrix(n_filters, n_input):
    """创建DCT矩阵替代librosa.filters.dct"""
    return fft.dct(np.eye(n_input), type=2, axis=0, norm='ortho')[:n_filters]

def mfcc_to_melspectrogram(mfcc, sr=16000, n_mels=80, n_mfcc=10, fmin=80, fmax=7600):
    """将MFCC转换回Mel频谱图"""
    if tf.is_tensor(mfcc):
        mfcc = mfcc.numpy()
    
    if mfcc.shape[0] == n_mfcc:
        mfcc = mfcc.T
    
    dct_matrix = create_dct_matrix(n_mfcc, n_mels)
    log_mel = np.dot(mfcc, dct_matrix)
    mel_spectrogram = np.exp(log_mel)
    
    return mel_spectrogram.T

def melspectrogram_to_audio(mel_spectrogram, sr=16000, n_fft=1024, hop_length=512, n_iter=50):
    """将Mel频谱图转换为音频信号"""
    mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=mel_spectrogram.shape[0], 
                                   fmin=80, fmax=7600)
    inv_mel_basis = np.linalg.pinv(mel_basis)
    magnitude_spectrogram = np.dot(inv_mel_basis, mel_spectrogram)
    
    audio_reconstructed = griffin_lim(magnitude_spectrogram, n_fft=n_fft, 
                                    hop_length=hop_length, n_iter=n_iter)
    return audio_reconstructed

def griffin_lim(magnitude_spectrogram, n_fft=1024, hop_length=512, n_iter=50):
    """Griffin-Lim算法从幅度频谱重建音频"""
    angles = np.exp(2j * np.pi * np.random.rand(*magnitude_spectrogram.shape))
    magnitude_spectrogram = np.maximum(magnitude_spectrogram, 0)
    
    for i in range(n_iter):
        complex_spectrogram = magnitude_spectrogram * angles
        audio = librosa.istft(complex_spectrogram, hop_length=hop_length, 
                             win_length=n_fft, window='hann')
        
        if len(audio) < hop_length:
            return audio
        
        stft_matrix = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length, 
                                 win_length=n_fft, window='hann')
        
        if stft_matrix.shape != magnitude_spectrogram.shape:
            min_freq = min(stft_matrix.shape[0], magnitude_spectrogram.shape[0])
            min_time = min(stft_matrix.shape[1], magnitude_spectrogram.shape[1])
            stft_matrix = stft_matrix[:min_freq, :min_time]
            magnitude_spectrogram = magnitude_spectrogram[:min_freq, :min_time]
            angles = angles[:min_freq, :min_time]
        
        angles = np.exp(1j * np.angle(stft_matrix))
    
    return audio

def mfcc_to_audio(mfcc_features, sr=16000, n_mels=80, n_fft=1024, hop_length=512, n_mfcc=10, n_iter=50):
    """将MFCC特征恢复为音频信号"""
    try:
        mel_spectrogram = mfcc_to_melspectrogram(mfcc_features, sr=sr, n_mels=n_mels, n_mfcc=n_mfcc)
        audio = melspectrogram_to_audio(mel_spectrogram, sr=sr, n_fft=n_fft, 
                                      hop_length=hop_length, n_iter=n_iter)
        return audio
    except Exception as e:
        print(f"MFCC到音频转换错误: {e}")
        return np.zeros(16000)

# ---------- 优化的语音质量评估指标 ----------

def calculate_snr(clean_audio, processed_audio):
    """计算信噪比(SNR)"""
    clean_audio = clean_audio.flatten().astype(np.float64)
    processed_audio = processed_audio.flatten().astype(np.float64)
    
    min_len = min(len(clean_audio), len(processed_audio))
    if min_len == 0:
        return 0.0
        
    clean_audio = clean_audio[:min_len]
    processed_audio = processed_audio[:min_len]
    
    clean_audio = clean_audio - np.mean(clean_audio)
    processed_audio = processed_audio - np.mean(processed_audio)
    
    noise = processed_audio - clean_audio
    signal_power = np.mean(clean_audio ** 2)
    noise_power = np.mean(noise ** 2)
    
    if noise_power < 1e-10 or signal_power < 1e-10:
        return 0.0
    
    return 10 * np.log10(signal_power / noise_power)

def calculate_sdr(clean_audio, processed_audio):
    """计算信噪失真比(SDR)"""
    clean_audio = clean_audio.flatten().astype(np.float64)
    processed_audio = processed_audio.flatten().astype(np.float64)
    
    min_len = min(len(clean_audio), len(processed_audio))
    if min_len == 0:
        return 0.0
        
    clean_audio = clean_audio[:min_len]
    processed_audio = processed_audio[:min_len]
    
    clean_audio = clean_audio - np.mean(clean_audio)
    processed_audio = processed_audio - np.mean(processed_audio)
    
    target_energy = np.sum(clean_audio ** 2)
    error_signal = processed_audio - clean_audio
    error_energy = np.sum(error_signal ** 2)
    
    if error_energy < 1e-10 or target_energy < 1e-10:
        return 0.0
    
    return 10 * np.log10(target_energy / error_energy)

@timeout(25)  # 15秒超时
def calculate_pesq_safe(clean_audio, processed_audio, sr=16000):
    """安全的PESQ计算（带超时控制）"""
    if not PESQ_AVAILABLE:
        # 备用PESQ估计
        snr = calculate_snr(clean_audio, processed_audio)
        return max(1.0, min(4.5, 1.0 + snr / 20.0))
    
    try:
        clean_audio = clean_audio.flatten().astype(np.float64)
        processed_audio = processed_audio.flatten().astype(np.float64)
        
        min_len = min(len(clean_audio), len(processed_audio))
        if min_len < 1600:  # 至少0.1秒
            return 1.0
            
        clean_audio = clean_audio[:min_len]
        processed_audio = processed_audio[:min_len]
        
        clean_audio = clean_audio / (np.max(np.abs(clean_audio)) + 1e-8)
        processed_audio = processed_audio / (np.max(np.abs(processed_audio)) + 1e-8)
        
        if sr != 16000:
            clean_audio = librosa.resample(clean_audio, orig_sr=sr, target_sr=16000)
            processed_audio = librosa.resample(processed_audio, orig_sr=sr, target_sr=16000)
        
        pesq_score = pesq(clean_audio, processed_audio, 16000)
        return max(1.0, min(4.5, pesq_score))
    except Exception as e:
        print(f"  PESQ计算错误: {e}")
        return 1.0

@timeout(10)  # 10秒超时
def calculate_stoi_safe(clean_audio, processed_audio, sr=16000):
    """安全的STOI计算（带超时控制）"""
    if not STOI_AVAILABLE:
        # 备用STOI估计
        correlation = np.corrcoef(clean_audio.flatten(), processed_audio.flatten())[0, 1]
        return max(0.0, min(1.0, (correlation + 1) / 2))
    
    try:
        clean_audio = clean_audio.flatten().astype(np.float64)
        processed_audio = processed_audio.flatten().astype(np.float64)
        
        min_len = min(len(clean_audio), len(processed_audio))
        if min_len < 1600:
            return 0.5
            
        clean_audio = clean_audio[:min_len]
        processed_audio = processed_audio[:min_len]
        
        clean_audio = clean_audio / (np.max(np.abs(clean_audio)) + 1e-8)
        processed_audio = processed_audio / (np.max(np.abs(processed_audio)) + 1e-8)
        
        stoi_score = stoi(clean_audio, processed_audio, sr, extended=False)
        return max(0.0, min(1.0, stoi_score))
    except Exception as e:
        print(f"  STOI计算错误: {e}")
        return 0.5

def calculate_all_metrics_fast(clean_audio, processed_audio, sr=16000):
    """快速计算所有语音质量指标"""
    start_time = time.time()
    
    # SNR和SDR计算很快
    snr = calculate_snr(clean_audio, processed_audio)
    sdr = calculate_sdr(clean_audio, processed_audio)
    
    print(f"    SNR/SDR计算完成: {time.time() - start_time:.2f}s")
    
    # PESQ和STOI使用安全版本
    pesq_score = calculate_pesq_safe(clean_audio, processed_audio, sr)
    print(f"    PESQ计算完成: {time.time() - start_time:.2f}s")
    
    stoi_score = calculate_stoi_safe(clean_audio, processed_audio, sr)
    print(f"    所有指标计算完成: {time.time() - start_time:.2f}s")
    
    return {
        'snr': snr,
        'sdr': sdr,
        'pesq': pesq_score if pesq_score is not None else 1.0,
        'stoi': stoi_score if stoi_score is not None else 0.5
    }

# ---------- 优化的评估函数 ----------

def evaluate_audio_quality_optimized(data_dir, model=None, num_samples=20, output_dir='./audio_quality_results'):
    """优化的音频质量评估函数"""
    from similarity import scan_paired_dataset, read_wave, extract_mfcc
    
    os.makedirs(output_dir, exist_ok=True)
    
    pairs = scan_paired_dataset(data_dir)
    if len(pairs) == 0:
        print("未找到配对数据")
        return
    
    if len(pairs) > num_samples:
        import random
        pairs = random.sample(pairs, num_samples)
    
    print(f"\n开始评估 {len(pairs)} 个样本的音频质量...")
    print("启用超时控制，单样本最长处理时间: 30秒")
    
    total_metrics = {
        'noisy_vs_clean': {'snr': 0, 'sdr': 0, 'pesq': 0, 'stoi': 0},
        'enhanced_vs_clean': {'snr': 0, 'sdr': 0, 'pesq': 0, 'stoi': 0}
    }
    
    successful_samples = 0
    sample_start_time = time.time()
    
    for i, (noisy_path, clean_path, keyword) in enumerate(pairs):
        print(f"\n[{i+1}/{len(pairs)}] 处理: {keyword}")
        sample_start = time.time()
        
        try:
            # 1. 提取MFCC特征
            print("  提取MFCC特征...")
            noisy_mfcc = extract_mfcc(read_wave(noisy_path))
            clean_mfcc = extract_mfcc(read_wave(clean_path))
            
            # 2. 模型降噪
            if model is not None:
                noisy_mfcc_expanded = tf.expand_dims(noisy_mfcc, 0)
                pred, enhanced_mfcc = model(noisy_mfcc_expanded, training=False)
                enhanced_mfcc = tf.squeeze(enhanced_mfcc, 0)
                print("  模型降噪完成")
            else:
                enhanced_mfcc = noisy_mfcc
                print("  使用基准对比")
            
            # 3. 恢复音频
            print("  恢复音频信号...")
            audio_start = time.time()
            noisy_audio_recon = mfcc_to_audio(noisy_mfcc)
            enhanced_audio_recon = mfcc_to_audio(enhanced_mfcc)
            clean_audio_recon = mfcc_to_audio(clean_mfcc)
            print(f"  音频恢复完成: {time.time() - audio_start:.2f}s")
            
            # 4. 统一长度
            min_len = min(len(noisy_audio_recon), len(enhanced_audio_recon), len(clean_audio_recon))
            if min_len < 1000:
                print("  音频太短，跳过")
                continue
                
            noisy_audio_recon = noisy_audio_recon[:min_len]
            enhanced_audio_recon = enhanced_audio_recon[:min_len]
            clean_audio_recon = clean_audio_recon[:min_len]
            
            # 5. 计算质量指标
            print("  计算语音质量指标...")
            metrics_start = time.time()
            
            noisy_metrics = calculate_all_metrics_fast(clean_audio_recon, noisy_audio_recon)
            enhanced_metrics = calculate_all_metrics_fast(clean_audio_recon, enhanced_audio_recon)
            
            print(f"  指标计算完成: {time.time() - metrics_start:.2f}s")
            
            # 6. 累加结果
            for metric in total_metrics['noisy_vs_clean'].keys():
                total_metrics['noisy_vs_clean'][metric] += noisy_metrics[metric]
                total_metrics['enhanced_vs_clean'][metric] += enhanced_metrics[metric]
            
            successful_samples += 1
            print(f"  ✓ 样本完成: SNR {noisy_metrics['snr']:.1f}dB → {enhanced_metrics['snr']:.1f}dB, "
                  f"耗时: {time.time() - sample_start:.2f}s")
                
        except Exception as e:
            print(f"  ✗ 处理失败: {e}")
            continue
    
    if successful_samples == 0:
        print("\n没有成功处理的样本")
        return None
    
    total_time = time.time() - sample_start_time
    print(f"\n处理完成! 成功样本: {successful_samples}/{len(pairs)}, 总耗时: {total_time:.2f}s")
    
    # 计算平均结果
    avg_metrics = {
        'noisy_vs_clean': {k: v / successful_samples for k, v in total_metrics['noisy_vs_clean'].items()},
        'enhanced_vs_clean': {k: v / successful_samples for k, v in total_metrics['enhanced_vs_clean'].items()}
    }
    
    improvement_results = {}
    for metric in avg_metrics['noisy_vs_clean'].keys():
        noisy_val = avg_metrics['noisy_vs_clean'][metric]
        enhanced_val = avg_metrics['enhanced_vs_clean'][metric]
        improvement = enhanced_val - noisy_val
        improvement_results[f'{metric}_improvement'] = improvement
    
    # 打印结果
    print("\n" + "="*80)
    print("音频质量评估结果")
    print("="*80)
    
    print(f"\n平均指标 (基于 {successful_samples} 个样本):")
    print("\n带噪音频 vs 干净音频:")
    for metric, value in avg_metrics['noisy_vs_clean'].items():
        print(f"  {metric:8}: {value:.4f}")
    
    print("\n降噪后音频 vs 干净音频:")
    for metric, value in avg_metrics['enhanced_vs_clean'].items():
        improvement = value - avg_metrics['noisy_vs_clean'][metric]
        print(f"  {metric:8}: {value:.4f} (+{improvement:+.4f})")
    
    print(f"\n改进量:")
    for metric, value in improvement_results.items():
        print(f"  {metric:25}: {value:+.4f}")
    
    # 保存结果
    results = {
        'average_metrics': avg_metrics,
        'improvement_results': improvement_results,
        'num_samples': successful_samples,
        'model_used': model is not None,
        'total_processing_time': total_time
    }
    
    import json
    def convert_numpy_types(obj):
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(v) for v in obj]
        else:
            return obj
    
    with open(os.path.join(output_dir, 'audio_quality_results.json'), 'w') as f:
        json.dump(convert_numpy_types(results), f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存到: {output_dir}")
    return results

# ---------- 主函数 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser(description='评估音频质量提升（优化版）')
    parser.add_argument('--data_dir', default='./datasets/test_10item_0dB', help='数据目录')
    parser.add_argument('--model_path', default='./bSE2+KWS_10item_0dB_weights_binaryNN/final.weights.h5', help='预训练模型权重路径')
    parser.add_argument('--num_samples', type=int, default=80, help='评估样本数量')  # 默认减少样本数
    parser.add_argument('--output_dir', default='./audio_quality_results/3m', help='输出目录')
    
    args = parser.parse_args()
    
    model = None
    if args.model_path:
        try:
            from similarity import load_joint_model
            model = load_joint_model(args.model_path)
            print("模型加载成功")
        except Exception as e:
            print(f"加载模型失败: {e}")
    
    results = evaluate_audio_quality_optimized(
        data_dir=args.data_dir,
        model=model,
        num_samples=args.num_samples,
        output_dir=args.output_dir
    )
    
    if results:
        print("\n✓ 音频质量评估完成！")
    else:
        print("\n✗ 评估失败")

if __name__ == '__main__':
    main()