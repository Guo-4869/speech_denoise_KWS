#!/usr/bin/env python3
"""
稳定版的MFCC到音频恢复及语音质量评估工具
专注于SNR和SDR指标，跳过有问题的PESQ/STOI
修复音频保存问题 - 使用soundfile替代librosa.output
添加音频波形图绘制功能
"""

import os
import numpy as np
import tensorflow as tf
import librosa
import scipy.fftpack as fft
from scipy import signal
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings('ignore')

# 尝试导入soundfile，如果失败则使用scipy
try:
    import soundfile as sf
    AUDIO_SAVE_MODULE = 'soundfile'
except ImportError:
    try:
        from scipy.io import wavfile
        AUDIO_SAVE_MODULE = 'scipy'
    except ImportError:
        AUDIO_SAVE_MODULE = None
        print("警告: 未找到音频保存库，将无法保存音频文件")

# ---------- MFCC到音频恢复函数 ----------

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

def save_audio(audio, filepath, sr=16000):
    """保存音频文件 - 使用soundfile或scipy替代librosa.output"""
    try:
        # 确保目录存在
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # 归一化音频
        audio = audio.astype(np.float32)
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))
        
        # 使用不同的库保存音频
        if AUDIO_SAVE_MODULE == 'soundfile':
            sf.write(filepath, audio, sr)
        elif AUDIO_SAVE_MODULE == 'scipy':
            # scipy需要将音频转换为16位整数
            audio_int16 = (audio * 32767).astype(np.int16)
            wavfile.write(filepath, sr, audio_int16)
        else:
            print(f"  无法保存音频: 未找到可用的音频保存库")
            return False
            
        print(f"  音频已保存: {filepath}")
        return True
        
    except Exception as e:
        print(f"  保存音频失败 {filepath}: {e}")
        return False

# ---------- 波形图绘制函数 ----------

def plot_audio_waveforms(clean_audio, noisy_audio, enhanced_audio, sr=16000, 
                        title="音频波形对比", output_path=None):
    """绘制干净、带噪和降噪音频的波形对比图"""
    # 确保音频长度一致
    min_len = min(len(clean_audio), len(noisy_audio), len(enhanced_audio))
    clean_audio = clean_audio[:min_len]
    noisy_audio = noisy_audio[:min_len]
    enhanced_audio = enhanced_audio[:min_len]
    
    # 创建时间轴
    times = np.arange(min_len) / sr
    
    # 创建子图
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    
    # 绘制干净音频波形
    axes[0].plot(times, clean_audio, color='green', alpha=0.7, linewidth=0.8)
    axes[0].set_ylabel('幅度')
    axes[0].set_title('干净音频')
    axes[0].grid(True, alpha=0.3)
    # axes[0].set_ylim(-1, 1)
    
    # 绘制带噪音频波形
    axes[1].plot(times, noisy_audio, color='red', alpha=0.7, linewidth=0.8)
    axes[1].set_ylabel('幅度')
    axes[1].set_title('带噪音频')
    axes[1].grid(True, alpha=0.3)
    # axes[1].set_ylim(-1, 1)
    
    # 绘制降噪后音频波形
    axes[2].plot(times, enhanced_audio, color='blue', alpha=0.7, linewidth=0.8)
    axes[2].set_ylabel('幅度')
    axes[2].set_title('降噪后音频')
    axes[2].set_xlabel('时间 (秒)')
    axes[2].grid(True, alpha=0.3)
    # axes[2].set_ylim(-1, 1)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # 保存图像
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  波形图已保存: {output_path}")
    
    plt.show()
    plt.close()

def plot_sample_waveforms_comparison(data_dir, model=None, num_samples=5, output_dir='./waveform_plots'):
    """绘制多个样本的波形对比图"""
    from similarity import scan_paired_dataset, read_wave, extract_mfcc
    
    os.makedirs(output_dir, exist_ok=True)
    
    pairs = scan_paired_dataset(data_dir)
    if len(pairs) == 0:
        print("未找到配对数据")
        return
    
    if len(pairs) > num_samples:
        import random
        pairs = random.sample(pairs, num_samples)
    
    print(f"\n开始绘制 {len(pairs)} 个样本的波形图...")
    
    for i, (noisy_path, clean_path, keyword) in enumerate(pairs):
        print(f"[{i+1}/{len(pairs)}] 处理: {keyword}")
        
        try:
            # 提取MFCC特征
            noisy_mfcc = extract_mfcc(read_wave(noisy_path))
            clean_mfcc = extract_mfcc(read_wave(clean_path))
            
            # 模型降噪
            if model is not None:
                noisy_mfcc_expanded = tf.expand_dims(noisy_mfcc, 0)
                pred, enhanced_mfcc = model(noisy_mfcc_expanded, training=False)
                enhanced_mfcc = tf.squeeze(enhanced_mfcc, 0)
            else:
                enhanced_mfcc = noisy_mfcc
            
            # 恢复音频
            noisy_audio_recon = mfcc_to_audio(noisy_mfcc)
            enhanced_audio_recon = mfcc_to_audio(enhanced_mfcc)
            clean_audio_recon = mfcc_to_audio(clean_mfcc)
            
            # 统一长度
            min_len = min(len(noisy_audio_recon), len(enhanced_audio_recon), len(clean_audio_recon))
            if min_len < 1000:
                print("  音频太短，跳过")
                continue
            
            noisy_audio_recon = noisy_audio_recon[:min_len]
            enhanced_audio_recon = enhanced_audio_recon[:min_len]
            clean_audio_recon = clean_audio_recon[:min_len]
            
            # 绘制波形图
            output_path = os.path.join(output_dir, f'sample_{i+1:02d}_{keyword}_waveform.png')
            plot_audio_waveforms(
                clean_audio_recon, 
                noisy_audio_recon, 
                enhanced_audio_recon,
                title=f'音频波形对比 - {keyword} (样本 {i+1})',
                output_path=output_path
            )
            
            print(f"  ✓ 波形图完成")
            
        except Exception as e:
            print(f"  ✗ 处理失败: {e}")
            continue
    
    print(f"\n波形图绘制完成! 结果保存在: {output_dir}")

# ---------- 稳定的语音质量评估指标 ----------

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

def calculate_correlation(clean_audio, processed_audio):
    """计算相关系数作为替代指标"""
    clean_audio = clean_audio.flatten().astype(np.float64)
    processed_audio = processed_audio.flatten().astype(np.float64)
    
    min_len = min(len(clean_audio), len(processed_audio))
    if min_len < 10:
        return 0.0
        
    clean_audio = clean_audio[:min_len]
    processed_audio = processed_audio[:min_len]
    
    correlation = np.corrcoef(clean_audio, processed_audio)[0, 1]
    return correlation if not np.isnan(correlation) else 0.0

def calculate_spectral_similarity(clean_audio, processed_audio, sr=16000):
    """计算频谱相似度"""
    try:
        clean_audio = clean_audio.flatten().astype(np.float64)
        processed_audio = processed_audio.flatten().astype(np.float64)
        
        min_len = min(len(clean_audio), len(processed_audio))
        if min_len < 1024:
            return 0.0
            
        clean_audio = clean_audio[:min_len]
        processed_audio = processed_audio[:min_len]
        
        # 计算频谱
        clean_spec = np.abs(librosa.stft(clean_audio, n_fft=1024, hop_length=256))
        processed_spec = np.abs(librosa.stft(processed_audio, n_fft=1024, hop_length=256))
        
        # 计算频谱余弦相似度
        clean_flat = clean_spec.flatten()
        processed_flat = processed_spec.flatten()
        
        # 确保长度一致
        min_spec_len = min(len(clean_flat), len(processed_flat))
        clean_flat = clean_flat[:min_spec_len]
        processed_flat = processed_flat[:min_spec_len]
        
        dot_product = np.dot(clean_flat, processed_flat)
        norm_clean = np.linalg.norm(clean_flat)
        norm_processed = np.linalg.norm(processed_flat)
        
        if norm_clean == 0 or norm_processed == 0:
            return 0.0
            
        return dot_product / (norm_clean * norm_processed)
        
    except Exception as e:
        print(f"  频谱相似度计算错误: {e}")
        return 0.0

def calculate_all_metrics_stable(clean_audio, processed_audio, sr=16000):
    """稳定计算语音质量指标（跳过PESQ/STOI）"""
    start_time = time.time()
    
    # 计算可靠的指标
    snr = calculate_snr(clean_audio, processed_audio)
    sdr = calculate_sdr(clean_audio, processed_audio)
    correlation = calculate_correlation(clean_audio, processed_audio)
    spectral_sim = calculate_spectral_similarity(clean_audio, processed_audio, sr)
    
    print(f"    指标计算完成: {time.time() - start_time:.2f}s")
    
    return {
        'snr': snr,
        'sdr': sdr,
        'correlation': correlation,
        'spectral_similarity': spectral_sim
    }

# ---------- 稳定的评估函数（添加音频保存和波形图功能）----------

def evaluate_audio_quality_stable(data_dir, model=None, num_samples=20, output_dir='./audio_quality_results', save_audio_files=True, plot_waveforms=False):
    """稳定的音频质量评估函数，支持保存音频文件和波形图"""
    from similarity import scan_paired_dataset, read_wave, extract_mfcc
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 检查音频保存能力
    if save_audio_files and AUDIO_SAVE_MODULE is None:
        print("警告: 无法保存音频文件，未安装soundfile或scipy")
        save_audio_files = False
    
    # 创建音频保存目录
    if save_audio_files:
        audio_output_dir = os.path.join(output_dir, 'audio_samples')
        os.makedirs(audio_output_dir, exist_ok=True)
        print(f"音频将保存到: {audio_output_dir}")
    
    # 创建波形图目录
    if plot_waveforms:
        waveform_dir = os.path.join(output_dir, 'waveforms')
        os.makedirs(waveform_dir, exist_ok=True)
        print(f"波形图将保存到: {waveform_dir}")
    
    pairs = scan_paired_dataset(data_dir)
    if len(pairs) == 0:
        print("未找到配对数据")
        return
    
    if len(pairs) > num_samples:
        import random
        pairs = random.sample(pairs, num_samples)
    
    print(f"\n开始评估 {len(pairs)} 个样本的音频质量...")
    print("使用稳定指标: SNR, SDR, 相关系数, 频谱相似度")
    if save_audio_files:
        print(f"使用 {AUDIO_SAVE_MODULE} 保存音频文件")
    if plot_waveforms:
        print("将绘制音频波形图")
    
    total_metrics = {
        'noisy_vs_clean': {'snr': 0, 'sdr': 0, 'correlation': 0, 'spectral_similarity': 0},
        'enhanced_vs_clean': {'snr': 0, 'sdr': 0, 'correlation': 0, 'spectral_similarity': 0}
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
            
            # 5. 保存音频文件
            if save_audio_files:
                print("  保存音频文件...")
                # 创建关键词子目录
                keyword_dir = os.path.join(audio_output_dir, f"sample_{i+1:02d}_{keyword}")
                os.makedirs(keyword_dir, exist_ok=True)
                
                # 保存各种音频版本
                save_audio(noisy_audio_recon, os.path.join(keyword_dir, 'noisy_reconstructed.wav'))
                save_audio(enhanced_audio_recon, os.path.join(keyword_dir, 'enhanced.wav'))
                save_audio(clean_audio_recon, os.path.join(keyword_dir, 'clean_reconstructed.wav'))
                
                # 如果可能，也保存原始音频（用于对比）
                try:
                    import shutil
                    noisy_filename = os.path.basename(noisy_path)
                    clean_filename = os.path.basename(clean_path)
                    shutil.copy2(noisy_path, os.path.join(keyword_dir, f'original_{noisy_filename}'))
                    shutil.copy2(clean_path, os.path.join(keyword_dir, f'original_{clean_filename}'))
                except Exception as e:
                    print(f"  复制原始音频失败: {e}")
            
            # 6. 绘制波形图
            if plot_waveforms and successful_samples < 3:  # 只绘制前3个样本的波形图
                try:
                    waveform_path = os.path.join(waveform_dir, f'sample_{i+1:02d}_{keyword}_waveform.png')
                    plot_audio_waveforms(
                        clean_audio_recon,
                        noisy_audio_recon, 
                        enhanced_audio_recon,
                        title=f'{keyword} - 样本 {i+1}',
                        output_path=waveform_path
                    )
                    print(f"  波形图已保存: {waveform_path}")
                except Exception as e:
                    print(f"  波形图绘制失败: {e}")
            
            # 7. 计算质量指标
            print("  计算语音质量指标...")
            metrics_start = time.time()
            
            noisy_metrics = calculate_all_metrics_stable(clean_audio_recon, noisy_audio_recon)
            enhanced_metrics = calculate_all_metrics_stable(clean_audio_recon, enhanced_audio_recon)
            
            print(f"  指标计算完成: {time.time() - metrics_start:.2f}s")
            
            # 8. 累加结果
            for metric in total_metrics['noisy_vs_clean'].keys():
                total_metrics['noisy_vs_clean'][metric] += noisy_metrics[metric]
                total_metrics['enhanced_vs_clean'][metric] += enhanced_metrics[metric]
            
            successful_samples += 1
            print(f"  ✓ 样本完成: SNR {noisy_metrics['snr']:.1f}dB → {enhanced_metrics['snr']:.1f}dB, "
                  f"耗时: {time.time() - sample_start:.2f}s")
                
        except Exception as e:
            print(f"  ✗ 处理失败: {e}")
            import traceback
            traceback.print_exc()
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
        improvement_percent = (improvement / abs(noisy_val)) * 100 if noisy_val != 0 else 0
        
        improvement_results[f'{metric}_improvement'] = improvement
        improvement_results[f'{metric}_improvement_percent'] = improvement_percent
    
    # 打印结果
    print("\n" + "="*80)
    print("音频质量评估结果 (稳定版)")
    print("="*80)
    
    print(f"\n平均指标 (基于 {successful_samples} 个样本):")
    print("\n带噪音频 vs 干净音频:")
    for metric, value in avg_metrics['noisy_vs_clean'].items():
        print(f"  {metric:18}: {value:.4f}")
    
    print("\n降噪后音频 vs 干净音频:")
    for metric, value in avg_metrics['enhanced_vs_clean'].items():
        improvement = value - avg_metrics['noisy_vs_clean'][metric]
        print(f"  {metric:18}: {value:.4f} (+{improvement:+.4f})")
    
    print(f"\n改进结果:")
    for metric, value in improvement_results.items():
        if 'percent' in metric:
            print(f"  {metric:30}: {value:.2f}%")
        else:
            print(f"  {metric:30}: {value:+.4f}")
    
    # 可视化结果
    plot_stable_metrics_comparison(avg_metrics, output_dir)
    
    # 保存结果
    results = {
        'average_metrics': avg_metrics,
        'improvement_results': improvement_results,
        'num_samples': successful_samples,
        'model_used': model is not None,
        'total_processing_time': total_time,
        'audio_files_saved': save_audio_files,
        'waveforms_plotted': plot_waveforms
    }
    
    if save_audio_files:
        results['audio_output_directory'] = audio_output_dir
        results['audio_save_module'] = AUDIO_SAVE_MODULE
    
    if plot_waveforms:
        results['waveform_directory'] = waveform_dir
    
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
    if save_audio_files:
        print(f"音频文件已保存到: {audio_output_dir}")
    if plot_waveforms:
        print(f"波形图已保存到: {waveform_dir}")
    return results

def plot_stable_metrics_comparison(avg_metrics, output_dir):
    """绘制稳定指标对比图"""
    metrics = ['snr', 'sdr', 'correlation', 'spectral_similarity']
    metric_names = ['信噪比 (dB)', '信噪失真比 (dB)', '相关系数', '频谱相似度']
    
    plt.figure(figsize=(12, 6))
    x = np.arange(len(metrics))
    width = 0.35
    
    noisy_vals = [avg_metrics['noisy_vs_clean'][metric] for metric in metrics]
    enhanced_vals = [avg_metrics['enhanced_vs_clean'][metric] for metric in metrics]
    
    plt.bar(x - width/2, noisy_vals, width, label='带噪音频', alpha=0.7, color='red')
    plt.bar(x + width/2, enhanced_vals, width, label='降噪后', alpha=0.7, color='blue')
    
    plt.xlabel('语音质量指标')
    plt.ylabel('指标值')
    plt.title('语音质量指标对比 (稳定版)')
    plt.xticks(x, metric_names)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 添加改进标注
    for i, (noisy, enhanced) in enumerate(zip(noisy_vals, enhanced_vals)):
        improvement = enhanced - noisy
        if i < 2:  # SNR和SDR
            plt.text(i, max(noisy, enhanced) + 0.1, f'+{improvement:.1f}dB', 
                    ha='center', va='bottom', fontweight='bold')
        else:  # 相关系数和频谱相似度
            plt.text(i, max(noisy, enhanced) + 0.02, f'+{improvement:.3f}', 
                    ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'stable_metrics_comparison.png'), dpi=300, bbox_inches='tight')
    plt.show()

# ---------- 单独保存音频的函数 ----------

def save_denoised_audio_only(data_dir, model_path, output_dir='./denoised_audio', num_samples=10):
    """仅保存降噪后的音频文件，不进行完整评估"""
    from similarity import scan_paired_dataset, read_wave, extract_mfcc, load_joint_model
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 检查音频保存能力
    if AUDIO_SAVE_MODULE is None:
        print("错误: 无法保存音频文件，请安装soundfile或scipy")
        print("安装命令: pip install soundfile")
        return
    
    # 加载模型
    try:
        model = load_joint_model(model_path)
        print("模型加载成功")
    except Exception as e:
        print(f"加载模型失败: {e}")
        return
    
    pairs = scan_paired_dataset(data_dir)
    if len(pairs) == 0:
        print("未找到配对数据")
        return
    
    if len(pairs) > num_samples:
        import random
        pairs = random.sample(pairs, num_samples)
    
    print(f"\n开始处理 {len(pairs)} 个样本的音频降噪...")
    print(f"使用 {AUDIO_SAVE_MODULE} 保存音频文件")
    
    successful_saves = 0
    
    for i, (noisy_path, clean_path, keyword) in enumerate(pairs):
        print(f"\n[{i+1}/{len(pairs)}] 处理: {keyword}")
        
        try:
            # 提取MFCC特征
            noisy_mfcc = extract_mfcc(read_wave(noisy_path))
            
            # 模型降噪
            noisy_mfcc_expanded = tf.expand_dims(noisy_mfcc, 0)
            pred, enhanced_mfcc = model(noisy_mfcc_expanded, training=False)
            enhanced_mfcc = tf.squeeze(enhanced_mfcc, 0)
            
            # 恢复音频
            enhanced_audio = mfcc_to_audio(enhanced_mfcc)
            
            # 保存降噪后音频
            filename = f"{keyword}_denoised_{i+1:02d}.wav"
            filepath = os.path.join(output_dir, filename)
            
            if save_audio(enhanced_audio, filepath):
                successful_saves += 1
                print(f"  ✓ 降噪音频已保存: {filename}")
            
        except Exception as e:
            print(f"  ✗ 处理失败: {e}")
            continue
    
    print(f"\n完成! 成功保存 {successful_saves}/{len(pairs)} 个降噪音频文件到: {output_dir}")

# ---------- 主函数 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser(description='评估音频质量提升（稳定版）')
    parser.add_argument('--data_dir', default='./datasets/test_10item_0dB', help='数据目录')
    parser.add_argument('--model_path', default='./bSE2+KWS_10item_0dB_weights_binaryNN/final.weights.h5', help='预训练模型权重路径')
    parser.add_argument('--num_samples', type=int, default=10, help='评估样本数量')
    parser.add_argument('--output_dir', default='./audio_quality_cmp', help='输出目录')
    parser.add_argument('--denoise_only', action='store_true', help='只使用降噪部分')
    parser.add_argument('--save_audio', action='store_true', default=True, help='保存音频文件')
    parser.add_argument('--no_save_audio', action='store_true', help='不保存音频文件')
    parser.add_argument('--audio_only', action='store_true', help='仅保存降噪音频，不进行评估')
    parser.add_argument('--plot_waveforms', action='store_true', help='绘制音频波形图')
    parser.add_argument('--waveforms_only', action='store_true', help='仅绘制波形图，不进行完整评估')
    
    args = parser.parse_args()
    
    # 处理保存音频的选项
    save_audio_files = args.save_audio and not args.no_save_audio
    
    if args.waveforms_only:
        # 仅绘制波形图模式
        model = None
        if args.model_path:
            try:
                from similarity import load_joint_model
                model = load_joint_model(args.model_path)
                print("模型加载成功")
            except Exception as e:
                print(f"加载模型失败: {e}")
        
        plot_sample_waveforms_comparison(
            data_dir=args.data_dir,
            model=model,
            num_samples=args.num_samples,
            output_dir=os.path.join(args.output_dir, 'waveforms')
        )
        return
    
    if args.audio_only:
        # 仅保存音频模式
        save_denoised_audio_only(
            data_dir=args.data_dir,
            model_path=args.model_path,
            output_dir=os.path.join(args.output_dir, 'denoised_audio_only'),
            num_samples=args.num_samples
        )
        return
    
    model = None
    if args.model_path:
        try:
            from similarity import load_denoise_model, load_joint_model
            if args.denoise_only:
                model = load_denoise_model(args.model_path)
                print("降噪模型加载成功")
            else:
                model = load_joint_model(args.model_path)
                print("联合模型加载成功")
        except Exception as e:
            print(f"加载模型失败: {e}")
    
    results = evaluate_audio_quality_stable(
        data_dir=args.data_dir,
        model=model,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        save_audio_files=save_audio_files,
        plot_waveforms=args.plot_waveforms
    )
    
    if results:
        print("\n✓ 音频质量评估完成！")
        print("使用的指标: SNR, SDR, 相关系数, 频谱相似度")
        if save_audio_files:
            print("音频文件已保存")
        if args.plot_waveforms:
            print("波形图已绘制")
    else:
        print("\n✗ 评估失败")

if __name__ == '__main__':
    main()