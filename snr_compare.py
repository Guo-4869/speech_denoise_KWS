
# ---------- 主函数 ----------
#!/usr/bin/env python3
"""
修复版：MFCC特征提取一致性检查和音频还原
支持批量处理文件夹、客观指标评价和作图分析
"""

import os
import numpy as np
import tensorflow as tf
import librosa
import scipy.fftpack as fft
from scipy import signal
import matplotlib.pyplot as plt
import pandas as pd
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# ---------- 统一的MFCC参数 ----------
SR = 16000
N_MFCC = 10  # 与joint_quant.py保持一致
FRAME_LEN = 1024
FRAME_STEP = 512
N_MELS = 80

# ---------- 统一的MFCC提取函数 ----------
def extract_mfcc_consistent(audio, sr=SR, n_mfcc=N_MFCC, frame_len=FRAME_LEN, frame_step=FRAME_STEP):
    """与joint_quant.py完全一致的MFCC提取函数"""
    # 确保音频长度一致
    if isinstance(audio, tf.Tensor):
        audio = audio.numpy()
    
    if len(audio) > sr:
        audio = audio[:sr]
    elif len(audio) < sr:
        audio = np.pad(audio, (0, sr - len(audio)))
    
    # 使用librosa提取MFCC，确保与训练时一致
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=frame_len,
        hop_length=frame_step,
        n_mels=N_MELS,
        fmin=80,
        fmax=7600
    )
    
    # 转置为 (time, features) 格式
    mfcc = mfcc.T
    
    # 应用8位量化（与joint_quant.py一致）
    mfcc_quantized = quantize_to_8bit(mfcc)
    
    return mfcc_quantized

def quantize_to_8bit(x, min_val=-100.0, max_val=100.0):
    """8位量化函数（与joint_quant.py一致）"""
    x = np.clip(x, min_val, max_val)
    x_quantized = (x - min_val) / (max_val - min_val) * 255.0
    x_quantized = np.round(x_quantized).astype(np.float32)
    
    # 重新缩放到适合网络输入的范围 [-1, 1]
    x_quantized = (x_quantized / 255.0) * 2.0 - 1.0
    return x_quantized

# ---------- 修复的MFCC到音频还原函数 ----------
def create_mel_filterbank(sr=SR, n_fft=FRAME_LEN, n_mels=N_MELS, fmin=80, fmax=7600):
    """创建Mel滤波器组"""
    mel_basis = librosa.filters.mel(
        sr=sr,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax
    )
    return mel_basis

def inv_mfcc_to_mel(mfcc, n_mels=N_MELS):
    """从MFCC反变换到Mel频谱"""
    # 创建DCT矩阵
    dct_matrix = fft.dct(np.eye(n_mels), type=2, axis=0, norm='ortho')[:N_MFCC]
    
    # 反DCT变换
    if mfcc.shape[1] == N_MFCC:
        log_mel = np.dot(mfcc, dct_matrix)
    else:
        log_mel = np.dot(mfcc.T, dct_matrix)
    
    # 指数变换
    mel_spectrogram = np.exp(log_mel)
    
    return mel_spectrogram

def mel_to_spectrogram(mel_spectrogram, sr=SR, n_fft=FRAME_LEN, n_mels=N_MELS):
    """从Mel频谱反变换到线性频谱"""
    mel_basis = create_mel_filterbank(sr, n_fft, n_mels)
    inv_mel_basis = np.linalg.pinv(mel_basis)
    
    # 确保形状匹配
    if mel_spectrogram.shape[0] == n_mels:
        magnitude_spectrogram = np.dot(inv_mel_basis, mel_spectrogram)
    else:
        magnitude_spectrogram = np.dot(inv_mel_basis, mel_spectrogram.T)
    
    return magnitude_spectrogram

def improved_griffin_lim(magnitude_spectrogram, n_fft=FRAME_LEN, hop_length=FRAME_STEP, n_iter=200, init_phase='random'):
    """改进的Griffin-Lim算法"""
    if init_phase == 'random':
        angles = np.exp(2j * np.pi * np.random.rand(*magnitude_spectrogram.shape))
    else:
        angles = np.exp(1j * init_phase)
    
    # 确保幅度为非负
    magnitude_spectrogram = np.maximum(magnitude_spectrogram, 1e-8)
    
    # 预加重改善重建质量
    for i in range(n_iter):
        # 重建复数频谱
        complex_spectrogram = magnitude_spectrogram * angles
        
        # 逆STFT
        audio = librosa.istft(complex_spectrogram, hop_length=hop_length, 
                             win_length=n_fft, window='hann')
        
        # 正STFT
        stft_matrix = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length, 
                                 win_length=n_fft, window='hann')
        
        # 更新相位，保留原始幅度
        angles = np.exp(1j * np.angle(stft_matrix))
        
        # 进度显示
        if i % 50 == 0:
            print(f"  Griffin-Lim迭代 {i}/{n_iter}")
    
    return audio

def mfcc_to_audio_improved(mfcc_features, sr=SR, n_mels=N_MELS, n_fft=FRAME_LEN, hop_length=FRAME_STEP, n_iter=100):
    """改进的MFCC到音频转换"""
    try:
        # 1. MFCC -> Mel频谱
        mel_spectrogram = inv_mfcc_to_mel(mfcc_features, n_mels)
        
        # 2. Mel频谱 -> 线性频谱
        magnitude_spectrogram = mel_to_spectrogram(mel_spectrogram, sr, n_fft, n_mels)
        
        # 3. Griffin-Lim算法重建音频
        audio = improved_griffin_lim(magnitude_spectrogram, n_fft, hop_length, n_iter)
        
        return audio
        
    except Exception as e:
        print(f"MFCC到音频转换错误: {e}")
        return np.zeros(sr)

def mfcc_to_audio_with_phase(mfcc_features, reference_audio, sr=SR, n_mels=N_MELS, n_fft=FRAME_LEN, hop_length=FRAME_STEP):
    """使用参考音频的相位信息重建"""
    try:
        # 1. MFCC -> Mel频谱
        mel_spectrogram = inv_mfcc_to_mel(mfcc_features, n_mels)
        
        # 2. Mel频谱 -> 线性频谱幅度
        magnitude_spectrogram = mel_to_spectrogram(mel_spectrogram, sr, n_fft, n_mels)
        
        # 3. 从参考音频获取相位
        reference_stft = librosa.stft(reference_audio, n_fft=n_fft, hop_length=hop_length, 
                                    win_length=n_fft, window='hann')
        reference_phase = np.angle(reference_stft)
        
        # 4. 确保形状匹配
        min_freq = min(magnitude_spectrogram.shape[0], reference_phase.shape[0])
        min_time = min(magnitude_spectrogram.shape[1], reference_phase.shape[1])
        
        magnitude_spectrogram = magnitude_spectrogram[:min_freq, :min_time]
        reference_phase = reference_phase[:min_freq, :min_time]
        
        # 5. 结合幅度和相位
        complex_spectrogram = magnitude_spectrogram * np.exp(1j * reference_phase)
        
        # 6. 逆STFT
        audio = librosa.istft(complex_spectrogram, hop_length=hop_length, 
                             win_length=n_fft, window='hann')
        
        return audio
        
    except Exception as e:
        print(f"MFCC到音频转换错误: {e}")
        return np.zeros(len(reference_audio))
# ---------- 修复的降噪处理函数 ----------
def denoise_mfcc_correct(model, noisy_mfcc):
    """正确使用降噪网络处理MFCC"""
    try:
        # 确保输入形状正确: (1, time, features)
        if len(noisy_mfcc.shape) == 2:
            noisy_mfcc_expanded = np.expand_dims(noisy_mfcc, 0)
        else:
            noisy_mfcc_expanded = noisy_mfcc
        
        # 使用降噪网络
        if hasattr(model, 'den'):
            # 直接使用denoiser
            enhanced_mfcc = model.den(noisy_mfcc_expanded, training=False)
        else:
            # 如果是联合模型，获取第二个输出
            _, enhanced_mfcc = model(noisy_mfcc_expanded, training=False)
        
        enhanced_mfcc = tf.squeeze(enhanced_mfcc, 0).numpy()
        
        return enhanced_mfcc
        
    except Exception as e:
        print(f"降噪处理错误: {e}")
        return noisy_mfcc


# ---------- 完整的音频处理流程 ----------
def process_audio_comparison(noisy_audio_path, clean_audio_path, model=None, output_dir='./debug_results'):
    """完整的音频处理对比流程"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 读取音频
    print("读取音频文件...")
    noisy_audio, sr_noisy = librosa.load(noisy_audio_path, sr=SR)
    clean_audio, sr_clean = librosa.load(clean_audio_path, sr=SR)
    
    print(f"带噪音频: {len(noisy_audio)} samples, SR: {sr_noisy}")
    print(f"干净音频: {len(clean_audio)} samples, SR: {sr_clean}")
    
    # 2. 提取MFCC特征
    print("\n提取MFCC特征...")
    noisy_mfcc = extract_mfcc_consistent(noisy_audio)
    clean_mfcc = extract_mfcc_consistent(clean_audio)
    
    print(f"带噪MFCC形状: {noisy_mfcc.shape}")
    print(f"干净MFCC形状: {clean_mfcc.shape}")
    
    # 3. 降噪处理
    if model is not None:
        print("\n进行降噪处理...")
        enhanced_mfcc = denoise_mfcc_correct(model, noisy_mfcc)
    else:
        print("\n无模型，使用带噪MFCC作为基准")
        enhanced_mfcc = noisy_mfcc
    
    # 4. 重建音频
    print("\n重建音频...")
    noisy_audio_recon = mfcc_to_audio_with_phase(noisy_mfcc,clean_audio)
    enhanced_audio_recon = mfcc_to_audio_with_phase(enhanced_mfcc,clean_audio)
    clean_audio_recon = mfcc_to_audio_with_phase(clean_mfcc,clean_audio)
    
    print(f"重建带噪音频长度: {len(noisy_audio_recon)}")
    print(f"重建降噪音频长度: {len(enhanced_audio_recon)}")
    print(f"重建干净音频长度: {len(clean_audio_recon)}")
    
    # 5. 统一长度
    min_len = min(len(noisy_audio_recon), len(enhanced_audio_recon), len(clean_audio_recon))
    noisy_audio_recon = noisy_audio_recon[:min_len]
    enhanced_audio_recon = enhanced_audio_recon[:min_len]
    clean_audio_recon = clean_audio_recon[:min_len]
    
    # 6. 保存音频
    print("\n保存音频文件...")
    import soundfile as sf
    sf.write(os.path.join(output_dir, 'noisy_recon.wav'), noisy_audio_recon, SR)
    sf.write(os.path.join(output_dir, 'enhanced_recon.wav'), enhanced_audio_recon, SR)
    sf.write(os.path.join(output_dir, 'clean_recon.wav'), clean_audio_recon, SR)
    
    # 7. 计算质量指标
    from calc1 import calculate_snr, calculate_sdr
    snr_noisy = calculate_snr(clean_audio_recon, noisy_audio_recon)
    snr_enhanced = calculate_snr(clean_audio_recon, enhanced_audio_recon)
    
    print(f"\n质量指标:")
    print(f"带噪音频 SNR: {snr_noisy:.2f} dB")
    print(f"降噪音频 SNR: {snr_enhanced:.2f} dB")
    print(f"SNR改进: {snr_enhanced - snr_noisy:.2f} dB")
    
    # 8. 绘制对比图
    plot_comprehensive_comparison(
        clean_audio_recon, noisy_audio_recon, enhanced_audio_recon,
        clean_mfcc, noisy_mfcc, enhanced_mfcc,
        snr_noisy, snr_enhanced, output_dir
    )
    
    return {
        'snr_noisy': snr_noisy,
        'snr_enhanced': snr_enhanced,
        'snr_improvement': snr_enhanced - snr_noisy,
        'audio_files': {
            'noisy': os.path.join(output_dir, 'noisy_recon.wav'),
            'enhanced': os.path.join(output_dir, 'enhanced_recon.wav'),
            'clean': os.path.join(output_dir, 'clean_recon.wav')
        }
    }

def plot_comprehensive_comparison(clean_audio, noisy_audio, enhanced_audio,
                                 clean_mfcc, noisy_mfcc, enhanced_mfcc,
                                 snr_noisy, snr_enhanced, output_dir):
    """绘制全面的对比图"""
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    
    # 时间序列
    time_axis = np.arange(len(clean_audio)) / SR
    
    axes[0, 0].plot(time_axis, clean_audio, 'b', alpha=0.7)
    axes[0, 0].set_title('干净音频波形')
    axes[0, 0].set_ylabel('幅度')
    
    axes[1, 0].plot(time_axis, noisy_audio, 'r', alpha=0.7)
    axes[1, 0].set_title(f'带噪音频波形 (SNR: {snr_noisy:.1f}dB)')
    axes[1, 0].set_ylabel('幅度')
    
    axes[2, 0].plot(time_axis, enhanced_audio, 'g', alpha=0.7)
    axes[2, 0].set_title(f'降噪音频波形 (SNR: {snr_enhanced:.1f}dB)')
    axes[2, 0].set_xlabel('时间 (s)')
    axes[2, 0].set_ylabel('幅度')
    
    # 频谱图
    def plot_spectrogram(ax, audio, title):
        D = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
        img = librosa.display.specshow(D, sr=SR, hop_length=FRAME_STEP, 
                                      x_axis='time', y_axis='hz', ax=ax)
        ax.set_title(title)
        plt.colorbar(img, ax=ax)
    
    plot_spectrogram(axes[0, 1], clean_audio, '干净音频频谱')
    plot_spectrogram(axes[1, 1], noisy_audio, '带噪音频频谱')
    plot_spectrogram(axes[2, 1], enhanced_audio, '降噪音频频谱')
    
    # MFCC特征图
    def plot_mfcc(ax, mfcc, title):
        img = ax.imshow(mfcc.T, aspect='auto', origin='lower', cmap='viridis')
        ax.set_title(title)
        ax.set_xlabel('时间帧')
        ax.set_ylabel('MFCC系数')
        plt.colorbar(img, ax=ax)
    
    plot_mfcc(axes[0, 2], clean_mfcc, '干净MFCC')
    plot_mfcc(axes[1, 2], noisy_mfcc, '带噪MFCC')
    plot_mfcc(axes[2, 2], enhanced_mfcc, '降噪MFCC')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comprehensive_comparison.png'), dpi=300, bbox_inches='tight')
    plt.show()


# ---------- 客观评价指标函数 ----------
def calculate_snr(clean, noisy):
    """计算信噪比 (SNR)"""
    signal_power = np.mean(clean ** 2)
    noise_power = np.mean((clean - noisy) ** 2)
    return 10 * np.log10(signal_power / (noise_power + 1e-8))

def calculate_sdr(clean, enhanced):
    """计算信噪失真比 (SDR)"""
    signal_power = np.mean(clean ** 2)
    distortion_power = np.mean((clean - enhanced) ** 2)
    return 10 * np.log10(signal_power / (distortion_power + 1e-8))

def calculate_pesq(clean, enhanced, sr=16000):
    """计算PESQ分数"""
    try:
        from pypesq import pesq
        return pesq(clean, enhanced, sr)
    except:
        return None

def calculate_stoi(clean, enhanced, sr=16000):
    """计算STOI分数"""
    try:
        import pystoi
        return pystoi.stoi(clean, enhanced, sr, extended=False)
    except:
        return None

def calculate_mfcc_similarity(clean_mfcc, enhanced_mfcc):
    """计算MFCC特征的相似度"""
    # 计算余弦相似度
    from scipy.spatial.distance import cosine
    clean_flat = clean_mfcc.flatten()
    enhanced_flat = enhanced_mfcc.flatten()
    
    # 确保长度一致
    min_len = min(len(clean_flat), len(enhanced_flat))
    clean_flat = clean_flat[:min_len]
    enhanced_flat = enhanced_flat[:min_len]
    
    similarity = 1 - cosine(clean_flat, enhanced_flat)
    return similarity

# ---------- 批量文件处理函数 ----------
def find_matching_audio_pairs(clean_dir, noisy_dir):
    """
    找到匹配的干净和带噪音频文件对
    匹配规则：文件名中+前面的字符相同
    """
    audio_pairs = []
    
    # 获取所有干净音频文件
    clean_files = {}
    for clean_file in Path(clean_dir).rglob('*.wav'):
        base_name = clean_file.stem.split('+')[0]  # 获取+前面的基础名
        clean_files[base_name] = clean_file
    
    # 在带噪目录中查找匹配文件
    for noisy_file in Path(noisy_dir).rglob('*.wav'):
        base_name = noisy_file.stem.split('+')[0]  # 获取+前面的基础名
        
        if base_name in clean_files:
            clean_path = clean_files[base_name]
            noisy_path = noisy_file
            
            # 获取关键词（目录名）
            keyword = noisy_file.parent.name
            
            audio_pairs.append({
                'clean_path': str(clean_path),
                'noisy_path': str(noisy_path),
                'keyword': keyword,
                'base_name': base_name
            })
    
    print(f"找到 {len(audio_pairs)} 对匹配的音频文件")
    return audio_pairs

def process_single_audio_pair(clean_path, noisy_path, model=None):
    """处理单个音频对"""
    try:
        # 读取音频
        clean_audio, _ = librosa.load(clean_path, sr=SR)
        noisy_audio, _ = librosa.load(noisy_path, sr=SR)
        
        # 统一长度
        min_len = min(len(clean_audio), len(noisy_audio))
        clean_audio = clean_audio[:min_len]
        noisy_audio = noisy_audio[:min_len]
        
        # 提取MFCC特征
        clean_mfcc = extract_mfcc_consistent(clean_audio)
        noisy_mfcc = extract_mfcc_consistent(noisy_audio)
        
        # 降噪处理
        if model is not None:
            enhanced_mfcc = denoise_mfcc_correct(model, noisy_mfcc)
        else:
            enhanced_mfcc = noisy_mfcc
        
        # 重建音频（用于客观指标计算）
        enhanced_audio = mfcc_to_audio_with_phase(enhanced_mfcc,clean_audio)
        
        # 统一重建音频长度
        min_audio_len = min(len(clean_audio), len(enhanced_audio))
        clean_audio_trim = clean_audio[:min_audio_len]
        enhanced_audio_trim = enhanced_audio[:min_audio_len]
        noisy_audio_trim = noisy_audio[:min_audio_len]
        
        # 计算客观指标
        snr_noisy = calculate_snr(clean_audio_trim, noisy_audio_trim)
        snr_enhanced = calculate_snr(clean_audio_trim, enhanced_audio_trim)
        sdr_enhanced = calculate_sdr(clean_audio_trim, enhanced_audio_trim)
        mfcc_similarity = calculate_mfcc_similarity(clean_mfcc, enhanced_mfcc)
        
        # 尝试计算PESQ和STOI
        # pesq_score = calculate_pesq(clean_audio_trim, enhanced_audio_trim)
        stoi_score = calculate_stoi(clean_audio_trim, enhanced_audio_trim)
        
        results = {
            'snr_noisy': snr_noisy,
            'snr_enhanced': snr_enhanced,
            'sdr_enhanced': sdr_enhanced,
            'snr_improvement': snr_enhanced - snr_noisy,
            'mfcc_similarity': mfcc_similarity,
            # 'pesq': pesq_score,
            'stoi': stoi_score,
            'clean_mfcc': clean_mfcc,
            'noisy_mfcc': noisy_mfcc,
            'enhanced_mfcc': enhanced_mfcc,
            'clean_audio': clean_audio_trim,
            'noisy_audio': noisy_audio_trim,
            'enhanced_audio': enhanced_audio_trim
        }
        
        return results
        
    except Exception as e:
        print(f"处理音频对失败 {clean_path} - {noisy_path}: {e}")
        return None

def batch_process_audio_pairs(clean_dir, noisy_dir, model=None, max_files=10, output_dir='./batch_results'):
    """批量处理音频对"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 找到匹配的音频对
    audio_pairs = find_matching_audio_pairs(clean_dir, noisy_dir)
    
    if not audio_pairs:
        print("未找到匹配的音频文件对！")
        return None
    
    # 限制处理文件数量
    if max_files and len(audio_pairs) > max_files:
        audio_pairs = audio_pairs[:max_files]
        print(f"限制处理前 {max_files} 个文件")
    
    all_results = []
    successful_count = 0
    
    print(f"开始批量处理 {len(audio_pairs)} 个音频对...")
    
    for i, pair in enumerate(audio_pairs):
        print(f"处理进度: {i+1}/{len(audio_pairs)} - {pair['base_name']}")
        
        results = process_single_audio_pair(
            pair['clean_path'], 
            pair['noisy_path'], 
            model
        )
        
        if results is not None:
            # 添加文件信息
            results.update({
                'base_name': pair['base_name'],
                'keyword': pair['keyword'],
                'clean_path': pair['clean_path'],
                'noisy_path': pair['noisy_path']
            })
            all_results.append(results)
            successful_count += 1
    
    print(f"成功处理 {successful_count}/{len(audio_pairs)} 个音频对")
    
    # 保存结果到CSV
    if all_results:
        save_batch_results(all_results, output_dir)
        plot_batch_analysis(all_results, output_dir)
    
    return all_results

def save_batch_results(all_results, output_dir):
    """保存批量处理结果到CSV文件"""
    # 提取指标数据
    data = []
    for result in all_results:
        row = {
            'base_name': result['base_name'],
            'keyword': result['keyword'],
            'snr_noisy': result['snr_noisy'],
            'snr_enhanced': result['snr_enhanced'],
            'sdr_enhanced': result['sdr_enhanced'],
            'snr_improvement': result['snr_improvement'],
            'mfcc_similarity': result['mfcc_similarity'],
            # 'pesq': result['pesq'] if result['pesq'] is not None else 'N/A',
            'stoi': result['stoi'] if result['stoi'] is not None else 'N/A'
        }
        data.append(row)
    
    df = pd.DataFrame(data)
    csv_path = os.path.join(output_dir, 'batch_metrics.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8')
    
    # 保存统计摘要
    summary_path = os.path.join(output_dir, 'statistical_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("批量处理统计摘要\n")
        f.write("=" * 50 + "\n")
        f.write(f"总文件数: {len(all_results)}\n")
        f.write(f"关键词数量: {df['keyword'].nunique()}\n")
        f.write("\n指标统计:\n")
        
        metrics = ['snr_noisy', 'snr_enhanced', 'snr_improvement', 'mfcc_similarity']
        for metric in metrics:
            f.write(f"{metric}: {df[metric].mean():.4f} ± {df[metric].std():.4f}\n")
    
    print(f"结果已保存到: {output_dir}")

def plot_batch_analysis(all_results, output_dir):
    """绘制批量分析图表"""
    # 准备数据
    df = pd.DataFrame([{
        'base_name': r['base_name'],
        'keyword': r['keyword'],
        'snr_noisy': r['snr_noisy'],
        'snr_enhanced': r['snr_enhanced'],
        'snr_improvement': r['snr_improvement'],
        'mfcc_similarity': r['mfcc_similarity']
    } for r in all_results])
    
    # 创建图表
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. SNR改进分布
    axes[0, 0].hist(df['snr_improvement'], bins=20, alpha=0.7, color='skyblue')
    axes[0, 0].axvline(df['snr_improvement'].mean(), color='red', linestyle='--', 
                      label=f'均值: {df["snr_improvement"].mean():.2f} dB')
    axes[0, 0].set_xlabel('SNR改进 (dB)')
    axes[0, 0].set_ylabel('频数')
    axes[0, 0].set_title('SNR改进分布')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 按关键词的SNR改进
    keyword_snr = df.groupby('keyword')['snr_improvement'].mean().sort_values()
    axes[0, 1].bar(range(len(keyword_snr)), keyword_snr.values, color='lightgreen')
    axes[0, 1].set_xticks(range(len(keyword_snr)))
    axes[0, 1].set_xticklabels(keyword_snr.index, rotation=45)
    axes[0, 1].set_xlabel('关键词')
    axes[0, 1].set_ylabel('平均SNR改进 (dB)')
    axes[0, 1].set_title('各关键词平均SNR改进')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. MFCC相似度分布
    axes[0, 2].hist(df['mfcc_similarity'], bins=20, alpha=0.7, color='orange')
    axes[0, 2].axvline(df['mfcc_similarity'].mean(), color='red', linestyle='--',
                      label=f'均值: {df["mfcc_similarity"].mean():.3f}')
    axes[0, 2].set_xlabel('MFCC相似度')
    axes[0, 2].set_ylabel('频数')
    axes[0, 2].set_title('MFCC相似度分布')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. SNR改进与MFCC相似度关系
    axes[1, 0].scatter(df['snr_improvement'], df['mfcc_similarity'], alpha=0.6)
    axes[1, 0].set_xlabel('SNR改进 (dB)')
    axes[1, 0].set_ylabel('MFCC相似度')
    axes[1, 0].set_title('SNR改进 vs MFCC相似度')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. 处理前后SNR对比
    x_pos = np.arange(len(df))
    width = 0.35
    axes[1, 1].bar(x_pos - width/2, df['snr_noisy'], width, label='带噪SNR', alpha=0.7)
    axes[1, 1].bar(x_pos + width/2, df['snr_enhanced'], width, label='降噪SNR', alpha=0.7)
    axes[1, 1].set_xlabel('样本索引')
    axes[1, 1].set_ylabel('SNR (dB)')
    axes[1, 1].set_title('处理前后SNR对比')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. 各指标箱线图
    metrics_data = [df['snr_noisy'], df['snr_enhanced'], df['snr_improvement']]
    axes[1, 2].boxplot(metrics_data, labels=['带噪SNR', '降噪SNR', 'SNR改进'])
    axes[1, 2].set_ylabel('dB')
    axes[1, 2].set_title('各指标分布箱线图')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'batch_analysis.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # 保存详细统计报告
    save_detailed_report(df, output_dir)

def save_detailed_report(df, output_dir):
    """保存详细统计报告"""
    report_path = os.path.join(output_dir, 'detailed_analysis_report.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("详细分析报告\n")
        f.write("=" * 60 + "\n\n")
        
        # 基本统计
        f.write("1. 基本统计信息:\n")
        f.write(f"   总样本数: {len(df)}\n")
        f.write(f"   关键词数量: {df['keyword'].nunique()}\n")
        f.write(f"   关键词列表: {', '.join(df['keyword'].unique())}\n\n")
        
        # 各指标统计
        metrics = {
            'snr_noisy': '带噪SNR (dB)',
            'snr_enhanced': '降噪SNR (dB)', 
            'snr_improvement': 'SNR改进 (dB)',
            'mfcc_similarity': 'MFCC相似度'
        }
        
        f.write("2. 各指标统计:\n")
        for metric, desc in metrics.items():
            f.write(f"   {desc}:\n")
            f.write(f"     均值: {df[metric].mean():.4f}\n")
            f.write(f"     标准差: {df[metric].std():.4f}\n")
            f.write(f"     最小值: {df[metric].min():.4f}\n")
            f.write(f"     最大值: {df[metric].max():.4f}\n")
            f.write(f"     中位数: {df[metric].median():.4f}\n\n")
        
        # 按关键词统计
        f.write("3. 按关键词统计SNR改进:\n")
        keyword_stats = df.groupby('keyword')['snr_improvement'].agg(['mean', 'std', 'count'])
        for keyword, row in keyword_stats.iterrows():
            f.write(f"   {keyword}: {row['mean']:.2f} ± {row['std']:.2f} dB (n={row['count']})\n")
        
        # 性能评估
        f.write(f"\n4. 性能评估:\n")
        positive_improvement = len(df[df['snr_improvement'] > 0])
        f.write(f"   SNR改进为正的样本: {positive_improvement}/{len(df)} ({positive_improvement/len(df)*100:.1f}%)\n")
        
        good_improvement = len(df[df['snr_improvement'] > 1.0])
        f.write(f"   SNR改进>1dB的样本: {good_improvement}/{len(df)} ({good_improvement/len(df)*100:.1f}%)\n")

# ---------- 主函数 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser(description='批量音频降噪对比分析')
    parser.add_argument('--clean_dir', default='./datasets/test_10item_0dB/clean', 
                       help='干净音频目录')
    parser.add_argument('--noisy_dir', default='./datasets/test_10item_0dB/noisy', 
                       help='带噪音频目录')
    parser.add_argument('--model_path', default='./bSE2+KWS_10item_0dB_weights_binaryNN/final.weights.h5', 
                       help='模型权重路径')
    parser.add_argument('--output_dir', default='./batch_results', 
                       help='输出目录')
    parser.add_argument('--max_files', type=int, default=300, 
                       help='最大处理文件数')
    parser.add_argument('--single_mode', action='store_true',
                       help='单文件模式（使用原有参数）')
    
    args = parser.parse_args()
    
    # 加载模型
    model = None
    if args.model_path and os.path.exists(args.model_path):
        try:
            from joint_quant import BinaryJointModel
            model = BinaryJointModel()
            
            # 构建模型
            dummy_input = tf.random.normal([1, 30, N_MFCC])
            _ = model(dummy_input, training=False)
            
            model.load_weights(args.model_path)
            print("模型加载成功")
        except Exception as e:
            print(f"模型加载失败: {e}")
            model = None
    else:
        print("未提供模型路径或模型文件不存在，将进行无降噪处理")
    
    if args.single_mode:
        # 单文件模式（原有功能）
        from calc1 import calculate_snr, calculate_sdr
        results = process_audio_comparison(
            args.noisy_dir,  # 这里作为单文件路径
            args.clean_dir,  # 这里作为单文件路径
            model,
            args.output_dir
        )
    else:
        # 批量处理模式
        all_results = batch_process_audio_pairs(
            args.clean_dir,
            args.noisy_dir, 
            model,
            args.max_files,
            args.output_dir
        )
        
        if all_results:
            avg_improvement = np.mean([r['snr_improvement'] for r in all_results])
            print(f"\n批量处理完成！平均SNR改进: {avg_improvement:.2f} dB")
            print(f"详细结果保存在: {args.output_dir}")

if __name__ == '__main__':
    main()