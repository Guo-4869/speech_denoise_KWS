#!/usr/bin/env python3
"""
MFCC特征空间直接评估 - 修复版
随机选择文件进行批量处理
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
import random
from scipy.spatial.distance import cosine
warnings.filterwarnings('ignore')
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
# ---------- 统一的MFCC参数 ----------
SR = 16000
N_MFCC = 10
FRAME_LEN = 1024
FRAME_STEP = 512
N_MELS = 80

# ---------- 统一的MFCC提取函数 ----------
def extract_mfcc_consistent(audio, sr=SR, n_mfcc=N_MFCC, frame_len=FRAME_LEN, frame_step=FRAME_STEP):
    """与joint_quant.py完全一致的MFCC提取函数"""
    if isinstance(audio, tf.Tensor):
        audio = audio.numpy()
    
    if len(audio) > sr:
        audio = audio[:sr]
    elif len(audio) < sr:
        audio = np.pad(audio, (0, sr - len(audio)))
    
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
    
    mfcc = mfcc.T
    mfcc_quantized = quantize_to_8bit(mfcc)
    
    return mfcc_quantized

def quantize_to_8bit(x, min_val=-100.0, max_val=100.0):
    """8位量化函数"""
    x = np.clip(x, min_val, max_val)
    x_quantized = (x - min_val) / (max_val - min_val) * 255.0
    x_quantized = np.round(x_quantized).astype(np.float32)
    x_quantized = (x_quantized / 255.0) * 2.0 - 1.0
    return x_quantized

# ---------- MFCC特征空间评估函数 ----------
def evaluate_in_mfcc_space(clean_mfcc, noisy_mfcc, enhanced_mfcc):
    """在MFCC特征空间直接评估"""
    
    # 确保形状一致
    min_time = min(clean_mfcc.shape[0], noisy_mfcc.shape[0], enhanced_mfcc.shape[0])
    clean_mfcc = clean_mfcc[:min_time, :]
    noisy_mfcc = noisy_mfcc[:min_time, :]
    enhanced_mfcc = enhanced_mfcc[:min_time, :]
    
    # 1. MSE指标
    mse_noisy = np.mean((clean_mfcc - noisy_mfcc) ** 2)
    mse_enhanced = np.mean((clean_mfcc - enhanced_mfcc) ** 2)
    mse_improvement = mse_noisy - mse_enhanced
    mse_improvement_ratio = mse_improvement / (mse_noisy + 1e-8)
    
    # 2. MAE指标
    mae_noisy = np.mean(np.abs(clean_mfcc - noisy_mfcc))
    mae_enhanced = np.mean(np.abs(clean_mfcc - enhanced_mfcc))
    mae_improvement = mae_noisy - mae_enhanced
    mae_improvement_ratio = mae_improvement / (mae_noisy + 1e-8)
    
    # 3. 余弦相似度
    def calc_cosine_sim(mfcc1, mfcc2):
        flat1 = mfcc1.flatten()
        flat2 = mfcc2.flatten()
        min_len = min(len(flat1), len(flat2))
        return 1 - cosine(flat1[:min_len], flat2[:min_len])
    
    cos_sim_noisy = calc_cosine_sim(clean_mfcc, noisy_mfcc)
    cos_sim_enhanced = calc_cosine_sim(clean_mfcc, enhanced_mfcc)
    cos_sim_improvement = cos_sim_enhanced - cos_sim_noisy
    
    # 4. 相关系数
    def calc_correlation(mfcc1, mfcc2):
        correlations = []
        for i in range(mfcc1.shape[1]):
            corr = np.corrcoef(mfcc1[:, i], mfcc2[:, i])[0, 1]
            if not np.isnan(corr):
                correlations.append(corr)
        return np.mean(correlations) if correlations else 0
    
    corr_noisy = calc_correlation(clean_mfcc, noisy_mfcc)
    corr_enhanced = calc_correlation(clean_mfcc, enhanced_mfcc)
    corr_improvement = corr_enhanced - corr_noisy
    
    # 5. 频谱动态范围相似度
    def spectral_dynamic_similarity(mfcc1, mfcc2):
        # 计算每帧的动态范围（最大值-最小值）
        dynamic1 = np.max(mfcc1, axis=1) - np.min(mfcc1, axis=1)
        dynamic2 = np.max(mfcc2, axis=1) - np.min(mfcc2, axis=1)
        min_len = min(len(dynamic1), len(dynamic2))
        return np.corrcoef(dynamic1[:min_len], dynamic2[:min_len])[0, 1]
    
    dynamic_sim_noisy = spectral_dynamic_similarity(clean_mfcc, noisy_mfcc)
    dynamic_sim_enhanced = spectral_dynamic_similarity(clean_mfcc, enhanced_mfcc)
    dynamic_improvement = dynamic_sim_enhanced - dynamic_sim_noisy
    
    # 6. 计算综合改进分数
    overall_improvement = (mse_improvement_ratio + mae_improvement_ratio + 
                          cos_sim_improvement + corr_improvement + dynamic_improvement) / 5
    
    results = {
        # 基础误差指标
        'mse_noisy': mse_noisy,
        'mse_enhanced': mse_enhanced,
        'mse_improvement': mse_improvement,
        'mse_improvement_ratio': mse_improvement_ratio,
        
        'mae_noisy': mae_noisy,
        'mae_enhanced': mae_enhanced,
        'mae_improvement': mae_improvement,
        'mae_improvement_ratio': mae_improvement_ratio,
        
        # 相似度指标
        'cosine_sim_noisy': cos_sim_noisy,
        'cosine_sim_enhanced': cos_sim_enhanced,
        'cosine_improvement': cos_sim_improvement,
        
        'correlation_noisy': corr_noisy,
        'correlation_enhanced': corr_enhanced,
        'correlation_improvement': corr_improvement,
        
        'dynamic_sim_noisy': dynamic_sim_noisy,
        'dynamic_sim_enhanced': dynamic_sim_enhanced,
        'dynamic_improvement': dynamic_improvement,
        
        # 综合评分
        'overall_improvement': overall_improvement
    }
    
    return results

# ---------- 降噪处理函数 ----------
def denoise_mfcc_correct(model, noisy_mfcc):
    """正确使用降噪网络处理MFCC"""
    try:
        if len(noisy_mfcc.shape) == 2:
            noisy_mfcc_expanded = np.expand_dims(noisy_mfcc, 0)
        else:
            noisy_mfcc_expanded = noisy_mfcc
        
        if hasattr(model, 'den'):
            enhanced_mfcc = model.den(noisy_mfcc_expanded, training=False)
        else:
            _, enhanced_mfcc = model(noisy_mfcc_expanded, training=False)
        
        enhanced_mfcc = tf.squeeze(enhanced_mfcc, 0).numpy()
        return enhanced_mfcc
        
    except Exception as e:
        print(f"降噪处理错误: {e}")
        return noisy_mfcc

# ---------- 随机文件选择函数 ----------
def find_matching_audio_pairs_random(clean_dir, noisy_dir, max_files=50, random_seed=42):
    """
    随机找到匹配的干净和带噪音频文件对
    """
    random.seed(random_seed)
    audio_pairs = []
    
    # 获取所有干净音频文件
    clean_files = {}
    for clean_file in Path(clean_dir).rglob('*.wav'):
        if clean_file.is_file():
            base_name = clean_file.stem.split('+')[0]
            clean_files[base_name] = clean_file
    
    # 在带噪目录中查找匹配文件
    for noisy_file in Path(noisy_dir).rglob('*.wav'):
        if noisy_file.is_file():
            base_name = noisy_file.stem.split('+')[0]
            
            if base_name in clean_files:
                clean_path = clean_files[base_name]
                noisy_path = noisy_file
                
                # 检查文件是否可读
                try:
                    librosa.load(str(clean_path), sr=SR, duration=0.1)
                    librosa.load(str(noisy_path), sr=SR, duration=0.1)
                    
                    keyword = noisy_file.parent.name
                    
                    audio_pairs.append({
                        'clean_path': str(clean_path),
                        'noisy_path': str(noisy_path),
                        'keyword': keyword,
                        'base_name': base_name
                    })
                except Exception as e:
                    print(f"跳过无法读取的文件对: {base_name}, 错误: {e}")
                    continue
    
    print(f"找到 {len(audio_pairs)} 对匹配的音频文件")
    
    # 随机选择文件
    if max_files and len(audio_pairs) > max_files:
        selected_pairs = random.sample(audio_pairs, max_files)
        print(f"随机选择 {max_files} 个文件进行处理")
        return selected_pairs
    else:
        return audio_pairs

# ---------- 单个音频对处理函数 ----------
def process_single_audio_pair_mfcc(clean_path, noisy_path, model=None):
    """在MFCC空间处理单个音频对"""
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
        
        # 在MFCC空间评估
        mfcc_metrics = evaluate_in_mfcc_space(clean_mfcc, noisy_mfcc, enhanced_mfcc)
        
        results = {
            'clean_mfcc': clean_mfcc,
            'noisy_mfcc': noisy_mfcc,
            'enhanced_mfcc': enhanced_mfcc,
            'clean_audio': clean_audio,
            'noisy_audio': noisy_audio
        }
        results.update(mfcc_metrics)
        
        return results
        
    except Exception as e:
        print(f"处理音频对失败 {clean_path} - {noisy_path}: {e}")
        import traceback
        traceback.print_exc()
        return None

# ---------- 批量处理函数 ----------
def batch_process_mfcc_evaluation(clean_dir, noisy_dir, model=None, max_files=50, 
                                 output_dir='./mfcc_results', random_seed=42):
    """批量MFCC评估处理"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 随机找到匹配的音频对
    audio_pairs = find_matching_audio_pairs_random(clean_dir, noisy_dir, max_files, random_seed)
    
    if not audio_pairs:
        print("未找到匹配的音频文件对！")
        return None
    
    all_results = []
    successful_count = 0
    
    print(f"开始批量处理 {len(audio_pairs)} 个音频对...")
    
    for i, pair in enumerate(audio_pairs):
        print(f"处理进度: {i+1}/{len(audio_pairs)} - {pair['base_name']}")
        
        results = process_single_audio_pair_mfcc(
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
            
            # 打印当前结果
            print(f"  MSE改进: {results['mse_improvement_ratio']:.3f}, "
                  f"余弦改进: {results['cosine_improvement']:.3f}, "
                  f"综合改进: {results['overall_improvement']:.3f}")
    
    print(f"成功处理 {successful_count}/{len(audio_pairs)} 个音频对")
    
    # 保存结果
    if all_results:
        save_mfcc_results(all_results, output_dir)
        plot_mfcc_analysis(all_results, output_dir)
        generate_detailed_report(all_results, output_dir)
    
    return all_results

# ---------- 结果保存函数 ----------
def save_mfcc_results(all_results, output_dir):
    """保存MFCC评估结果"""
    # 提取指标数据
    data = []
    for result in all_results:
        row = {
            'base_name': result['base_name'],
            'keyword': result['keyword'],
            # 误差指标
            'mse_noisy': result['mse_noisy'],
            'mse_enhanced': result['mse_enhanced'],
            'mse_improvement': result['mse_improvement'],
            'mse_improvement_ratio': result['mse_improvement_ratio'],
            
            'mae_noisy': result['mae_noisy'],
            'mae_enhanced': result['mae_enhanced'],
            'mae_improvement': result['mae_improvement'],
            'mae_improvement_ratio': result['mae_improvement_ratio'],
            
            # 相似度指标
            'cosine_sim_noisy': result['cosine_sim_noisy'],
            'cosine_sim_enhanced': result['cosine_sim_enhanced'],
            'cosine_improvement': result['cosine_improvement'],
            
            'correlation_noisy': result['correlation_noisy'],
            'correlation_enhanced': result['correlation_enhanced'],
            'correlation_improvement': result['correlation_improvement'],
            
            'dynamic_sim_noisy': result['dynamic_sim_noisy'],
            'dynamic_sim_enhanced': result['dynamic_sim_enhanced'],
            'dynamic_improvement': result['dynamic_improvement'],
            
            # 综合指标
            'overall_improvement': result['overall_improvement']
        }
        data.append(row)
    
    df = pd.DataFrame(data)
    csv_path = os.path.join(output_dir, 'mfcc_evaluation_metrics.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8')
    
    print(f"MFCC评估结果已保存到: {csv_path}")
    return df

# ---------- 可视化分析函数 ----------
def plot_mfcc_analysis(all_results, output_dir):
    """绘制MFCC分析图表"""
    df = pd.DataFrame([{
        'base_name': r['base_name'],
        'keyword': r['keyword'],
        'mse_improvement_ratio': r['mse_improvement_ratio'],
        'cosine_improvement': r['cosine_improvement'],
        'correlation_improvement': r['correlation_improvement'],
        'overall_improvement': r['overall_improvement']
    } for r in all_results])
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. 综合改进分布
    axes[0, 0].hist(df['overall_improvement'], bins=20, alpha=0.7, color='skyblue')
    axes[0, 0].axvline(df['overall_improvement'].mean(), color='red', linestyle='--', 
                      label=f'均值: {df["overall_improvement"].mean():.3f}')
    axes[0, 0].set_xlabel('综合改进分数')
    axes[0, 0].set_ylabel('频数')
    axes[0, 0].set_title('综合改进分布')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 各指标改进箱线图
    improvement_metrics = ['mse_improvement_ratio', 'cosine_improvement', 'correlation_improvement']
    axes[0, 1].boxplot([df[metric] for metric in improvement_metrics], 
                      labels=['MSE改进比', '余弦改进', '相关改进'])
    axes[0, 1].set_ylabel('改进分数')
    axes[0, 1].set_title('各指标改进分布')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 按关键词的平均改进
    keyword_improvement = df.groupby('keyword')['overall_improvement'].mean().sort_values()
    axes[0, 2].bar(range(len(keyword_improvement)), keyword_improvement.values, color='lightgreen')
    axes[0, 2].set_xticks(range(len(keyword_improvement)))
    axes[0, 2].set_xticklabels(keyword_improvement.index, rotation=45)
    axes[0, 2].set_xlabel('关键词')
    axes[0, 2].set_ylabel('平均综合改进')
    axes[0, 2].set_title('各关键词平均改进')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 改进分数散点矩阵
    metrics = ['mse_improvement_ratio', 'cosine_improvement', 'overall_improvement']
    for i, metric1 in enumerate(metrics):
        for j, metric2 in enumerate(metrics):
            if i > j:
                axes[1, 0].scatter(df[metric1], df[metric2], alpha=0.6)
                axes[1, 0].set_xlabel(metric1)
                axes[1, 0].set_ylabel(metric2)
                axes[1, 0].set_title('改进指标相关性')
                axes[1, 0].grid(True, alpha=0.3)
                break
        break
    
    # 5. 累积改进分布
    sorted_improvement = np.sort(df['overall_improvement'])
    cumulative = np.arange(1, len(sorted_improvement) + 1) / len(sorted_improvement)
    axes[1, 1].plot(sorted_improvement, cumulative, linewidth=2)
    axes[1, 1].set_xlabel('综合改进分数')
    axes[1, 1].set_ylabel('累积比例')
    axes[1, 1].set_title('累积改进分布')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. 性能统计
    positive_improvement = len(df[df['overall_improvement'] > 0])
    axes[1, 2].text(0.1, 0.8, f'总样本数: {len(df)}', fontsize=12)
    axes[1, 2].text(0.1, 0.6, f'正改进样本: {positive_improvement} ({positive_improvement/len(df)*100:.1f}%)', fontsize=12)
    axes[1, 2].text(0.1, 0.4, f'平均改进: {df["overall_improvement"].mean():.3f}', fontsize=12)
    axes[1, 2].text(0.1, 0.2, f'改进标准差: {df["overall_improvement"].std():.3f}', fontsize=12)
    axes[1, 2].set_xlim(0, 1)
    axes[1, 2].set_ylim(0, 1)
    axes[1, 2].set_title('性能统计')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'mfcc_analysis.png'), dpi=300, bbox_inches='tight')
    plt.show()

# ---------- 详细报告生成函数 ----------
def generate_detailed_report(all_results, output_dir):
    """生成详细分析报告"""
    df = pd.DataFrame([{
        'base_name': r['base_name'],
        'keyword': r['keyword'],
        'mse_improvement_ratio': r['mse_improvement_ratio'],
        'cosine_improvement': r['cosine_improvement'],
        'correlation_improvement': r['correlation_improvement'],
        'overall_improvement': r['overall_improvement']
    } for r in all_results])
    
    report_path = os.path.join(output_dir, 'mfcc_evaluation_report.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("MFCC特征空间评估报告\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("1. 基本统计信息:\n")
        f.write(f"   总样本数: {len(df)}\n")
        f.write(f"   关键词数量: {df['keyword'].nunique()}\n")
        f.write(f"   关键词列表: {', '.join(df['keyword'].unique())}\n\n")
        
        f.write("2. 改进指标统计:\n")
        metrics = {
            'mse_improvement_ratio': 'MSE改进比例',
            'cosine_improvement': '余弦相似度改进', 
            'correlation_improvement': '相关系数改进',
            'overall_improvement': '综合改进分数'
        }
        
        for metric, desc in metrics.items():
            f.write(f"   {desc}:\n")
            f.write(f"     均值: {df[metric].mean():.4f}\n")
            f.write(f"     标准差: {df[metric].std():.4f}\n")
            f.write(f"     最小值: {df[metric].min():.4f}\n")
            f.write(f"     最大值: {df[metric].max():.4f}\n")
            f.write(f"     中位数: {df[metric].median():.4f}\n\n")
        
        f.write("3. 性能评估:\n")
        positive_count = len(df[df['overall_improvement'] > 0])
        good_improvement = len(df[df['overall_improvement'] > 0.1])
        excellent_improvement = len(df[df['overall_improvement'] > 0.3])
        
        f.write(f"   正改进样本: {positive_count}/{len(df)} ({positive_count/len(df)*100:.1f}%)\n")
        f.write(f"   良好改进(>0.1): {good_improvement}/{len(df)} ({good_improvement/len(df)*100:.1f}%)\n")
        f.write(f"   优秀改进(>0.3): {excellent_improvement}/{len(df)} ({excellent_improvement/len(df)*100:.1f}%)\n\n")
        
        f.write("4. 按关键词统计:\n")
        keyword_stats = df.groupby('keyword')['overall_improvement'].agg(['mean', 'std', 'count'])
        for keyword, row in keyword_stats.iterrows():
            f.write(f"   {keyword}: {row['mean']:.3f} ± {row['std']:.3f} (n={row['count']})\n")

# ---------- 主函数 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser(description='MFCC特征空间批量评估')
    parser.add_argument('--clean_dir', default='./datasets/test_10item_0dB/clean', 
                       help='干净音频目录')
    parser.add_argument('--noisy_dir', default='./datasets/test_10item_0dB/noisy', 
                       help='带噪音频目录')
    parser.add_argument('--model_path', default='./bSE4+KWS_10item_0dB_weights_binaryNN/final.weights.h5', 
                       help='模型权重路径')
    parser.add_argument('--output_dir', default='./mfcc_results', 
                       help='输出目录')
    parser.add_argument('--max_files', type=int, default=500, 
                       help='最大处理文件数')
    parser.add_argument('--random_seed', type=int, default=42, 
                       help='随机种子')
    
    args = parser.parse_args()
    
    # 加载模型
    model = None
    if args.model_path and os.path.exists(args.model_path):
        try:
            from joint_quant import BinaryJointModel
            model = BinaryJointModel()
            dummy_input = tf.random.normal([1, 30, N_MFCC])
            _ = model(dummy_input, training=False)
            model.load_weights(args.model_path)
            print("模型加载成功")
        except Exception as e:
            print(f"模型加载失败: {e}")
            model = None
    else:
        print("未提供模型路径或模型文件不存在，将进行无降噪处理")
    
    # 批量处理
    all_results = batch_process_mfcc_evaluation(
        args.clean_dir,
        args.noisy_dir, 
        model,
        args.max_files,
        args.output_dir,
        args.random_seed
    )
    
    if all_results:
        avg_improvement = np.mean([r['overall_improvement'] for r in all_results])
        positive_count = len([r for r in all_results if r['overall_improvement'] > 0])
        
        print(f"\n批量处理完成！")
        print(f"平均综合改进: {avg_improvement:.3f}")
        print(f"正改进样本: {positive_count}/{len(all_results)} ({positive_count/len(all_results)*100:.1f}%)")
        print(f"详细结果保存在: {args.output_dir}")

if __name__ == '__main__':
    main()