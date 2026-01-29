#!/usr/bin/env python3
"""
简化的音频质量评估工具 - 仅基于MFCC特征比较
"""

import os
import numpy as np
import tensorflow as tf
import librosa
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings('ignore')

# 设置matplotlib参数避免字体错误
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

def ensure_numpy(data):
    """确保数据是NumPy数组"""
    if tf.is_tensor(data):
        return data.numpy()
    return data

def ensure_float32(data):
    """确保数据是float32类型的NumPy数组"""
    data = ensure_numpy(data)
    return data.astype(np.float32)

def safe_colorbar(mappable, ax, **kwargs):
    """安全创建colorbar，避免空数据错误"""
    try:
        if mappable is not None and mappable.get_array() is not None:
            plt.colorbar(mappable, ax=ax, **kwargs)
            return True
        return False
    except Exception as e:
        print(f"  创建colorbar失败: {e}")
        return False

# ---------- MFCC特征可视化函数 ----------

def plot_mfcc_comparison(clean_mfcc, noisy_mfcc, enhanced_mfcc, output_path, sr=16000):
    """绘制MFCC特征对比图"""
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('MFCC Feature Comparison', fontsize=16, fontweight='bold')
        
        # 确保所有MFCC形状一致且有数据
        min_frames = min(clean_mfcc.shape[0], noisy_mfcc.shape[0], enhanced_mfcc.shape[0])
        if min_frames == 0:
            print("  MFCC数据为空，跳过绘图")
            plt.close()
            return False
            
        clean_mfcc = clean_mfcc[:min_frames, :]
        noisy_mfcc = noisy_mfcc[:min_frames, :]
        enhanced_mfcc = enhanced_mfcc[:min_frames, :]
        
        # 1. 干净音频MFCC
        if clean_mfcc.size > 0:
            im1 = axes[0, 0].imshow(clean_mfcc.T, aspect='auto', origin='lower', 
                                   extent=[0, min_frames, 0, clean_mfcc.shape[1]], cmap='viridis')
            axes[0, 0].set_title('Clean Audio MFCC', fontsize=12, fontweight='bold')
            axes[0, 0].set_ylabel('MFCC Coefficients')
            axes[0, 0].set_xlabel('Frames')
            safe_colorbar(im1, axes[0, 0])
        else:
            axes[0, 0].text(0.5, 0.5, 'No Data', ha='center', va='center', transform=axes[0, 0].transAxes)
            axes[0, 0].set_title('Clean Audio MFCC')
        
        # 2. 带噪音频MFCC
        if noisy_mfcc.size > 0:
            im2 = axes[0, 1].imshow(noisy_mfcc.T, aspect='auto', origin='lower',
                                   extent=[0, min_frames, 0, noisy_mfcc.shape[1]], cmap='viridis')
            axes[0, 1].set_title('Noisy Audio MFCC', fontsize=12, fontweight='bold')
            axes[0, 1].set_ylabel('MFCC Coefficients')
            axes[0, 1].set_xlabel('Frames')
            safe_colorbar(im2, axes[0, 1])
        else:
            axes[0, 1].text(0.5, 0.5, 'No Data', ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Noisy Audio MFCC')
        
        # 3. 增强音频MFCC
        if enhanced_mfcc.size > 0:
            im3 = axes[1, 0].imshow(enhanced_mfcc.T, aspect='auto', origin='lower',
                                   extent=[0, min_frames, 0, enhanced_mfcc.shape[1]], cmap='viridis')
            axes[1, 0].set_title('Enhanced Audio MFCC', fontsize=12, fontweight='bold')
            axes[1, 0].set_ylabel('MFCC Coefficients')
            axes[1, 0].set_xlabel('Frames')
            safe_colorbar(im3, axes[1, 0])
        else:
            axes[1, 0].text(0.5, 0.5, 'No Data', ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Enhanced Audio MFCC')
        
        # 4. MFCC差异对比
        if clean_mfcc.size > 0 and enhanced_mfcc.size > 0:
            enhanced_diff = enhanced_mfcc - clean_mfcc
            
            if enhanced_diff.size > 0:
                vmax = max(np.abs(enhanced_diff).max(), 1e-6)  # 避免除零
                im4 = axes[1, 1].imshow(enhanced_diff.T, aspect='auto', origin='lower',
                                       extent=[0, min_frames, 0, enhanced_diff.shape[1]], 
                                       cmap='RdBu_r', vmin=-vmax, vmax=vmax)
                axes[1, 1].set_title('Enhanced vs Clean MFCC Difference', fontsize=12, fontweight='bold')
                axes[1, 1].set_ylabel('MFCC Coefficients')
                axes[1, 1].set_xlabel('Frames')
                safe_colorbar(im4, axes[1, 1])
            else:
                axes[1, 1].text(0.5, 0.5, 'No Data', ha='center', va='center', transform=axes[1, 1].transAxes)
                axes[1, 1].set_title('MFCC Difference')
        else:
            axes[1, 1].text(0.5, 0.5, 'No Data', ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('MFCC Difference')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  MFCC对比图已保存: {output_path}")
        return True
        
    except Exception as e:
        print(f"  绘制MFCC对比图失败: {e}")
        plt.close()
        return False

# ---------- MFCC特征质量评估指标 ----------

def calculate_mfcc_similarity(mfcc1, mfcc2):
    """计算两个MFCC特征之间的相似度"""
    mfcc1 = ensure_float32(mfcc1)
    mfcc2 = ensure_float32(mfcc2)
    
    # 确保形状一致
    if mfcc1.shape != mfcc2.shape:
        min_frames = min(mfcc1.shape[0], mfcc2.shape[0])
        mfcc1 = mfcc1[:min_frames, :]
        mfcc2 = mfcc2[:min_frames, :]
    
    if mfcc1.size == 0 or mfcc2.size == 0:
        return 0.0
    
    # 计算余弦相似度
    mfcc1_flat = mfcc1.flatten()
    mfcc2_flat = mfcc2.flatten()
    
    dot_product = np.dot(mfcc1_flat, mfcc2_flat)
    norm1 = np.linalg.norm(mfcc1_flat)
    norm2 = np.linalg.norm(mfcc2_flat)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)

def calculate_mfcc_distance(mfcc1, mfcc2, metric='euclidean'):
    """计算MFCC特征之间的距离"""
    mfcc1 = ensure_float32(mfcc1)
    mfcc2 = ensure_float32(mfcc2)
    
    # 确保形状一致
    if mfcc1.shape != mfcc2.shape:
        min_frames = min(mfcc1.shape[0], mfcc2.shape[0])
        mfcc1 = mfcc1[:min_frames, :]
        mfcc2 = mfcc2[:min_frames, :]
    
    if mfcc1.size == 0 or mfcc2.size == 0:
        return float('inf')
    
    if metric == 'euclidean':
        return np.sqrt(np.sum((mfcc1 - mfcc2) ** 2))
    elif metric == 'manhattan':
        return np.sum(np.abs(mfcc1 - mfcc2))
    elif metric == 'cosine':
        similarity = calculate_mfcc_similarity(mfcc1, mfcc2)
        return 1 - similarity
    else:
        raise ValueError(f"Unsupported distance metric: {metric}")

def calculate_mfcc_correlation(mfcc1, mfcc2):
    """计算MFCC特征之间的相关系数"""
    mfcc1 = ensure_float32(mfcc1)
    mfcc2 = ensure_float32(mfcc2)
    
    # 确保形状一致
    if mfcc1.shape != mfcc2.shape:
        min_frames = min(mfcc1.shape[0], mfcc2.shape[0])
        mfcc1 = mfcc1[:min_frames, :]
        mfcc2 = mfcc2[:min_frames, :]
    
    if mfcc1.size == 0 or mfcc2.size == 0:
        return 0.0
    
    # 计算每维MFCC的相关系数，然后取平均
    correlations = []
    for i in range(mfcc1.shape[1]):
        if len(mfcc1[:, i]) > 1 and len(mfcc2[:, i]) > 1:
            corr = np.corrcoef(mfcc1[:, i], mfcc2[:, i])[0, 1]
            if not np.isnan(corr):
                correlations.append(corr)
    
    return np.mean(correlations) if correlations else 0.0

def calculate_all_mfcc_metrics(clean_mfcc, processed_mfcc):
    """计算所有MFCC相关的质量指标"""
    start_time = time.time()
    
    metrics = {
        'mfcc_similarity': calculate_mfcc_similarity(clean_mfcc, processed_mfcc),
        'mfcc_euclidean_distance': calculate_mfcc_distance(clean_mfcc, processed_mfcc, 'euclidean'),
        'mfcc_cosine_distance': calculate_mfcc_distance(clean_mfcc, processed_mfcc, 'cosine'),
        'mfcc_correlation': calculate_mfcc_correlation(clean_mfcc, processed_mfcc)
    }
    
    print(f"    MFCC metrics calculated: {time.time() - start_time:.2f}s")
    
    return metrics

# ---------- 简化的评估函数 ----------

def evaluate_audio_quality_mfcc_only(data_dir, model=None, num_samples=20, output_dir='./audio_quality_results', save_plots=True):
    """仅基于MFCC特征的音频质量评估"""
    from similarity import scan_paired_dataset, read_wave, extract_mfcc
    
    os.makedirs(output_dir, exist_ok=True)
    
    if save_plots:
        audio_output_dir = os.path.join(output_dir, 'mfcc_comparison')
        os.makedirs(audio_output_dir, exist_ok=True)
        print(f"MFCC comparison plots will be saved to: {audio_output_dir}")
    
    pairs = scan_paired_dataset(data_dir)
    if len(pairs) == 0:
        print("No paired data found")
        return
    
    if len(pairs) > num_samples:
        import random
        pairs = random.sample(pairs, num_samples)
    
    print(f"\nStarting MFCC-only evaluation of {len(pairs)} samples...")
    
    total_metrics = {
        'noisy_vs_clean': {
            'mfcc_similarity': 0, 'mfcc_euclidean_distance': 0, 
            'mfcc_cosine_distance': 0, 'mfcc_correlation': 0
        },
        'enhanced_vs_clean': {
            'mfcc_similarity': 0, 'mfcc_euclidean_distance': 0, 
            'mfcc_cosine_distance': 0, 'mfcc_correlation': 0
        }
    }
    
    successful_samples = 0
    
    for i, (noisy_path, clean_path, keyword) in enumerate(pairs):
        print(f"\n[{i+1}/{len(pairs)}] Processing: {keyword}")
        sample_start = time.time()
        
        try:
            # 1. 读取原始音频
            print("  Reading original audio...")
            noisy_audio = read_wave(noisy_path)
            clean_audio = read_wave(clean_path)
            
            # 确保是NumPy数组
            noisy_audio = ensure_float32(noisy_audio)
            clean_audio = ensure_float32(clean_audio)
            
            # 确保音频长度一致
            min_len = min(len(noisy_audio), len(clean_audio))
            if min_len < 16000:  # 至少1秒
                print("  Audio too short, skipping")
                continue
                
            noisy_audio = noisy_audio[:min_len]
            clean_audio = clean_audio[:min_len]
            
            # 2. 提取MFCC特征
            print("  Extracting MFCC features...")
            clean_mfcc = extract_mfcc(clean_audio)
            noisy_mfcc = extract_mfcc(noisy_audio)
            
            clean_mfcc = ensure_numpy(clean_mfcc)
            noisy_mfcc = ensure_numpy(noisy_mfcc)
            
            # 3. 模型降噪 - 获取增强后的MFCC
            enhanced_mfcc = None
            if model is not None:
                print("  Using model for denoising...")
                noisy_mfcc_expanded = tf.expand_dims(noisy_mfcc, 0)
                pred, enhanced_mfcc = model(noisy_mfcc_expanded, training=False)
                enhanced_mfcc = tf.squeeze(enhanced_mfcc, 0)
                enhanced_mfcc = ensure_numpy(enhanced_mfcc)
                print("  Model denoising completed")
            else:
                print("  No model, using noisy MFCC as baseline")
                enhanced_mfcc = noisy_mfcc  # 如果没有模型，使用带噪MFCC作为比较基准
            
            # 4. 保存MFCC对比图
            if save_plots:
                print("  Saving MFCC comparison plot...")
                keyword_dir = os.path.join(audio_output_dir, f"sample_{i+1:02d}_{keyword}")
                os.makedirs(keyword_dir, exist_ok=True)
                
                plot_mfcc_comparison(
                    clean_mfcc, noisy_mfcc, enhanced_mfcc,
                    os.path.join(keyword_dir, 'mfcc_comparison.png')
                )
            
            # 5. 计算质量指标
            print("  Calculating MFCC quality metrics...")
            
            # 带噪音频 vs 干净音频
            noisy_metrics = calculate_all_mfcc_metrics(clean_mfcc, noisy_mfcc)
            
            # 增强音频 vs 干净音频  
            enhanced_metrics = calculate_all_mfcc_metrics(clean_mfcc, enhanced_mfcc)
            
            # 6. 累加结果
            for metric in total_metrics['noisy_vs_clean'].keys():
                if metric in noisy_metrics:
                    total_metrics['noisy_vs_clean'][metric] += noisy_metrics[metric]
                    total_metrics['enhanced_vs_clean'][metric] += enhanced_metrics[metric]
            
            successful_samples += 1
            
            # 显示关键改进
            mfcc_sim_improvement = enhanced_metrics['mfcc_similarity'] - noisy_metrics['mfcc_similarity']
            
            print(f"  ✓ Sample completed: "
                  f"MFCC similarity {noisy_metrics['mfcc_similarity']:.3f} → {enhanced_metrics['mfcc_similarity']:.3f} (+{mfcc_sim_improvement:+.3f}), "
                  f"Time: {time.time() - sample_start:.2f}s")
                
        except Exception as e:
            print(f"  ✗ Processing failed: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if successful_samples == 0:
        print("\nNo successfully processed samples")
        return None
    
    # 计算平均结果
    avg_metrics = {
        'noisy_vs_clean': {k: v / successful_samples for k, v in total_metrics['noisy_vs_clean'].items()},
        'enhanced_vs_clean': {k: v / successful_samples for k, v in total_metrics['enhanced_vs_clean'].items()}
    }
    
    # 打印结果
    print("\n" + "="*60)
    print("MFCC-only Audio Quality Evaluation Results")
    print("="*60)
    
    print(f"\nAverage MFCC metrics (based on {successful_samples} samples):")
    print("\nNoisy audio vs Clean audio:")
    for metric, value in avg_metrics['noisy_vs_clean'].items():
        print(f"  {metric:25}: {value:.4f}")
    
    print("\nEnhanced audio vs Clean audio:")
    for metric, value in avg_metrics['enhanced_vs_clean'].items():
        improvement = value - avg_metrics['noisy_vs_clean'][metric]
        if 'distance' in metric:
            # 对于距离指标，负改进表示更好
            improvement_sign = "+" if improvement >= 0 else ""
            print(f"  {metric:25}: {value:.4f} ({improvement_sign}{improvement:.4f})")
        else:
            # 对于相似度指标，正改进表示更好
            improvement_sign = "+" if improvement >= 0 else ""
            print(f"  {metric:25}: {value:.4f} ({improvement_sign}{improvement:.4f})")
    
    # 保存结果
    results = {
        'average_metrics': avg_metrics,
        'num_samples': successful_samples,
        'model_used': model is not None,
        'plots_saved': save_plots,
        'evaluation_method': 'MFCC_only_analysis'
    }
    
    if save_plots:
        results['output_directory'] = audio_output_dir
    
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
    
    with open(os.path.join(output_dir, 'mfcc_quality_results.json'), 'w') as f:
        json.dump(convert_numpy_types(results), f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to: {output_dir}")
    if save_plots:
        print(f"MFCC comparison plots saved to: {audio_output_dir}")
    return results

# ---------- 主函数 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser(description='MFCC-only Audio Quality Evaluation Tool')
    parser.add_argument('--data_dir', default='./datasets/test_10item_0dB', help='Data directory')
    parser.add_argument('--model_path', default='./bSE2+KWS_10item_0dB_weights_binaryNN/final.weights.h5', help='Pretrained model weights path')
    parser.add_argument('--num_samples', type=int, default=500, help='Number of evaluation samples')
    parser.add_argument('--output_dir', default='./audio_quality_results', help='Output directory')
    parser.add_argument('--save_plots', action='store_true', default=False, help='Save MFCC comparison plots')
    
    args = parser.parse_args()
    
    model = None
    if args.model_path:
        try:
            from similarity import load_joint_model
            model = load_joint_model(args.model_path)
            print("Model loaded successfully")
        except Exception as e:
            print(f"Failed to load model: {e}")
    
    results = evaluate_audio_quality_mfcc_only(
        data_dir=args.data_dir,
        model=model,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        save_plots=args.save_plots
    )
    
    if results:
        print("\n✓ MFCC-only audio quality evaluation completed!")
        print("✓ MFCC comparison plots saved")
    else:
        print("\n✗ Evaluation failed")

if __name__ == '__main__':
    main()