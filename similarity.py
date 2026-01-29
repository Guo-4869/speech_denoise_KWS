import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from scipy import spatial
from sklearn.metrics import mean_squared_error
import seaborn as sns


# 设置中文字体 
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  
# # 用来正常显示中文标签 
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# ---------- 模型定义（与您的calc.py中一致）----------
# 超参数
SR = 16000
N_MFCC = 10
NUM_CLASSES = 10

# 二值化函数
def binarize(x):
    """二值化函数，使用直通估计器(STE)技巧"""
    binary_w = tf.sign(x)
    return x + tf.stop_gradient(binary_w - x)

class BinaryConv2D(tf.keras.layers.Layer):
    def __init__(self, filters, kernel_size, strides=(1, 1), padding='same', **kwargs):
        super(BinaryConv2D, self).__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        
    def build(self, input_shape):
        self.kernel = self.add_weight(
            shape=(self.kernel_size[0], self.kernel_size[1], input_shape[-1], self.filters),
            initializer='glorot_uniform',
            trainable=True,
            name='kernel'
        )
        self.bias = self.add_weight(
            shape=(self.filters,),
            initializer='zeros',
            trainable=True,
            name='bias'
        )
        
    def call(self, inputs):
        binary_kernel = binarize(self.kernel)
        outputs = tf.nn.conv2d(
            inputs,
            binary_kernel,
            strides=[1, self.strides[0], self.strides[1], 1],
            padding=self.padding.upper()
        )
        outputs = tf.nn.bias_add(outputs, self.bias)
        return outputs

class BinaryDense(tf.keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super(BinaryDense, self).__init__(**kwargs)
        self.units = units
        
    def build(self, input_shape):
        self.kernel = self.add_weight(
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True,
            name='kernel'
        )
        self.bias = self.add_weight(
            shape=(self.units,),
            initializer='zeros',
            trainable=True,
            name='bias'
        )
        
    def call(self, inputs):
        binary_kernel = binarize(self.kernel)
        outputs = tf.matmul(inputs, binary_kernel)
        outputs = tf.nn.bias_add(outputs, self.bias)
        return outputs

class Denoiser(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.c1 = tf.keras.layers.Conv1D(16, 3, padding='same', activation='relu')
        self.gru = tf.keras.layers.GRU(16, return_sequences=True)
        self.output_layer = tf.keras.layers.Conv1D(N_MFCC, 1, padding='same', activation='linear')
    
    def call(self, x):
        x = self.c1(x)
        x = self.gru(x)
        return self.output_layer(x)

class BinaryKWSclassifier(tf.keras.Model):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.reshape = tf.keras.layers.Reshape((-1, N_MFCC, 1))
        self.conv1 = BinaryConv2D(10, (8, 4), padding='same')
        self.bn1 = tf.keras.layers.BatchNormalization(scale=False)
        self.relu1 = tf.keras.layers.ReLU()
        self.dw_conv = tf.keras.layers.DepthwiseConv2D((3, 3), use_bias=False, padding='same')
        self.bn2 = tf.keras.layers.BatchNormalization(scale=False)
        self.relu2 = tf.keras.layers.ReLU()
        self.pw_conv = BinaryConv2D(10, (1, 1), padding='same')
        self.bn3 = tf.keras.layers.BatchNormalization(scale=False)
        self.relu3 = tf.keras.layers.ReLU()
        self.pool = tf.keras.layers.MaxPooling2D((3, 2))
        self.bn4 = tf.keras.layers.BatchNormalization(scale=False)
        self.relu4 = tf.keras.layers.ReLU()
        self.flatten = tf.keras.layers.Flatten()
        self.dense = BinaryDense(num_classes)
        self.bn5 = tf.keras.layers.BatchNormalization(scale=False)
        self.softmax = tf.keras.layers.Activation('softmax')
    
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

class BinaryJointModel(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.den = Denoiser()
        self.kws = BinaryKWSclassifier()
    
    def call(self, x):
        clean = self.den(x)
        pred = self.kws(clean)
        return pred, clean


# ---------- 专门用于MFCC降噪的函数 ----------

class DenoiseOnlyModel(tf.keras.Model):
    """只包含降噪部分的模型"""
    def __init__(self):
        super().__init__()
        self.den = Denoiser()
    
    def call(self, x):
        clean = self.den(x)
        return clean

def load_denoise_model(weights_path):
    """加载只包含降噪部分的模型"""
    print(f"正在加载降噪模型权重: {weights_path}")
    
    # 创建联合模型实例来加载权重
    joint_model = BinaryJointModel()
    
    # 构建模型（通过虚拟前向传播）
    dummy_input = tf.random.normal([1, 30, N_MFCC])
    _ = joint_model(dummy_input, training=False)
    
    # 加载权重
    joint_model.load_weights(weights_path)
    print("联合模型权重加载成功！")
    
    # 提取降噪部分创建新模型
    denoise_model = DenoiseOnlyModel()
    
    # 构建降噪模型
    _ = denoise_model(dummy_input, training=False)
    
    # 复制权重
    for joint_layer, denoise_layer in zip(joint_model.den.layers, denoise_model.den.layers):
        denoise_layer.set_weights(joint_layer.get_weights())
    
    print("降噪模型创建成功！")
    return denoise_model

def denoise_mfcc(model, noisy_mfcc):
    """对MFCC进行降噪处理"""
    if isinstance(model, BinaryJointModel):
        # 如果是联合模型，只返回降噪后的MFCC
        _, enhanced_mfcc = model(tf.expand_dims(noisy_mfcc, 0), training=False)
        return tf.squeeze(enhanced_mfcc, 0)
    elif isinstance(model, DenoiseOnlyModel):
        # 如果是纯降噪模型
        enhanced_mfcc = model(tf.expand_dims(noisy_mfcc, 0), training=False)
        return tf.squeeze(enhanced_mfcc, 0)
    else:
        raise ValueError("不支持的模型类型")
# ---------- 工具函数 ----------
def read_wave(path):
    """读取音频文件"""
    audio = tf.io.read_file(path)
    audio, _ = tf.audio.decode_wav(audio, desired_channels=1)
    return tf.squeeze(audio, axis=-1)

def fix_len(audio, L=16000):
    """固定音频长度"""
    audio = tf.squeeze(audio)
    audio_len = tf.shape(audio)[0]
    audio = tf.cond(audio_len > L,
                    lambda: audio[:L],
                    lambda: tf.pad(audio, [[0, L - audio_len]]))
    return audio

def extract_mfcc(audio, sr=16000, n_mfcc=10, frame_len=1024, frame_step=512):
    """提取MFCC特征"""
    audio = fix_len(audio, L=sr)
    stft = tf.signal.stft(audio, frame_length=frame_len, frame_step=frame_step)
    mag = tf.abs(stft)
    
    num_bins = frame_len // 2 + 1
    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=80,
        num_spectrogram_bins=num_bins,
        sample_rate=sr,
        lower_edge_hertz=80.0,
        upper_edge_hertz=7600.0)
    
    mel = tf.tensordot(mag, mel_matrix, 1)
    log_mel = tf.math.log(mel + 1e-6)
    mfcc = tf.signal.mfccs_from_log_mel_spectrograms(log_mel)[..., :n_mfcc]
    
    return mfcc

# ---------- 相似度计算函数 ----------
def calculate_cosine_similarity(mfcc1, mfcc2):
    """计算余弦相似度"""
    flat1 = tf.reshape(mfcc1, [-1]).numpy()
    flat2 = tf.reshape(mfcc2, [-1]).numpy()
    return 1 - spatial.distance.cosine(flat1, flat2)

def calculate_pearson_correlation(mfcc1, mfcc2):
    """计算皮尔逊相关系数"""
    flat1 = tf.reshape(mfcc1, [-1]).numpy()
    flat2 = tf.reshape(mfcc2, [-1]).numpy()
    return np.corrcoef(flat1, flat2)[0, 1]

def calculate_euclidean_similarity(mfcc1, mfcc2):
    """计算欧氏距离相似度"""
    flat1 = tf.reshape(mfcc1, [-1]).numpy()
    flat2 = tf.reshape(mfcc2, [-1]).numpy()
    euclidean_dist = np.linalg.norm(flat1 - flat2)
    return 1 / (1 + euclidean_dist)  # 转换为[0,1]范围的相似度

def calculate_spectral_contrast(mfcc1, mfcc2):
    """计算频谱对比度相似度"""
    # 计算每个MFCC系数的标准差作为对比度
    contrast1 = tf.math.reduce_std(mfcc1, axis=0).numpy()
    contrast2 = tf.math.reduce_std(mfcc2, axis=0).numpy()
    return 1 - spatial.distance.cosine(contrast1, contrast2)

def calculate_mfcc_similarity(mfcc1, mfcc2):
    """综合计算MFCC相似度"""
    return {
        'cosine_similarity': calculate_cosine_similarity(mfcc1, mfcc2),
        'pearson_correlation': calculate_pearson_correlation(mfcc1, mfcc2),
        'euclidean_similarity': calculate_euclidean_similarity(mfcc1, mfcc2),
        'spectral_contrast_similarity': calculate_spectral_contrast(mfcc1, mfcc2)
    }

def calculate_snr_improvement(enhanced_mfcc, clean_mfcc, noisy_mfcc):
    """计算SNR改进"""
    noise_power_enhanced = tf.reduce_mean(tf.square(enhanced_mfcc - clean_mfcc))
    noise_power_noisy = tf.reduce_mean(tf.square(noisy_mfcc - clean_mfcc))
    signal_power = tf.reduce_mean(tf.square(clean_mfcc))
    
    snr_enhanced = 10 * tf.math.log(signal_power / (noise_power_enhanced + 1e-8)) / tf.math.log(10.0)
    snr_noisy = 10 * tf.math.log(signal_power / (noise_power_noisy + 1e-8)) / tf.math.log(10.0)
    
    return {
        'snr_noisy_db': snr_noisy.numpy(),
        'snr_enhanced_db': snr_enhanced.numpy(),
        'snr_improvement_db': (snr_enhanced - snr_noisy).numpy()
    }

def calculate_mse_improvement(enhanced_mfcc, clean_mfcc, noisy_mfcc):
    """计算MSE改进"""
    mse_enhanced = mean_squared_error(clean_mfcc.numpy().flatten(), enhanced_mfcc.numpy().flatten())
    mse_noisy = mean_squared_error(clean_mfcc.numpy().flatten(), noisy_mfcc.numpy().flatten())
    
    return {
        'mse_noisy': mse_noisy,
        'mse_enhanced': mse_enhanced,
        'mse_improvement': mse_noisy - mse_enhanced,
        'mse_reduction_ratio': (mse_noisy - mse_enhanced) / mse_noisy * 100
    }

# ---------- 模型加载函数 ----------
def load_joint_model(weights_path):
    """加载联合模型"""
    print(f"正在加载模型权重: {weights_path}")
    
    # 创建模型实例
    model = BinaryJointModel()
    
    # 构建模型（通过虚拟前向传播）
    # 创建一个虚拟输入来构建模型
    dummy_input = tf.random.normal([1, 30, N_MFCC])  # 假设MFCC形状为(31, 10)
    _ = model(dummy_input, training=False)
    
    # 加载权重
    model.load_weights(weights_path)
    print("模型权重加载成功！")
    
    return model

# ---------- 数据集扫描函数 ----------
def scan_paired_dataset(data_dir):
    """扫描配对的带噪-干净数据集"""
    pairs = []
    
    clean_base_dir = os.path.join(data_dir, 'clean')
    noisy_base_dir = os.path.join(data_dir, 'noisy')
    
    if not os.path.exists(clean_base_dir) or not os.path.exists(noisy_base_dir):
        raise ValueError(f"Missing clean or noisy directory in {data_dir}")
    
    # 获取所有关键词目录
    keywords = [d for d in os.listdir(clean_base_dir) 
                if os.path.isdir(os.path.join(clean_base_dir, d))]
    
    print(f"[INFO] Found keywords: {keywords}")
    
    for keyword in keywords:
        clean_dir = os.path.join(clean_base_dir, keyword)
        noisy_dir = os.path.join(noisy_base_dir, keyword)
        
        if not os.path.isdir(clean_dir) or not os.path.isdir(noisy_dir):
            print(f"[WARN] Missing directory for {keyword}")
            continue
        
        # 获取干净文件映射
        clean_files = {os.path.splitext(f)[0]: os.path.join(clean_dir, f)
                      for f in os.listdir(clean_dir) if f.lower().endswith('.wav')}
        
        # 匹配带噪文件和干净文件
        for noisy_file in os.listdir(noisy_dir):
            if noisy_file.lower().endswith('.wav'):
                base_name = noisy_file.split('+')[0]  # 去除噪声后缀
                if base_name in clean_files:
                    noisy_path = os.path.join(noisy_dir, noisy_file)
                    clean_path = clean_files[base_name]
                    pairs.append((noisy_path, clean_path, keyword))
        
        print(f"[INFO] {keyword}: matched {len([p for p in pairs if p[2] == keyword])} pairs")
    
    print(f"[INFO] Total paired files: {len(pairs)}")
    return pairs

# ---------- 可视化函数 ----------
def plot_similarity_comparison(noisy_similarities, enhanced_similarities, save_path=None):
    """绘制相似度对比图"""
    metrics = ['cosine_similarity', 'pearson_correlation', 'euclidean_similarity', 'spectral_contrast_similarity']
    metric_names = ['余弦相似度', '皮尔逊相关', '欧氏相似度', '频谱对比度']
    
    plt.figure(figsize=(12, 6))
    x = np.arange(len(metrics))
    width = 0.35
    
    noisy_vals = [noisy_similarities[metric] for metric in metrics]
    enhanced_vals = [enhanced_similarities[metric] for metric in metrics]
    
    plt.bar(x - width/2, noisy_vals, width, label='带噪音频', alpha=0.7, color='red')
    plt.bar(x + width/2, enhanced_vals, width, label='降噪后', alpha=0.7, color='blue')
    
    plt.xlabel('相似度指标')
    plt.ylabel('相似度值')
    plt.title('MFCC相似度对比 (vs 干净音频)')
    plt.xticks(x, metric_names)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 添加改进百分比标注
    for i, (noisy, enhanced) in enumerate(zip(noisy_vals, enhanced_vals)):
        improvement = (enhanced - noisy) / noisy * 100 if noisy > 0 else 0
        plt.text(i, max(noisy, enhanced) + 0.02, f'+{improvement:.1f}%', 
                ha='center', va='bottom', fontweight='bold')
    
    plt.ylim(0, 1.1)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_improvement_summary(improvement_results, save_path=None):
    """绘制改进总结图"""
    metrics = ['余弦相似度', '皮尔逊相关', '欧氏相似度', '频谱对比度']
    improvements = [
        improvement_results['cosine_similarity_improvement_percent'],
        improvement_results['pearson_correlation_improvement_percent'],
        improvement_results['euclidean_similarity_improvement_percent'],
        improvement_results['spectral_contrast_similarity_improvement_percent']
    ]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(metrics, improvements, color=['#2E8B57', '#3CB371', '#66CDAA', '#98FB98'])
    
    plt.ylabel('改进百分比 (%)')
    plt.title('MFCC相似度改进总结')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    
    # 在柱子上添加数值标注
    for bar, improvement in zip(bars, improvements):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{improvement:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_mfcc_heatmaps(noisy_mfcc, enhanced_mfcc, clean_mfcc, save_path=None):
    """绘制MFCC热图对比"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 转置以便更好的可视化 (时间帧 x MFCC系数)
    noisy_plot = noisy_mfcc.numpy().T
    enhanced_plot = enhanced_mfcc.numpy().T
    clean_plot = clean_mfcc.numpy().T
    improvement_plot = enhanced_plot - noisy_plot
    
    # 1. 带噪MFCC
    im1 = axes[0, 0].imshow(noisy_plot, aspect='auto', origin='lower', cmap='viridis')
    axes[0, 0].set_title('带噪音频 MFCC')
    axes[0, 0].set_ylabel('MFCC 系数')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # 2. 降噪后MFCC
    im2 = axes[0, 1].imshow(enhanced_plot, aspect='auto', origin='lower', cmap='viridis')
    axes[0, 1].set_title('降噪后 MFCC')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # 3. 干净MFCC
    im3 = axes[1, 0].imshow(clean_plot, aspect='auto', origin='lower', cmap='viridis')
    axes[1, 0].set_title('干净音频 MFCC')
    axes[1, 0].set_ylabel('MFCC 系数')
    axes[1, 0].set_xlabel('时间帧')
    plt.colorbar(im3, ax=axes[1, 0])
    
    # 4. 改进热图
    vmax = max(np.abs(improvement_plot.min()), np.abs(improvement_plot.max()))
    im4 = axes[1, 1].imshow(improvement_plot, aspect='auto', origin='lower', 
                           cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    axes[1, 1].set_title('改进热图 (降噪后 - 带噪)')
    axes[1, 1].set_xlabel('时间帧')
    plt.colorbar(im4, ax=axes[1, 1])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_detailed_analysis(avg_similarities, improvement_results, save_path=None):
    """绘制详细分析图"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 相似度对比雷达图
    metrics = ['余弦相似度', '皮尔逊相关', '欧氏相似度', '频谱对比度']
    noisy_vals = [avg_similarities['noisy_vs_clean']['cosine_similarity'],
                 avg_similarities['noisy_vs_clean']['pearson_correlation'],
                 avg_similarities['noisy_vs_clean']['euclidean_similarity'],
                 avg_similarities['noisy_vs_clean']['spectral_contrast_similarity']]
    
    enhanced_vals = [avg_similarities['enhanced_vs_clean']['cosine_similarity'],
                    avg_similarities['enhanced_vs_clean']['pearson_correlation'],
                    avg_similarities['enhanced_vs_clean']['euclidean_similarity'],
                    avg_similarities['enhanced_vs_clean']['spectral_contrast_similarity']]
    
    angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # 闭合图形
    noisy_vals += noisy_vals[:1]
    enhanced_vals += enhanced_vals[:1]
    
    ax1.plot(angles, noisy_vals, 'o-', linewidth=2, label='带噪音频', color='red')
    ax1.fill(angles, noisy_vals, alpha=0.25, color='red')
    ax1.plot(angles, enhanced_vals, 'o-', linewidth=2, label='降噪后', color='blue')
    ax1.fill(angles, enhanced_vals, alpha=0.25, color='blue')
    ax1.set_thetagrids(np.degrees(angles[:-1]), metrics)
    ax1.set_ylim(0, 1)
    ax1.set_title('MFCC相似度雷达图对比')
    ax1.legend(loc='upper right')
    
    # 2. 改进百分比饼图
    improvements = [improvement_results['cosine_similarity_improvement_percent'],
                   improvement_results['pearson_correlation_improvement_percent'],
                   improvement_results['euclidean_similarity_improvement_percent'],
                   improvement_results['spectral_contrast_similarity_improvement_percent']]
    
    colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']
    ax2.pie(improvements, labels=metrics, autopct='%1.1f%%', colors=colors, startangle=90)
    ax2.set_title('各指标改进贡献比例')
    
    # 3. SNR和MSE改进
    snr_improvement = improvement_results.get('snr_improvement_db', 0)
    mse_reduction = improvement_results.get('mse_reduction_percent', 0)
    
    improvement_data = [snr_improvement, mse_reduction]
    improvement_labels = ['SNR改进(dB)', 'MSE减少(%)']
    
    bars = ax3.bar(improvement_labels, improvement_data, color=['#4CAF50', '#2196F3'])
    ax3.set_ylabel('改进值')
    ax3.set_title('信号质量改进')
    ax3.grid(True, alpha=0.3)
    
    for bar, value in zip(bars, improvement_data):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{value:.2f}', ha='center', va='bottom')
    
    # 4. 总体改进总结
    overall_improvement = np.mean([
        improvement_results['cosine_similarity_improvement_percent'],
        improvement_results['pearson_correlation_improvement_percent'],
        improvement_results['euclidean_similarity_improvement_percent'],
        improvement_results['spectral_contrast_similarity_improvement_percent']
    ])
    
    ax4.bar(['总体改进'], [overall_improvement], color='purple', alpha=0.7)
    ax4.set_ylabel('改进百分比 (%)')
    ax4.set_title(f'总体MFCC相似度改进: {overall_improvement:.2f}%')
    ax4.grid(True, alpha=0.3)
    ax4.text(0, overall_improvement + 1, f'{overall_improvement:.2f}%', 
             ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

# ---------- 主评估函数 ----------
def evaluate_mfcc_similarity_improvement(data_dir, model=None, num_samples=100, output_dir='./similarity_results'):
    """评估MFCC相似度改进"""
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 扫描配对数据集
    pairs = scan_paired_dataset(data_dir)
    if len(pairs) == 0:
        print("未找到配对数据，请检查数据目录结构")
        return
    
    # 限制样本数量
    if len(pairs) > num_samples:
        import random
        pairs = random.sample(pairs, num_samples)
    
    print(f"\n开始评估 {len(pairs)} 个样本的MFCC相似度...")
    
    # 初始化统计变量
    total_similarities = {
        'noisy_vs_clean': {'cosine_similarity': 0, 'pearson_correlation': 0, 
                          'euclidean_similarity': 0, 'spectral_contrast_similarity': 0},
        'enhanced_vs_clean': {'cosine_similarity': 0, 'pearson_correlation': 0, 
                             'euclidean_similarity': 0, 'spectral_contrast_similarity': 0}
    }
    
    total_snr = {'snr_improvement_db': 0}
    total_mse = {'mse_reduction_ratio': 0}
    
    # 处理每个样本
    for i, (noisy_path, clean_path, keyword) in enumerate(pairs):
        if i % 10 == 0:
            print(f"处理进度: {i+1}/{len(pairs)}")
        
        try:
            # 提取MFCC特征
            noisy_audio = read_wave(noisy_path)
            clean_audio = read_wave(clean_path)
            
            noisy_mfcc = extract_mfcc(noisy_audio)
            clean_mfcc = extract_mfcc(clean_audio)
            
            # 如果有模型，获取增强后的MFCC（使用专门的降噪函数）
            if model is not None:
                enhanced_mfcc = denoise_mfcc(model, noisy_mfcc)
            else:
                # 如果没有模型，使用带噪MFCC作为基准（用于对比）
                enhanced_mfcc = noisy_mfcc
            
            # 计算相似度
            noisy_similarity = calculate_mfcc_similarity(noisy_mfcc, clean_mfcc)
            enhanced_similarity = calculate_mfcc_similarity(enhanced_mfcc, clean_mfcc)
            
            # 计算SNR改进
            snr_improvement = calculate_snr_improvement(enhanced_mfcc, clean_mfcc, noisy_mfcc)
            
            # 计算MSE改进
            mse_improvement = calculate_mse_improvement(enhanced_mfcc, clean_mfcc, noisy_mfcc)
            
            # 累加统计
            for metric in total_similarities['noisy_vs_clean'].keys():
                total_similarities['noisy_vs_clean'][metric] += noisy_similarity[metric]
                total_similarities['enhanced_vs_clean'][metric] += enhanced_similarity[metric]
            
            total_snr['snr_improvement_db'] += snr_improvement['snr_improvement_db']
            total_mse['mse_reduction_ratio'] += mse_improvement['mse_reduction_ratio']
            
            # 保存第一个样本的可视化
            if i == 0:
                plot_mfcc_heatmaps(noisy_mfcc, enhanced_mfcc, clean_mfcc, 
                                 os.path.join(output_dir, 'mfcc_heatmaps_comparison.png'))
                
        except Exception as e:
            print(f"处理样本 {i} 时出错: {e}")
            continue
    
    # 计算平均值
    num_processed = len(pairs)
    avg_similarities = {
        'noisy_vs_clean': {k: v / num_processed for k, v in total_similarities['noisy_vs_clean'].items()},
        'enhanced_vs_clean': {k: v / num_processed for k, v in total_similarities['enhanced_vs_clean'].items()}
    }
    
    avg_snr_improvement = total_snr['snr_improvement_db'] / num_processed
    avg_mse_reduction = total_mse['mse_reduction_ratio'] / num_processed
    
    # 计算改进百分比
    improvement_results = {}
    for metric in avg_similarities['noisy_vs_clean'].keys():
        noisy_val = avg_similarities['noisy_vs_clean'][metric]
        enhanced_val = avg_similarities['enhanced_vs_clean'][metric]
        improvement = enhanced_val - noisy_val
        improvement_percent = (improvement / noisy_val) * 100 if noisy_val > 0 else 0
        
        improvement_results[f'{metric}_improvement'] = improvement
        improvement_results[f'{metric}_improvement_percent'] = improvement_percent
    
    improvement_results['snr_improvement_db'] = avg_snr_improvement
    improvement_results['mse_reduction_percent'] = avg_mse_reduction
    
    # 打印结果
    print("\n" + "="*80)
    print("MFCC相似度提升分析结果")
    print("="*80)
    
    print(f"\n平均相似度 (基于 {num_processed} 个样本):")
    print("\n带噪音频 vs 干净音频:")
    for metric, value in avg_similarities['noisy_vs_clean'].items():
        print(f"  {metric:25}: {value:.4f}")
    
    print("\n降噪后音频 vs 干净音频:")
    for metric, value in avg_similarities['enhanced_vs_clean'].items():
        print(f"  {metric:25}: {value:.4f}")
    
    print(f"\n改进结果:")
    for metric, value in improvement_results.items():
        if 'percent' in metric:
            print(f"  {metric:25}: {value:.2f}%")
        elif 'db' in metric:
            print(f"  {metric:25}: {value:.2f} dB")
        else:
            print(f"  {metric:25}: {value:.4f}")
    
    # 可视化
    plot_similarity_comparison(avg_similarities['noisy_vs_clean'], 
                             avg_similarities['enhanced_vs_clean'],
                             os.path.join(output_dir, 'similarity_comparison.png'))
    
    plot_improvement_summary(improvement_results,
                           os.path.join(output_dir, 'improvement_summary.png'))
    
    plot_detailed_analysis(avg_similarities, improvement_results,
                          os.path.join(output_dir, 'detailed_analysis.png'))
    
    # 保存结果到文件
    results = {
        'average_similarities': avg_similarities,
        'improvement_results': improvement_results,
        'num_samples': num_processed,
        'model_used': model is not None
    }
    
    import json
    # 转换numpy类型为Python原生类型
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
    
    results_serializable = convert_numpy_types(results)
    
    with open(os.path.join(output_dir, 'similarity_results.json'), 'w') as f:
        json.dump(results_serializable, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存到: {output_dir}")
    
    return results

# ---------- 主函数 ----------
def main():
    import argparse
    parser = argparse.ArgumentParser(description='评估MFCC相似度提升')
    parser.add_argument('--data_dir', default='./datasets/train_0dB', help='包含clean/和noisy/目录的数据目录')
    parser.add_argument('--model_path', default='./bSE1+KWS_10item_0dB_weights_binaryNN/final.weights.h5',help='预训练模型权重路径（.weights.h5文件）')
    parser.add_argument('--num_samples', type=int, default=100, help='评估样本数量')
    parser.add_argument('--output_dir', default='./similarity_results', help='输出目录')
    parser.add_argument('--denoise_only', action='store_true', help='只使用降噪部分（推荐用于MFCC降噪评估）')
    
    args = parser.parse_args()
    
    # 加载模型（如果提供）
    model = None
    if args.model_path:
        try:
            if args.denoise_only:
                model = load_denoise_model(args.model_path)
                print("降噪模型加载成功，将进行纯降噪评估")
            else:
                model = load_joint_model(args.model_path)
                print("联合模型加载成功，将进行联合模型评估")
        except Exception as e:
            print(f"加载模型失败: {e}")
            print("将继续进行无模型的基准评估")
            model = None
    else:
        print("未提供模型路径，将进行无模型的基准评估")
    
    # 执行评估
    results = evaluate_mfcc_similarity_improvement(
        data_dir=args.data_dir,
        model=model,
        num_samples=args.num_samples,
        output_dir=args.output_dir
    )
    
    if results:
        print("\n评估完成！")
        print(f"详细结果请查看: {args.output_dir}")

if __name__ == '__main__':
    main()