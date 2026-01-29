import numpy as np
import soundfile as sf
import os
import resampy  # 用于采样率转换
from scipy import signal

def _add_gaussian_noise_mono(data, fs, input_path, output_dir, snr_db):
    """处理单声道音频"""
    # 计算信号功率
    signal_power = np.mean(data ** 2)
    
    # 计算噪声功率
    noise_power = signal_power / (10 ** (snr_db / 10))
    
    # 生成高斯白噪声
    noise = np.random.normal(0, np.sqrt(noise_power), len(data))
    
    # 添加噪声
    noisy_data = data + noise
    
    # 归一化防止削波
    max_amplitude = np.max(np.abs(noisy_data))
    if max_amplitude > 1.0:
        noisy_data = noisy_data / max_amplitude
    
    # 保存带噪音频
    filename = os.path.basename(input_path)
    # output_path = os.path.join(output_dir, f"noisy_{snr_db}dB_{filename}")
    output_path = os.path.join(output_dir, f"{filename}")
    sf.write(output_path, noisy_data, fs)
    
    return output_path
def add_noise_by_snr(input_path, output_dir, snr_db, noise_path=None):
    """
    向原始音频添加指定SNR的噪声
    
    参数:
    input_path (str): 原始音频文件路径
    output_dir (str): 输出目录
    snr_db (float): 目标信噪比(dB)
    noise_path (str, optional): 外部噪声文件路径。如果未提供，则生成高斯白噪声
    
    返回:
    str: 生成的带噪音频文件路径
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取音频文件
    data, fs = sf.read(input_path)
    
    # 根据是否提供噪声文件路径选择处理方式
    if noise_path:
        # 使用外部噪声文件
        return _add_external_noise(data, fs, input_path, output_dir, snr_db, noise_path)
    else:
        # 生成高斯白噪声
        # 如果是立体声，分开处理左右声道
        if len(data.shape) > 1:
            return _add_gaussian_noise_stereo(data, fs, input_path, output_dir, snr_db)
        else:
            return _add_gaussian_noise_mono(data, fs, input_path, output_dir, snr_db)

def _resample_audio(audio, orig_sr, target_sr):
    """将音频重采样到目标采样率"""
    # 使用resampy进行高质量重采样
    return resampy.resample(audio, orig_sr, target_sr)

def _add_external_noise(data, fs, input_path, output_dir, snr_db, noise_path):
    """
    使用外部噪声文件添加噪声，自动处理采样率不匹配
    """
    # 读取噪声文件
    noise_data, noise_fs = sf.read(noise_path)
    
    # 处理采样率不匹配
    if fs != noise_fs:
        print(f"采样率不匹配: 原始音频 {fs}Hz, 噪声 {noise_fs}Hz - 进行重采样...")
        noise_data = _resample_audio(noise_data, noise_fs, fs)
        noise_fs = fs
    
    # 确保声道数匹配
    if len(data.shape) != len(noise_data.shape):
        # 尝试自动匹配声道
        if len(data.shape) == 1 and len(noise_data.shape) == 2:
            print("声道数不匹配: 原始音频为单声道，噪声为立体声 - 转换为单声道")
            noise_data = np.mean(noise_data, axis=1)  # 立体声转单声道
        elif len(data.shape) == 2 and len(noise_data.shape) == 1:
            print("声道数不匹配: 原始音频为立体声，噪声为单声道 - 转换为立体声")
            noise_data = np.column_stack((noise_data, noise_data))  # 单声道转立体声
        else:
            raise ValueError(f"声道数不匹配: 原始音频 {len(data.shape)}声道, 噪声 {len(noise_data.shape)}声道")
    
    # 转换为浮点数
    data = data.astype(np.float32)
    noise_data = noise_data.astype(np.float32)
    
    # 调整噪声长度以匹配原始音频
    if len(noise_data) < len(data):
        # 计算需要重复的次数
        repeats = int(np.ceil(len(data) / len(noise_data)))
        
        if len(data.shape) > 1:  # 立体声
            noise_data = np.tile(noise_data, (repeats, 1))
        else:  # 单声道
            noise_data = np.tile(noise_data, repeats)
    
    # 截断噪声
    noise_data = noise_data[:len(data)]
    
    # 计算信号功率
    if len(data.shape) > 1:  # 立体声
        signal_power = np.mean(data ** 2, axis=0)
    else:  # 单声道
        signal_power = np.mean(data ** 2)
    
    # 计算噪声功率
    if len(noise_data.shape) > 1:  # 立体声
        noise_power = np.mean(noise_data ** 2, axis=0)
    else:  # 单声道
        noise_power = np.mean(noise_data ** 2)
    
    # 计算所需噪声增益
    snr_linear = 10 ** (snr_db / 10)
    target_noise_power = signal_power / snr_linear
    
    # 避免除以零
    noise_power = np.where(noise_power < 1e-10, 1e-10, noise_power)
    gain = np.sqrt(target_noise_power / noise_power)
    
    # 应用增益
    if len(noise_data.shape) > 1:  # 立体声
        scaled_noise = noise_data * gain
    else:  # 单声道
        scaled_noise = noise_data * gain
    
    # 添加噪声
    noisy_data = data + scaled_noise
    
    # 归一化防止削波
    max_amplitude = np.max(np.abs(noisy_data))
    if max_amplitude > 1.0:
        noisy_data = noisy_data / max_amplitude
    
    # 保存带噪音频
    filename = os.path.basename(input_path)
    output_path = os.path.join(output_dir, f"noisy_{snr_db}dB_{filename}")
    # output_path = os.path.join(output_dir, f"{filename}")
    sf.write(output_path, noisy_data, fs)
    
    return output_path



def process_directory(input_dir, output_dir, snr_db, noise_path=None):
    """
    处理目录中的所有音频文件
    
    参数:
    input_dir (str): 输入目录路径
    output_dir (str): 输出目录路径
    snr_db (float): 目标信噪比(dB)
    noise_path (str, optional): 外部噪声文件路径
    """
    # 支持的文件扩展名
    audio_extensions = ['.wav', '.flac', '.ogg', '.aiff', '.au', '.mp3']
    
    # 遍历目录中的所有文件
    for filename in os.listdir(input_dir):
        if any(filename.lower().endswith(ext) for ext in audio_extensions):
            input_path = os.path.join(input_dir, filename)
            try:
                noisy_file = add_noise_by_snr(input_path, output_dir, snr_db, noise_path)
                print(f"成功处理: {filename} -> {os.path.basename(noisy_file)}")
            except Exception as e:
                print(f"处理文件 {filename} 时出错: {str(e)}")

if __name__ == "__main__":
    # 设置路径参数
    input_dir = "./dataset/Aurora- used files"
    output_dir = "./dataset/Aurora_noisy_white_10dB"
    target_snr = 10  # 目标信噪比(dB)
    noise_file = "./dataset/NoiseX-92/NoiseX-92/babble.wav"  # 外部噪声文件路径
    
    # 处理整个目录
    process_directory(input_dir, output_dir, target_snr, None)
    print(f"所有音频处理完成! 带噪文件已保存至: {output_dir}")