import os
import librosa
import soundfile as sf
from glob import glob
from tqdm import tqdm

def convert_to_16k(input_dir, output_dir, audio_exts=('.wav', '.flac', '.ogg', '.aiff', '.au', '.mp3')):
    """
    将指定目录中的所有音频文件转换为16kHz采样率
    
    参数:
    input_dir (str): 输入音频文件目录
    output_dir (str): 输出目录
    audio_exts (tuple): 音频文件扩展名元组
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 递归查找所有音频文件
    audio_files = []
    for ext in audio_exts:
        pattern = os.path.join(input_dir, '**', f'*{ext}')
        audio_files.extend(glob(pattern, recursive=True))
    
    if not audio_files:
        print(f"在目录 {input_dir} 中未找到任何音频文件")
        return
    
    print(f"找到 {len(audio_files)} 个音频文件，开始转换为16kHz...")
    
    # 处理每个音频文件
    for file_path in tqdm(audio_files, desc="转换进度"):
        try:
            # 读取音频文件
            y, sr = librosa.load(file_path, sr=None)
            
            # 如果已经是16kHz，跳过
            if sr == 16000:
                print(f"跳过 {os.path.basename(file_path)} (已经是16kHz)")
                continue
                
            # 转换为16kHz
            y_16k = librosa.resample(y, orig_sr=sr, target_sr=16000)
            
            # 构建输出路径
            rel_path = os.path.relpath(file_path, input_dir)
            output_path = os.path.join(output_dir, rel_path)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # 保存为16kHz WAV文件
            sf.write(output_path, y_16k, 16000)
            
        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {str(e)}")
    
    print(f"转换完成！所有文件已保存到 {output_dir}")

# 使用示例
if __name__ == "__main__":
    # 设置输入和输出目录
    input_directory = "./dataset/NoiseX-92"  # 替换为您的输入目录
    output_directory = "./dataset/16knoise"  # 替换为您的输出目录
    
    # 执行转换
    convert_to_16k(input_directory, output_directory)