import soundfile as sf
import os
from glob import glob

def print_audio_sample_rates(audio_dir, audio_exts=('.wav', '.flac', '.ogg', '.aiff', '.au', '.mp3')):
    """
    打印指定目录中所有音频文件的采样率
    
    参数:
    audio_dir (str): 音频文件目录路径
    audio_exts (tuple): 音频文件扩展名元组
    """
    # 递归查找所有音频文件
    audio_files = []
    for ext in audio_exts:
        pattern = os.path.join(audio_dir, '**', f'*{ext}')
        audio_files.extend(glob(pattern, recursive=True))
    
    if not audio_files:
        print(f"在目录 {audio_dir} 中未找到任何音频文件")
        return
    
    print(f"找到 {len(audio_files)} 个音频文件")
    
    # 打印每个文件的采样率
    for file_path in audio_files:
        try:
            # 读取音频文件
            data, sample_rate = sf.read(file_path)
            # 打印文件名和采样率
            print(f"{os.path.basename(file_path)}: {sample_rate} Hz")
        except Exception as e:
            print(f"无法读取文件 {file_path}: {str(e)}")

# 使用示例
if __name__ == "__main__":
    # 指定要检查的音频目录
    audio_directory = "./dataset/NoiseX-92"  # 替换为您的音频目录路径
    
    # 打印所有音频文件的采样率
    print_audio_sample_rates(audio_directory)