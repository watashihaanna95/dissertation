import whisper
import os
import time
import glob
import torch
import traceback
from google.colab import drive
# drive.flush_and_unmount()  # 卸载
drive.mount('/content/drive')  # 重新挂载

# --- 配置部分 ---
# 指定要使用的 Whisper 模型名称。'medium' 是一个很好的选择。
model_name = "medium"


# 指定包含所有粤语MP3语音文件的文件夹路径。
audio_folder_path = r"/content/drive/MyDrive/Sichuan_Dialect_Conversational_Speech_Corpus/WAV" # <-- ***请修改这里！***

# 输出结果文件的名称，保存到 Google Drive 的 audio-output 文件夹，文件名包含时间戳
output_dir = "/content/drive/MyDrive/audio-output"
os.makedirs(output_dir, exist_ok=True)
timestamp = time.strftime('%Y%m%d_%H%M%S')
output_transcript_filename = f"all_transcriptions_results_{timestamp}.txt"
output_filepath = os.path.join(output_dir, output_transcript_filename)

# --- 主程序逻辑 ---
def run_batch_transcription():
    print(f"--- Whisper ASR 批量转录 (模型: {model_name}) ---")
    print(f"待处理音频文件夹: {audio_folder_path}")

    # 1. 检查音频文件夹是否存在
    if not os.path.isdir(audio_folder_path):
        print(f"\n错误：指定的音频文件夹未找到！")
        print(f"请检查文件夹路径是否正确：'{audio_folder_path}'")
        print(f"并确保文件夹已存在。程序已退出。")
        return

    # 2. 查找文件夹内的所有 MP3 和 WAV 文件
    mp3_files = glob.glob(os.path.join(audio_folder_path, "*.mp3"))
    wav_files = glob.glob(os.path.join(audio_folder_path, "*.wav"))
    audio_files = sorted(mp3_files + wav_files)
    # 若需递归查找，改为：
    # audio_files = sorted(glob.glob(os.path.join(audio_folder_path, "**", "*.mp3"), recursive=True) + glob.glob(os.path.join(audio_folder_path, "**", "*.wav"), recursive=True))

    if not audio_files:
        print(f"\n错误：在文件夹 '{audio_folder_path}' 中未找到任何 .mp3 或 .wav 文件。")
        print("请确保文件夹中包含需要转录的音频文件。程序已退出。")
        return
    else:
        print(f"\n找到 {len(audio_files)} 个音频文件（mp3/wav）待处理。")

    # 3. 检查 medium 模型是否已下载
    # Whisper 默认模型缓存路径
    model_cache_dir = os.path.expanduser("~/.cache/whisper")
    model_file = os.path.join(model_cache_dir, f"{model_name}.pt")
    if not os.path.exists(model_file):
        print(f"Whisper 模型 '{model_name}' 未在本地缓存中找到，请先手动下载模型到 {model_file}。程序已退出。")
        return

    print(f"\nWhisper '{model_name}' 模型已存在本地缓存，开始加载...")
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = whisper.load_model(model_name, device=device)
        print(f"模型 '{model_name}' 加载成功。")
        print(f"当前正在使用 {'GPU' if device == 'cuda' else 'CPU'} 进行推理。")
    except Exception as e:
        print(f"\n加载模型时发生错误：{e}")
        traceback.print_exc()
        print("请检查你的 PyTorch 和 CUDA 安装。程序已退出。")
        return

    # 4. 初始化结果文件
    with open(output_filepath, "w", encoding="utf-8") as outfile:
        outfile.write(f"--- Whisper ASR 批量转录结果 (模型: {model_name}) ---\n")
        outfile.write(f"处理文件夹: {audio_folder_path}\n")
        outfile.write(f"转录日期: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        outfile.write("-" * 50 + "\n\n")

    # 5. 逐个文件进行转录
    total_start_time = time.time()
    for i, audio_file_path in enumerate(audio_files):
        file_name = os.path.basename(audio_file_path)
        print(f"\n[{i+1}/{len(audio_files)}] 开始转录文件: {file_name}")
        file_start_time = time.time()

        try:
            result = model.transcribe(audio_file_path, fp16=False, language='zh')
            transcribed_text = result["text"].strip() # 去除首尾空白
            detected_language = result.get("language", "unknown")
            print(f"转录完成。耗时: {(time.time() - file_start_time):.2f} 秒")
            print(f"识别到的语言类型: {detected_language}")
            print(f"结果：{transcribed_text[:100]}...") # 打印前100个字符预览

            # 将结果写入文件
            with open(output_filepath, "a", encoding="utf-8") as outfile:
                outfile.write(f"文件: {file_name}\n")
                outfile.write(f"识别到的语言类型: {detected_language}\n")
                outfile.write(f"转录文本: {transcribed_text}\n")
                outfile.write("-" * 50 + "\n\n")

        except Exception as e:
            print(f"\n转录文件 '{file_name}' 时发生错误：{e}")
            traceback.print_exc()
            with open(output_filepath, "a", encoding="utf-8") as outfile:
                outfile.write(f"文件: {file_name}\n")
                outfile.write(f"转录失败: {e}\n")
                outfile.write("-" * 50 + "\n\n")

    total_elapsed_time = time.time() - total_start_time
    print(f"\n--- 所有文件处理完成！总耗时: {total_elapsed_time:.2f} 秒 ---")
    print(f"所有转录结果已保存到文件: {output_filepath}")

# 调用主函数执行批量转录
if __name__ == "__main__":
    run_batch_transcription()