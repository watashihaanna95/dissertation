import whisper
import os
import time
import glob
import torch
import traceback

# --- 配置部分 ---
# 指定要使用的 Whisper 模型名称。'medium' 是一个很好的选择。
model_name = "medium"

# 指定包含所有粤语MP3语音文件的文件夹路径。
# !!! 务必将其替换为你的实际文件夹路径，例如：
# audio_folder_path = "D:/MyResearch/Cantonese_MP3s/"
audio_folder_path = r"F:\Study\TCD\thesis\materials\cv-corpus-21.0-delta-2025-03-14-zh-HK\cv-corpus-21.0-delta-2025-03-14\zh-HK\clips" # <-- ***请修改这里！***

# 输出结果文件的名称。
output_transcript_filename = "all_transcriptions_results.txt"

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

    # 2. 查找文件夹内的所有 MP3 文件
    # 使用 glob 模块查找所有以 .mp3 结尾的文件
    mp3_files = sorted(glob.glob(os.path.join(audio_folder_path, "*.mp3")))
    # 若需递归查找，改为：
    # mp3_files = sorted(glob.glob(os.path.join(audio_folder_path, "**", "*.mp3"), recursive=True))

    if not mp3_files:
        print(f"\n错误：在文件夹 '{audio_folder_path}' 中未找到任何 .mp3 文件。")
        print("请确保文件夹中包含需要转录的 MP3 文件。程序已退出。")
        return
    else:
        print(f"\n找到 {len(mp3_files)} 个 MP3 文件待处理。")
        for i, file_path in enumerate(mp3_files):
            print(f"  {i+1}. {os.path.basename(file_path)}")

    # 3. 尝试加载 Whisper 模型
    print(f"\n正在加载 Whisper '{model_name}' 模型...")
    print("如果模型未下载，这将自动开始下载。")
    print("模型文件通常较大，首次下载可能需要一些时间，请耐心等待...")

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
    # 结果文件将保存在与当前脚本相同的目录下
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    output_filepath = os.path.join(current_script_dir, output_transcript_filename)

    # 准备写入文件，使用 'w' 模式会覆盖旧文件，'a' 模式会追加
    # 这里我们使用 'w' 模式，每次运行时生成新的结果
    with open(output_filepath, "w", encoding="utf-8") as outfile:
        outfile.write(f"--- Whisper ASR 批量转录结果 (模型: {model_name}) ---\n")
        outfile.write(f"处理文件夹: {audio_folder_path}\n")
        outfile.write(f"转录日期: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        outfile.write("-" * 50 + "\n\n")

    # 5. 逐个文件进行转录
    total_start_time = time.time()
    for i, mp3_file_path in enumerate(mp3_files):
        file_name = os.path.basename(mp3_file_path)
        print(f"\n[{i+1}/{len(mp3_files)}] 开始转录文件: {file_name}")
        file_start_time = time.time()

        try:
            # 对于粤语 (多语言)，不需要指定 language='zh' 或 'yue'，
            # Whisper 通常能自动识别并转录。
            # 如果你想强制指定语言，可以添加 language="zh" 或 language="yue"，
            # 但通常不推荐，让模型自己识别效果更好。
            # fp16=False 保持稳定性
            result = model.transcribe(mp3_file_path, fp16=False)
            transcribed_text = result["text"].strip() # 去除首尾空白
            print(f"转录完成。耗时: {(time.time() - file_start_time):.2f} 秒")
            print(f"结果：{transcribed_text[:100]}...") # 打印前100个字符预览

            # 将结果写入文件
            with open(output_filepath, "a", encoding="utf-8") as outfile:
                outfile.write(f"文件: {file_name}\n")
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
