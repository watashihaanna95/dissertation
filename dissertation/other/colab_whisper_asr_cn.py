## Whisper 批量转录（通用：普通话/粤语等）

import whisper
import os
import time
import glob
import torch
import traceback
import csv
import re
from google.colab import drive
# drive.flush_and_unmount()  # 卸载
drive.mount('/content/drive')  # 重新挂载

# --- 配置部分 ---
# 指定要使用的 Whisper 模型名称。'medium' 是一个很好的选择。
model_name = "medium"

# 指定包含所有普通话/中文 MP3 语音文件的文件夹路径（示例为普通话）。
audio_folder_path = r"/content/drive/MyDrive/zh-CN/clips"  # <-- ***请修改为你的普通话数据集路径！***

# 输出结果文件的名称，保存到 Google Drive 的 audio-output 文件夹，文件名包含时间戳
output_dir = "/content/drive/MyDrive/audio-output"
os.makedirs(output_dir, exist_ok=True)
timestamp = time.strftime('%Y%m%d_%H%M%S')
output_transcript_filename = f"cn_transcriptions_results_{timestamp}.tsv"
output_filepath = os.path.join(output_dir, output_transcript_filename)

# --- 解码/记录相关的配置（你用到的就记录）---
task = "transcribe"            # or "translate"
temperature = 0.0               # 使用确定性解码
beam_size = None                # 若使用 beam search，填整数
best_of = None                  # 采样时取最优个数
patience = None                 # beam search 提前停止的耐心值
without_timestamps = False      # 仅记录目的；openai/whisper 无此参数
vad_filter = False              # 仅记录目的；openai/whisper 无此参数


# --- 文本规范化/统计工具函数 ---
def normalize_zh(text: str) -> str:
    # 去除空白与常见中英文标点
    if not text:
        return ""
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[，。！？、；：“”‘’（）《》【】…—,.!?;:\"'()\[\]<>-]", "", text)
    return text


def to_wer_tokens(text: str, lang_code: str) -> str:
    if not text:
        return ""
    if lang_code.startswith("zh"):
        chars = list(re.sub(r"\s+", "", text))
        return " ".join(chars)
    tokens = re.findall(r"[A-Za-z]+|[\d]+|[^\s]", text)
    return " ".join(tokens)


def code_switch_ratio(text: str) -> float:
    if not text:
        return 0.0
    total = len(text)
    if total == 0:
        return 0.0
    letters = sum(1 for ch in text if re.match(r"[A-Za-z]", ch))
    return letters / total


def get_duration_seconds(audio_file_path: str, segments: list) -> float:
    # 首选 librosa 读取时长；若不可用，退化为用分段时间估算
    try:
        import librosa  # 延迟导入，避免环境缺失报错
        return float(librosa.get_duration(path=audio_file_path))
    except Exception:
        try:
            if segments:
                starts = [float(s.get("start", 0.0)) for s in segments]
                ends = [float(s.get("end", 0.0)) for s in segments]
                return max(0.0, max(ends) - min(starts))
        except Exception:
            pass
        return 0.0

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

    # 4. 初始化 TSV 结果文件（写表头）
    with open(output_filepath, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([
            "file_name",
            "file_path",
            "model_name",
            "device",
            "fp16",
            # decode config
            "task",
            "temperature",
            "beam_size",
            "best_of",
            "patience",
            "without_timestamps",
            "vad_filter",
            # detection and timing
            "detected_language",
            "duration_s",
            "inference_time_s",
            "rtf",
            # text fields
            "text_raw",
            "text_norm_zh",
            "text_norm_wer_tokens",
            "code_switch_ratio",
            # quality means
            "avg_logprob_mean",
            "compression_ratio_mean",
            "no_speech_prob_mean",
            # segment stats
            "segment_count",
            "avg_segment_dur_s",
        ])

    # 5. 逐个文件进行转录
    total_start_time = time.time()
    for i, audio_file_path in enumerate(audio_files):
        file_name = os.path.basename(audio_file_path)
        print(f"\n[{i+1}/{len(audio_files)}] 开始转录文件: {file_name}")
        file_start_time = time.time()

        try:
            # 使用自动语言检测：不传 language
            decoding_kwargs = {"task": task, "temperature": temperature, "fp16": False}
            # 仅当这些启用时再传入（避免传 None）
            if beam_size is not None:
                decoding_kwargs["beam_size"] = beam_size
            if best_of is not None:
                decoding_kwargs["best_of"] = best_of
            if patience is not None:
                decoding_kwargs["patience"] = patience

            result = model.transcribe(audio_file_path, **decoding_kwargs)
            inference_time_s = time.time() - file_start_time

            transcribed_text = (result.get("text") or "").strip()
            detected_language = result.get("language", "unknown")
            segments = result.get("segments", []) or []

            # 段级统计
            avg_logprobs = [float(s.get("avg_logprob", 0.0)) for s in segments]
            comp_ratios = [float(s.get("compression_ratio", 0.0)) for s in segments]
            nospeech_probs = [float(s.get("no_speech_prob", 0.0)) for s in segments]
            durs = [max(0.0, float(s.get("end", 0.0)) - float(s.get("start", 0.0))) for s in segments]

            avg_logprob_mean = (sum(avg_logprobs)/len(avg_logprobs)) if avg_logprobs else 0.0
            compression_ratio_mean = (sum(comp_ratios)/len(comp_ratios)) if comp_ratios else 0.0
            no_speech_prob_mean = (sum(nospeech_probs)/len(nospeech_probs)) if nospeech_probs else 0.0
            segment_count = len(segments)
            avg_segment_dur_s = (sum(durs)/len(durs)) if durs else 0.0

            # 时长与 RTF
            duration_s = get_duration_seconds(audio_file_path, segments)
            rtf = (inference_time_s / duration_s) if duration_s > 0 else 0.0

            # 规范化文本
            lang_for_token = detected_language if isinstance(detected_language, str) else "unknown"
            text_norm_zh = normalize_zh(transcribed_text)
            text_norm_wer_tokens = to_wer_tokens(transcribed_text, lang_for_token)
            cs_ratio = code_switch_ratio(transcribed_text)

            print(f"转录完成。耗时: {inference_time_s:.2f} 秒 | 语言: {detected_language} | 段数: {segment_count}")

            # 追加一行到 TSV
            with open(output_filepath, "a", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, delimiter="\t")
                writer.writerow([
                    file_name,
                    audio_file_path,
                    model_name,
                    device,
                    False,  # fp16 使用情况（此处固定 False）
                    # decode config
                    task,
                    temperature,
                    beam_size if beam_size is not None else "",
                    best_of if best_of is not None else "",
                    patience if patience is not None else "",
                    without_timestamps,
                    vad_filter,
                    # detection and timing
                    detected_language,
                    f"{duration_s:.3f}",
                    f"{inference_time_s:.3f}",
                    f"{rtf:.3f}",
                    # text fields
                    transcribed_text,
                    text_norm_zh,
                    text_norm_wer_tokens,
                    f"{cs_ratio:.3f}",
                    # quality means
                    f"{avg_logprob_mean:.3f}",
                    f"{compression_ratio_mean:.3f}",
                    f"{no_speech_prob_mean:.3f}",
                    # segment stats
                    segment_count,
                    f"{avg_segment_dur_s:.3f}",
                ])

        except Exception as e:
            print(f"\n转录文件 '{file_name}' 时发生错误：{e}")
            traceback.print_exc()
            with open(output_filepath, "a", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, delimiter="\t")
                writer.writerow([file_name, audio_file_path, model_name, device, False, task, temperature, "", "", "", without_timestamps, vad_filter, "error", "", "", "", "", "", "", "", "", "", 0, ""]) 

    total_elapsed_time = time.time() - total_start_time
    print(f"\n--- 所有文件处理完成！总耗时: {total_elapsed_time:.2f} 秒 ---")
    print(f"所有转录结果已保存到 TSV 文件: {output_filepath}")

# 调用主函数执行批量转录
if __name__ == "__main__":
    run_batch_transcription()