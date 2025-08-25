# dissertation/wav2.py

from transformers import Wav2Vec2ForCTC, Wav2Vec2Tokenizer

model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-large-960h")
tokenizer = Wav2Vec2Tokenizer.from_pretrained("facebook/wav2vec2-large-960h")

import os
import torch
from datasets import load_dataset
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import torchaudio

# 1. 自动安装依赖（如未安装）
import sys
import subprocess

def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", package])

try:
    import tokenizers
except ImportError:
    install("tokenizers")

try:
    import transformers
except ImportError:
    install("transformers")

# 2. 加载 Wav2Vec2 粤语模型
model_name = "jonatasgrosman/wav2vec2-large-xlsr-53-cantonese"
processor = Wav2Vec2Processor.from_pretrained(model_name)
model = Wav2Vec2ForCTC.from_pretrained(model_name)

# 3. 下载 Common Voice 粤语数据集（只下载一小部分测试集）
print("Downloading Common Voice Cantonese test set...")
dataset = load_dataset("mozilla-foundation/common_voice_13_0", "yue", split="test[:5]")  # 只取前5条做演示

# 4. 预处理音频
def speech_file_to_array_fn(batch):
    speech_array, sampling_rate = torchaudio.load(batch["path"])
    # Wav2Vec2 需要 16kHz
    if sampling_rate != 16000:
        resampler = torchaudio.transforms.Resample(sampling_rate, 16000)
        speech_array = resampler(speech_array)
    batch["speech"] = speech_array.squeeze().numpy()
    batch["sampling_rate"] = 16000
    return batch

dataset = dataset.map(speech_file_to_array_fn)

# 5. 语音转文字
def transcribe(batch):
    inputs = processor(batch["speech"], sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(inputs.input_values).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    batch["transcription"] = processor.batch_decode(predicted_ids)[0]
    return batch

results = dataset.map(transcribe)

# 6. 输出结果
for i, r in enumerate(results):
    print(f"Sample {i+1}:")
    print("原文（参考）:", r["sentence"])
    print("转写结果   :", r["transcription"])
    print("-" * 40)