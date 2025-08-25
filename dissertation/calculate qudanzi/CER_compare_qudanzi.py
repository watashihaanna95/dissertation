import pandas as pd
import numpy as np
from typing import Tuple

try:
    import matplotlib.pyplot as plt  # pip install matplotlib
    _HAS_MPL = True
except Exception:
    plt = None
    _HAS_MPL = False


# ======================== 配置区（按需修改） ========================
# 中文数据集
CN_REF_TSV: str = r"F:\Study\code\dissertation\doc\cn_other_clean.tsv"
CN_HYP_TSV: str = r"F:\Study\code\dissertation\doc\cn_transcriptions_results_20250811_172208_clean.tsv"

# 粤语数据集
YUE_REF_TSV: str = r"F:\Study\code\dissertation\doc\yue_hebing_clean.tsv"
YUE_HYP_TSV: str = r"F:\Study\code\dissertation\doc\yue_transcriptions_results_20250811_144913_clean.tsv"

# 公共设置
FILE_KEY: str = "file_name"
TEXT_COL: str = "sentence_clean"
ENCODING: str = "utf-8"
HISTOGRAM_BIN_SIZE_PERCENT: int = 5
OUTPUT_IMAGE_PATH: str = r"F:\Study\code\dissertation\calculate qudanzi\cer_compare.png"
# ====================== 配置区结束（按需修改） ======================


def compute_edit_counts(ref: str, hyp: str) -> Tuple[int, int, int, int]:
    if ref is None:
        ref = ""
    if hyp is None:
        hyp = ""
    ref = str(ref)
    hyp = str(hyp)
    n = len(ref)
    m = len(hyp)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    i, j = n, m
    S = D = I = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] and ref[i - 1] == hyp[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            S += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            D += 1
            i -= 1
        else:
            I += 1
            j -= 1

    return S, D, I, n


def load_and_bucket(ref_path: str, hyp_path: str, edges: np.ndarray) -> Tuple[np.ndarray, list[str]]:
    ref_df = pd.read_csv(ref_path, sep="\t", encoding=ENCODING, dtype=str, keep_default_na=False)
    hyp_df = pd.read_csv(hyp_path, sep="\t", encoding=ENCODING, dtype=str, keep_default_na=False)

    for name, df in [("参考(REF)", ref_df), ("识别(HYP)", hyp_df)]:
        for col in [FILE_KEY, TEXT_COL]:
            if col not in df.columns:
                raise KeyError(f"{name} 缺少必要列: '{col}'。现有列: {list(df.columns)}")

    # 过滤掉单个字的样本（长度<=1的句子）
    ref_df_filtered = ref_df[ref_df[TEXT_COL].str.len() > 1].copy()
    hyp_df_filtered = hyp_df[hyp_df[TEXT_COL].str.len() > 1].copy()
    
    print(f"过滤前参考样本数: {len(ref_df)}, 过滤后: {len(ref_df_filtered)}")
    print(f"过滤前识别样本数: {len(hyp_df)}, 过滤后: {len(hyp_df_filtered)}")

    merged = pd.merge(
        ref_df_filtered[[FILE_KEY, TEXT_COL]].rename(columns={TEXT_COL: f"{TEXT_COL}_ref"}),
        hyp_df_filtered[[FILE_KEY, TEXT_COL]].rename(columns={TEXT_COL: f"{TEXT_COL}_hyp"}),
        on=FILE_KEY,
        how="inner",
    )
    if merged.empty:
        raise ValueError("按 file_name 对齐后没有样本，请检查两个文件是否匹配或列名是否正确。")

    cer_vals = []
    for _, row in merged.iterrows():
        ref_text = row[f"{TEXT_COL}_ref"]
        hyp_text = row[f"{TEXT_COL}_hyp"]
        S, D, I, N = compute_edit_counts(ref_text, hyp_text)
        cer_vals.append(((S + D + I) / N) if N > 0 else 0.0)

    cer_percent = np.clip(np.array(cer_vals, dtype=float) * 100.0, 0.0, 100.0)
    counts, _ = np.histogram(cer_percent, bins=edges)
    labels = [f"{edges[i]:.0f}–{edges[i+1]:.0f}%" for i in range(len(edges) - 1)]
    return counts, labels


def main() -> None:
    bin_size = int(HISTOGRAM_BIN_SIZE_PERCENT)
    if bin_size <= 0:
        raise ValueError("HISTOGRAM_BIN_SIZE_PERCENT 必须为正数")
    edges = np.arange(0, 100 + bin_size, bin_size)

    cn_counts, labels = load_and_bucket(CN_REF_TSV, CN_HYP_TSV, edges)
    yue_counts, _ = load_and_bucket(YUE_REF_TSV, YUE_HYP_TSV, edges)

    cn_total = cn_counts.sum() if cn_counts.size > 0 else 0
    yue_total = yue_counts.sum() if yue_counts.size > 0 else 0
    cn_pct = (cn_counts / cn_total * 100.0) if cn_total > 0 else np.zeros_like(cn_counts, dtype=float)
    yue_pct = (yue_counts / yue_total * 100.0) if yue_total > 0 else np.zeros_like(yue_counts, dtype=float)

    if not _HAS_MPL:
        print("未检测到 matplotlib，无法绘制对比图。请执行 pip install matplotlib")
        return

    # 字体设置，尽量避免中文乱码
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False

    # 横向分组柱状图（Y 轴为 0–5、5–10... 区间）
    y = np.arange(len(labels))
    height = 0.38

    # 根据分桶数量动态调整画布尺寸
    fig_height = max(6.0, 0.35 * len(labels) + 2.5)
    fig_width = 12.0
    plt.figure(figsize=(fig_width, fig_height))

    mandarin_color = "#EBE389"   # 金黄色
    cantonese_color = "#B2B0E8"  # 中等紫色
    bar_cn = plt.barh(y - height/2, cn_pct, height=height, color=mandarin_color, label="Mandarin")
    bar_yue = plt.barh(y + height/2, yue_pct, height=height, color=cantonese_color, label="Cantonese")

    # 条形右端标注百分比（更小字号避免拥挤）
    for rect in bar_cn:
        w = rect.get_width()
        plt.text(w + 0.6, rect.get_y() + rect.get_height()/2, f"{w:.1f}%", va="center", ha="left", fontsize=8, color="#333333")
    for rect in bar_yue:
        w = rect.get_width()
        plt.text(w + 0.6, rect.get_y() + rect.get_height()/2, f"{w:.1f}%", va="center", ha="left", fontsize=8, color="#333333")

    plt.yticks(y, labels, fontsize=9)
    plt.xticks(fontsize=9)
    plt.xlabel("Sample Proportion (%)", fontsize=12)
    plt.ylabel("CER Bins", fontsize=12)
    plt.title("Cantonese vs Mandarin: Proportions across CER Bins (Exclude single-word samples)", fontsize=14, pad=10)
    # 样本占比范围固定为 0–30%
    plt.xlim(0, 30)
    plt.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.6)
    # 将图例放在图表右上角外侧，避免遮挡
    plt.legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, frameon=False)
    plt.tight_layout(rect=(0.0, 0.0, 0.82, 1.0))
    plt.savefig(OUTPUT_IMAGE_PATH, dpi=150)
    plt.close()
    print(f"对比图已保存: {OUTPUT_IMAGE_PATH}")


if __name__ == "__main__":
    main()


