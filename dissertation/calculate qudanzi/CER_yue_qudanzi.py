import pandas as pd
import numpy as np
from typing import Tuple, List, Dict

# 可选：直方图绘制（若未安装matplotlib，将仅打印提示而跳过绘图）
try:
    import matplotlib.pyplot as plt  # pip install matplotlib
    _HAS_MPL = True
except Exception:
    plt = None
    _HAS_MPL = False


# ======================== 配置区（按需修改） ========================
# [需修改] 粤语数据集的“标准参考文本”路径（包含 file_name 与 sentence_clean 列）
REF_TSV_PATH: str = r"F:\Study\code\dissertation\doc\yue_hebing_clean.tsv"

# [需修改] 粤语数据集的“ASR后文本”路径（包含 file_name 与 sentence_clean 列）
HYP_TSV_PATH: str = r"F:\Study\code\dissertation\doc\yue_transcriptions_results_20250811_144913_clean.tsv"

# [可修改] 对齐与对比所使用的键与文本列名
FILE_KEY: str = "file_name"           # 两侧数据对齐的主键
TEXT_COL: str = "sentence_clean"       # 进行CER对比的文本列

# [可修改] 文件编码
ENCODING: str = "utf-8"
# [可修改] 直方图配置
HISTOGRAM_BIN_SIZE_PERCENT: int = 5  # 分桶宽度（单位：百分比），例如5表示0-5%、5-10%...
HISTOGRAM_OUTPUT_PATH: str = r"F:\Study\code\dissertation\calculate qudanzi\yue_cer_hist.png"

# [可修改] 最差两个区间各自的样本输出路径（仅 hyp 的 detected_language）
WORST_BUCKET_OUTPUT_TSV: str = r"F:\Study\code\dissertation\calculate qudanzi\yue_cer_bucket_worst.tsv"
SECOND_WORST_BUCKET_OUTPUT_TSV: str = r"F:\Study\code\dissertation\calculate qudanzi\yue_cer_bucket_second.tsv"
# ====================== 配置区结束（按需修改） ======================


def compute_edit_counts(ref: str, hyp: str) -> Tuple[int, int, int, int]:
    """基于Levenshtein距离的回溯，统计字符级 S(替换)、D(删除)、I(插入) 与 N(参考长度)。

    - ref: 参考文本
    - hyp: 识别文本
    返回: (S, D, I, N)
    """
    if ref is None:
        ref = ""
    if hyp is None:
        hyp = ""
    # 统一为字符串
    ref = str(ref)
    hyp = str(hyp)

    n = len(ref)
    m = len(hyp)

    # DP表: dp[i][j] 表示 ref[:i] 到 hyp[:j] 的编辑距离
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
                dp[i - 1][j] + 1,      # 删除
                dp[i][j - 1] + 1,      # 插入
                dp[i - 1][j - 1] + cost  # 替换/匹配
            )

    # 回溯统计 S/D/I
    i, j = n, m
    S = D = I = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] and ref[i - 1] == hyp[j - 1]:
            # 匹配
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            # 替换
            S += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            # 删除
            D += 1
            i -= 1
        else:
            # 插入
            I += 1
            j -= 1

    return S, D, I, n


def main() -> None:
    # 读取两个TSV（以字符串读取，避免数值被自动转换；空串保持为空）
    ref_df = pd.read_csv(REF_TSV_PATH, sep="\t", encoding=ENCODING, dtype=str, keep_default_na=False)
    hyp_df = pd.read_csv(HYP_TSV_PATH, sep="\t", encoding=ENCODING, dtype=str, keep_default_na=False)

    # 校验必要列
    for name, df in [("参考(REF)", ref_df), ("识别(HYP)", hyp_df)]:
        for col in [FILE_KEY, TEXT_COL]:
            if col not in df.columns:
                raise KeyError(f"{name} 缺少必要列: '{col}'。现有列: {list(df.columns)}")

    # 过滤掉单个字的样本（长度<=1的句子）
    ref_df_filtered = ref_df[ref_df[TEXT_COL].str.len() > 1].copy()
    hyp_df_filtered = hyp_df[hyp_df[TEXT_COL].str.len() > 1].copy()
    
    print(f"过滤前参考样本数: {len(ref_df)}, 过滤后: {len(ref_df_filtered)}")
    print(f"过滤前识别样本数: {len(hyp_df)}, 过滤后: {len(hyp_df_filtered)}")

    # 按 file_name 对齐，仅保留两边都存在的样本
    merged = pd.merge(
        ref_df_filtered[[FILE_KEY, TEXT_COL]].rename(columns={TEXT_COL: f"{TEXT_COL}_ref"}),
        hyp_df_filtered[[FILE_KEY, TEXT_COL]].rename(columns={TEXT_COL: f"{TEXT_COL}_hyp"}),
        on=FILE_KEY,
        how="inner",
    )

    if merged.empty:
        raise ValueError("按 file_name 对齐后没有样本，请检查两个文件是否匹配或列名是否正确。")

    # —— 逐样本统计 ——
    per_samples = []
    total_S = total_D = total_I = total_N = 0
    for _, row in merged.iterrows():
        file_name = row[FILE_KEY]
        ref_text = row[f"{TEXT_COL}_ref"]
        hyp_text = row[f"{TEXT_COL}_hyp"]
        S, D, I, N = compute_edit_counts(ref_text, hyp_text)
        total_S += S
        total_D += D
        total_I += I
        total_N += N
        cer_i = (S + D + I) / N if N > 0 else 0.0
        per_samples.append({
            "file_name": file_name,
            "S": S,
            "D": D,
            "I": I,
            "N": N,
            "CER": cer_i,
            f"{TEXT_COL}_ref": ref_text,
            f"{TEXT_COL}_hyp": hyp_text,
        })

    per_df = pd.DataFrame(per_samples)

    cer = (total_S + total_D + total_I) / total_N if total_N > 0 else 0.0

    # 打印整体统计结果
    print(f"样本数(对齐后): {len(merged)}")
    print(f"参考总字符数 N: {total_N}")
    print(f"替换 S: {total_S}")
    print(f"删除 D: {total_D}")
    print(f"插入 I: {total_I}")
    print(f"总体 CER = (S + D + I) / N = {(total_S + total_D + total_I)} / {total_N} = {cer:.6f}")

    # —— 直方图分桶 ——
    if HISTOGRAM_BIN_SIZE_PERCENT <= 0:
        print("提示：HISTOGRAM_BIN_SIZE_PERCENT 必须为正数，已跳过绘图。")
    else:
        cer_percent = np.clip(per_df["CER"].to_numpy(dtype=float) * 100.0, 0.0, 100.0)
        bin_size = int(HISTOGRAM_BIN_SIZE_PERCENT)
        edges = np.arange(0, 100 + bin_size, bin_size)  # [0,5,10,...,100]
        counts, _ = np.histogram(cer_percent, bins=edges)
        labels = [f"{edges[i]:.0f}–{edges[i+1]:.0f}%" for i in range(len(edges) - 1)]

        # 打印各分桶数量
        print("分桶统计：")
        for lab, cnt in zip(labels, counts):
            print(f"  {lab}: {int(cnt)}")

        if _HAS_MPL:
            try:
                # 字体与负号设置，尽量避免中文乱码
                plt.rcParams["font.sans-serif"] = [
                    "Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"
                ]
                plt.rcParams["axes.unicode_minus"] = False

                plt.figure(figsize=(11, 5))
                total = counts.sum() if counts.size > 0 else 0
                bar_color = "#4C78A8"
                edge_color = "#2F3B52"
                bar_width = 0.72  # 调小宽度以增加柱间距
                bars = plt.bar(labels, counts, width=bar_width, color=bar_color, edgecolor=edge_color, linewidth=0.6)

                # 在柱顶添加百分比标签
                if total > 0:
                    for rect, c in zip(bars, counts):
                        height = rect.get_height()
                        pct = (float(c) / float(total)) * 100.0
                        plt.text(
                            rect.get_x() + rect.get_width() / 2.0,
                            height,
                            f"{pct:.1f}%",
                            ha="center",
                            va="bottom",
                            fontsize=9,
                            color="#333333",
                        )

                plt.ylabel("样本数", fontsize=12)
                plt.xlabel("CER 区间", fontsize=12)
                plt.title("CER 直方图", fontsize=14, pad=10)
                plt.xticks(rotation=45, ha="right", fontsize=9)
                plt.yticks(fontsize=9)
                plt.tight_layout()
                plt.savefig(HISTOGRAM_OUTPUT_PATH, dpi=150)
                plt.close()
                print(f"直方图已保存: {HISTOGRAM_OUTPUT_PATH}")
            except Exception as e:
                print(f"绘图失败（已跳过）：{e}")
        else:
            print("未检测到 matplotlib，已跳过绘图。可执行 pip install matplotlib 以启用绘图。")

        # —— 固定区间提取：90–95% 与 95–100% ——
        # 直接用百分比条件筛选，避免分桶索引差异带来的空结果
        cer_pct_series = pd.Series(cer_percent, index=per_df.index)
        mask_90_95 = (cer_pct_series >= 90.0) & (cer_pct_series < 95.0)
        mask_95_100 = (cer_pct_series >= 95.0) & (cer_pct_series <= 100.0)

        # 选择并复制 DataFrame
        sel_90_95 = per_df.loc[mask_90_95].copy()
        sel_95_100 = per_df.loc[mask_95_100].copy()
        for _df in (sel_90_95, sel_95_100):
            _df["CER_percent"] = _df["CER"] * 100.0

        # 合并 ASR 文本的 detected_language（仅使用 hyp 的）
        if "detected_language" in hyp_df_filtered.columns:
            add_cols = hyp_df_filtered[[FILE_KEY, "detected_language"]].copy()
            sel_90_95 = sel_90_95.merge(add_cols, on=FILE_KEY, how="left")
            sel_95_100 = sel_95_100.merge(add_cols, on=FILE_KEY, how="left")

        out_cols = [
            "file_name", "CER", "CER_percent", "S", "D", "I", "N",
            f"{TEXT_COL}_ref", f"{TEXT_COL}_hyp", "detected_language",
        ]
        try:
            sel_95_100[out_cols].to_csv(WORST_BUCKET_OUTPUT_TSV, sep="\t", index=False, encoding=ENCODING)
            print(f"最差区间(95–100%)样本已写出: {WORST_BUCKET_OUTPUT_TSV} 共{len(sel_95_100)}条")
        except Exception as e:
            print(f"写出最差区间(95–100%) TSV失败：{e}")
        try:
            sel_90_95[out_cols].to_csv(SECOND_WORST_BUCKET_OUTPUT_TSV, sep="\t", index=False, encoding=ENCODING)
            print(f"次差区间(90–95%)样本已写出: {SECOND_WORST_BUCKET_OUTPUT_TSV} 共{len(sel_90_95)}条")
        except Exception as e:
            print(f"写出次差区间(90–95%) TSV失败：{e}")


if __name__ == "__main__":
    main()


