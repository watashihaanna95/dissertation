import pandas as pd
import numpy as np
from typing import Tuple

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


def process_dataset(ref_path: str, hyp_path: str, dataset_name: str) -> Tuple[int, int, int, int, int, float]:
    """处理单个数据集，返回统计结果"""
    print(f"\n=== 处理 {dataset_name} 数据集 ===")
    
    # 读取数据
    ref_df = pd.read_csv(ref_path, sep="\t", encoding=ENCODING, dtype=str, keep_default_na=False)
    hyp_df = pd.read_csv(hyp_path, sep="\t", encoding=ENCODING, dtype=str, keep_default_na=False)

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
        raise ValueError(f"{dataset_name} 按 file_name 对齐后没有样本，请检查两个文件是否匹配或列名是否正确。")

    print(f"对齐后样本数: {len(merged)}")

    # 逐样本统计
    total_S = total_D = total_I = total_N = 0
    for _, row in merged.iterrows():
        ref_text = row[f"{TEXT_COL}_ref"]
        hyp_text = row[f"{TEXT_COL}_hyp"]
        S, D, I, N = compute_edit_counts(ref_text, hyp_text)
        total_S += S
        total_D += D
        total_I += I
        total_N += N

    # 计算总体CER
    cer = (total_S + total_D + total_I) / total_N if total_N > 0 else 0.0

    return total_N, total_S, total_D, total_I, len(merged), cer


def main() -> None:
    print("开始计算粤语和普通话的CER统计（排除单个字样本）")
    print("=" * 60)

    # 处理中文数据集
    cn_N, cn_S, cn_D, cn_I, cn_samples, cn_cer = process_dataset(
        CN_REF_TSV, CN_HYP_TSV, "普通话"
    )

    # 处理粤语数据集
    yue_N, yue_S, yue_D, yue_I, yue_samples, yue_cer = process_dataset(
        YUE_REF_TSV, YUE_HYP_TSV, "粤语"
    )

    # 计算总体统计
    total_N = cn_N + yue_N
    total_S = cn_S + yue_S
    total_D = cn_D + yue_D
    total_I = cn_I + yue_I
    total_samples = cn_samples + yue_samples
    total_cer = (total_S + total_D + total_I) / total_N if total_N > 0 else 0.0

    # 打印结果
    print("\n" + "=" * 60)
    print("最终统计结果（排除单个字样本后）")
    print("=" * 60)
    
    print(f"\n【普通话】")
    print(f"样本数: {cn_samples}")
    print(f"总字符数 N: {cn_N}")
    print(f"替换 S: {cn_S}")
    print(f"删除 D: {cn_D}")
    print(f"插入 I: {cn_I}")
    print(f"CER = (S + D + I) / N = {(cn_S + cn_D + cn_I)} / {cn_N} = {cn_cer:.6f}")

    print(f"\n【粤语】")
    print(f"样本数: {yue_samples}")
    print(f"总字符数 N: {yue_N}")
    print(f"替换 S: {yue_S}")
    print(f"删除 D: {yue_D}")
    print(f"插入 I: {yue_I}")
    print(f"CER = (S + D + I) / N = {(yue_S + yue_D + yue_I)} / {yue_N} = {yue_cer:.6f}")

    print(f"\n【总体】")
    print(f"样本数: {total_samples}")
    print(f"总字符数 N: {total_N}")
    print(f"替换 S: {total_S}")
    print(f"删除 D: {total_D}")
    print(f"插入 I: {total_I}")
    print(f"总体 CER = (S + D + I) / N = {(total_S + total_D + total_I)} / {total_N} = {total_cer:.6f}")


if __name__ == "__main__":
    main()



