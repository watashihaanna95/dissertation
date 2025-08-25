import pandas as pd
import numpy as np
from typing import Tuple

# ======================== 配置区（按需修改） ========================
# 中文最差CER样本
CN_WORST_TSV: str = r"F:\Study\code\dissertation\calculate\cn_cer_bucket_worst.tsv"

# 粤语最差CER样本
YUE_WORST_TSV: str = r"F:\Study\code\dissertation\calculate\yue_cer_bucket_worst.tsv"

# 公共设置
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


def process_worst_dataset(worst_path: str, dataset_name: str) -> Tuple[int, int, int, int, int, float]:
    """处理最差CER数据集，返回统计结果"""
    print(f"\n=== 处理 {dataset_name} 最差CER数据集 ===")
    
    # 读取数据
    worst_df = pd.read_csv(worst_path, sep="\t", encoding=ENCODING, dtype=str, keep_default_na=False)

    # 校验必要列
    required_cols = ["sentence_clean_ref", "sentence_clean_hyp"]
    for col in required_cols:
        if col not in worst_df.columns:
            raise KeyError(f"最差CER文件缺少必要列: '{col}'。现有列: {list(worst_df.columns)}")

    # 过滤掉单个字的样本（长度<=1的句子）
    worst_df_filtered = worst_df[worst_df["sentence_clean_ref"].str.len() > 1].copy()
    
    print(f"过滤前最差CER样本数: {len(worst_df)}, 过滤后: {len(worst_df_filtered)}")

    if worst_df_filtered.empty:
        raise ValueError(f"{dataset_name} 过滤后没有样本，请检查数据。")

    # 逐样本统计
    total_S = total_D = total_I = total_N = 0
    for _, row in worst_df_filtered.iterrows():
        ref_text = row["sentence_clean_ref"]
        hyp_text = row["sentence_clean_hyp"]
        S, D, I, N = compute_edit_counts(ref_text, hyp_text)
        total_S += S
        total_D += D
        total_I += I
        total_N += N

    # 计算总体CER
    cer = (total_S + total_D + total_I) / total_N if total_N > 0 else 0.0

    return total_N, total_S, total_D, total_I, len(worst_df_filtered), cer


def main() -> None:
    print("开始计算粤语和普通话最差CER样本的统计（排除单个字样本）")
    print("=" * 60)

    # 处理中文最差CER数据集
    cn_N, cn_S, cn_D, cn_I, cn_samples, cn_cer = process_worst_dataset(
        CN_WORST_TSV, "普通话"
    )

    # 处理粤语最差CER数据集
    yue_N, yue_S, yue_D, yue_I, yue_samples, yue_cer = process_worst_dataset(
        YUE_WORST_TSV, "粤语"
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
    print("最差CER样本统计结果（排除单个字样本后）")
    print("=" * 60)
    
    print(f"\n【普通话最差CER样本】")
    print(f"样本数: {cn_samples}")
    print(f"总字符数 N: {cn_N}")
    print(f"替换 S: {cn_S}")
    print(f"删除 D: {cn_D}")
    print(f"插入 I: {cn_I}")
    print(f"CER = (S + D + I) / N = {(cn_S + cn_D + cn_I)} / {cn_N} = {cn_cer:.6f}")

    print(f"\n【粤语最差CER样本】")
    print(f"样本数: {yue_samples}")
    print(f"总字符数 N: {yue_N}")
    print(f"替换 S: {yue_S}")
    print(f"删除 D: {yue_D}")
    print(f"插入 I: {yue_I}")
    print(f"CER = (S + D + I) / N = {(yue_S + yue_D + yue_I)} / {yue_N} = {yue_cer:.6f}")

    print(f"\n【总体最差CER样本】")
    print(f"样本数: {total_samples}")
    print(f"总字符数 N: {total_N}")
    print(f"替换 S: {total_S}")
    print(f"删除 D: {total_D}")
    print(f"插入 I: {total_I}")
    print(f"总体 CER = (S + D + I) / N = {(total_S + total_D + total_I)} / {total_N} = {total_cer:.6f}")


if __name__ == "__main__":
    main()
