import pandas as pd

# ======================== 配置区（按需修改） ========================
# [需修改] 目标TSV文件路径（默认：粤语最差识别区间 95–100% 的样本）
# TARGET_TSV_PATH: str = r"F:\Study\code\dissertation\calculate\yue_cer_bucket_worst.tsv"
TARGET_TSV_PATH: str = r"F:\Study\code\dissertation\calculate\cn_cer_bucket_worst.tsv"

# [可修改] 文件编码
ENCODING: str = "utf-8"
# ====================== 配置区结束（按需修改） ======================

def main() -> None:
    df = pd.read_csv(
        TARGET_TSV_PATH,
        sep="\t",
        encoding=ENCODING,
        dtype=str,
        keep_default_na=False,
    )

    if "sentence_clean_ref" not in df.columns:
        raise KeyError(f"未找到列: sentence_clean_ref. 现有列: {list(df.columns)}")
    if "detected_language" not in df.columns:
        raise KeyError(f"未找到列: detected_language. 现有列: {list(df.columns)}")

    total = len(df)
    print(f"总样本数: {total}")

    # 计算长度（以字符为单位）。先转为字符串并去除首尾空白
    ref_series = df["sentence_clean_ref"].astype(str).str.strip()
    lengths = ref_series.str.len()

    # 计算各长度样本数量和百分比
    length_counts = {}
    for i in range(1, 10):
        cnt = int((lengths == i).sum())
        pct = (cnt / total * 100.0) if total > 0 else 0.0
        length_counts[i] = (cnt, pct)

    # 处理≥10字的样本
    cnt_ge10 = int((lengths >= 10).sum())
    pct_ge10 = (cnt_ge10 / total * 100.0) if total > 0 else 0.0
    length_counts["≥10"] = (cnt_ge10, pct_ge10)

    print("长度分布（按字符数）：")
    for length, (count, percentage) in length_counts.items():
        print(f"- 仅{length}字: {count} ({percentage:.2f}%)")

    # 4) detected_language 分布（数量与占比）。空值统一归类为 unknown
    lang_series = df["detected_language"].replace({"": "unknown"}).fillna("unknown")
    lang_counts = lang_series.value_counts()
    print("detected_language 分布：")
    for lang, cnt in lang_counts.items():
        pct = (cnt / total * 100.0) if total > 0 else 0.0
        print(f"- {lang}: {cnt} ({pct:.2f}%)")

    # —— 各长度分布内的 top3 detected_language ——
    def print_top3_for_subset(mask, title: str) -> None:
        subset = df.loc[mask]
        sub_total = len(subset)
        print(f"\n{title} 内 detected_language Top3（共{sub_total} 条）：")
        if sub_total == 0:
            print("- 无样本")
            return
        sub_lang = subset["detected_language"].replace({"": "unknown"}).fillna("unknown")
        counts = sub_lang.value_counts().head(3)
        for lang, cnt in counts.items():
            pct = (cnt / sub_total * 100.0) if sub_total > 0 else 0.0
            print(f"- {lang}: {cnt} ({pct:.2f}%)")

    # 打印各长度样本的语言分布
    for i in range(1, 10):
        print_top3_for_subset(lengths == i, f"{i}字")

    print_top3_for_subset(lengths >= 10, "≥10字样本")

if __name__ == "__main__":
    main()