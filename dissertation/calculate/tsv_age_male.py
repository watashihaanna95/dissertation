import pandas as pd


# ======================== 配置区（按需修改） ========================
# [需修改] 目标TSV文件路径（包含 age, gender, accents, locale 等列）
# 例如 Common Voice 的元数据 TSV。请将下方路径改为你的文件路径。
TARGET_TSV_PATH: str = r"F:\Study\code\dissertation\doc\yue_hebing.tsv"

# [可修改] 文件编码
ENCODING: str = "utf-8"
# ====================== 配置区结束（按需修改） ======================


def print_distribution(df: pd.DataFrame, column_name: str) -> None:
    if column_name not in df.columns:
        print(f"列缺失，已跳过: {column_name}")
        return
    series = df[column_name].astype(str).str.strip()
    series = series.replace({"": "unknown"}).fillna("unknown")
    total = len(series)
    counts = series.value_counts()
    print(f"\n{column_name} 分布（总数={total}）：")
    for value, cnt in counts.items():
        pct = (cnt / total * 100.0) if total > 0 else 0.0
        print(f"- {value}: {cnt} ({pct:.2f}%)")


def main() -> None:
    df = pd.read_csv(
        TARGET_TSV_PATH,
        sep="\t",
        encoding=ENCODING,
        dtype=str,
        keep_default_na=False,
    )
    print_distribution(df, "age")
    print_distribution(df, "gender")
    print_distribution(df, "accents")
    print_distribution(df, "locale")


if __name__ == "__main__":
    main()













