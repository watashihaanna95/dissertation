import sys
from typing import Optional

import pandas as pd


# ======================== 配置区（按需修改） ========================
# 目标TSV文件路径（将直接覆盖写回此文件）
TARGET_TSV_PATH: str = r"F:\Study\code\dissertation\doc\cn_transcriptions_results_20250811_172208_clean.tsv"

# 需要转换为简体的列名（将就地覆盖该列，不新建列）
TARGET_COLUMN: str = "sentence_clean"

# 文件编码
ENCODING: str = "utf-8"
# ====================== 配置区结束（按需修改） ======================


def _load_opencc() -> Optional["OpenCC"]:
    """尝试导入 OpenCC（推荐安装 opencc-python-reimplemented）。未安装则返回 None。"""
    try:
        from opencc import OpenCC  # pip install opencc-python-reimplemented
        return OpenCC("t2s")
    except Exception as exc:  # pragma: no cover
        print("未检测到可用的 opencc，已中止转换。")
        print("当前 Python 可执行文件:", sys.executable)
        print("请在同一环境中安装: pip install opencc-python-reimplemented")
        print(f"导入错误: {repr(exc)}")
        return None


def to_simplified_text(cc, text: str) -> str:
    if not text:
        return ""
    return cc.convert(text)


def main() -> None:
    cc = _load_opencc()
    if cc is None:
        return

    df = pd.read_csv(
        TARGET_TSV_PATH,
        sep="\t",
        encoding=ENCODING,
        dtype=str,
        keep_default_na=False,
    )

    if TARGET_COLUMN not in df.columns:
        raise KeyError(
            f"未找到列: {TARGET_COLUMN}. 现有列: {list(df.columns)}"
        )

    # 将该列从繁体转为简体（直接覆盖原列）。
    df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(lambda s: to_simplified_text(cc, s))

    # 原地覆盖写回
    df.to_csv(TARGET_TSV_PATH, sep="\t", encoding=ENCODING, index=False)
    print(
        f"已完成繁转简并覆盖保存: 文件='{TARGET_TSV_PATH}', 列='{TARGET_COLUMN}'"
    )


if __name__ == "__main__":
    main()













