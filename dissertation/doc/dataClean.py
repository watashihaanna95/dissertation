import re
import string
from typing import Iterable

import pandas as pd
import sys

# （可选）繁体转简体所需库。若未安装，将自动跳过繁转简步骤。
try:
    # 建议安装：pip install opencc-python-reimplemented
    # 该包的 import 名称仍为 opencc
    from opencc import OpenCC
    _OPENCC_T2S = OpenCC('t2s')
    _OPENCC_IMPORT_ERROR = None
except Exception as _e:  # pragma: no cover - 环境未安装 opencc 时走此分支
    _OPENCC_T2S = None
    _OPENCC_IMPORT_ERROR = repr(_e)


# ======================== 配置区（按需修改） ========================
# [需修改] 指定要处理的TSV文件路径（相对或绝对路径均可）
INPUT_TSV_PATH: str = "F:\Study\code\dissertation\doc\cn_transcriptions_results_20250811_172208.tsv"

# [可修改] 指定输出TSV文件路径。若希望覆盖原文件，可将其改为与 INPUT_TSV_PATH 相同
OUTPUT_TSV_PATH: str = "F:\Study\code\dissertation\doc\cn_transcriptions_results_20250811_172208_clean.tsv"

# [需修改] 指定要清洗的列名（必须与TSV中的列名完全一致）
TARGET_COLUMN: str = "text_norm_zh"

# [可修改] 新列命名所使用的后缀；最终新列名为 f"{TARGET_COLUMN}_{CLEAN_SUFFIX}"，例如 text_clean
CLEAN_SUFFIX: str = "sentence_clean"

# [可修改] 文件编码（常见为"utf-8"或"utf-8-sig"；若遇到乱码可调整）
ENCODING: str = "utf-8"
# ====================== 配置区结束（按需修改） ======================

# [可修改] 是否将“新列”从繁体转为简体（默认 False）。
# 说明：
# - 仅影响新生成的列，不会修改原始列内容
# - 需先安装 opencc（推荐）：
#     pip install opencc-python-reimplemented
# - 若未安装 opencc，则该步骤会被自动跳过，并在控制台给出提示
CONVERT_NEW_COLUMN_TRAD_TO_SIMP: bool = True


def _build_punctuation_translation() -> dict[int, None]:
    """构造一个用于删除标点符号的翻译表。

    说明：
    - 这里包含了常见的 ASCII 标点与常见中文全角标点。
    - 如需保留某些符号，请从列表中删除。
    - 若发现遗漏的标点，可在列表中补充。
    """
    cjk_punctuations: str = (
        "，。！？、；：、“”‘’（）《》〈〉「」『』【】—…·"
        "．・･﹑﹐﹒﹔﹖﹗﹢﹣﹤﹥＝＠＃＄％＾＆＊｜＼／｀～"
        "！＂＃＄％＆＇（）＊＋，－．／：；＜＝＞？＠［＼］＾＿｀｛｜｝～"
    )
    all_punctuations: Iterable[str] = set(string.punctuation) | set(cjk_punctuations)
    return {ord(ch): None for ch in all_punctuations}


_PUNCT_TRANSLATION = _build_punctuation_translation()

# [可修改] 阿拉伯数字 -> 中文繁体 的映射（按需调整）。
_DIGIT_TO_TRAD = str.maketrans({
    "0": "零",
    "1": "一",
    "2": "二",
    "3": "三",
    "4": "四",
    "5": "五",
    "6": "六",
    "7": "七",
    "8": "八",
    "9": "九",
})



def remove_punctuation_and_spaces(text: str) -> str:
    """去掉文本中的所有标点和空白字符（空格、制表符、换行等）。"""
    if not text:
        return ""
    # 删除所有空白字符
    text = re.sub(r"\s+", "", text)
    # 删除标点符号（包含ASCII与常见中文标点）
    return text.translate(_PUNCT_TRANSLATION)


def to_lowercase_english(text: str) -> str:
    """将英文字符（a-z, A-Z）统一转为小写。其他文字不受影响。"""
    return text.lower()


def _number_to_spoken_under_1001_trad(n: int) -> str:
    """将 0 <= n <= 1000 按中文口语规则（繁体字）转写。

    例：
    0→零, 7→七, 10→十, 11→十一, 20→二十, 21→二十一,
    100→一百, 101→一百零一, 110→一百一十, 111→一百一十一, 1000→一千。
    """
    digits = {str(i): ch for i, ch in enumerate("零一二三四五六七八九")}
    if n == 0:
        return "零"
    if n == 1000:
        return "一千"

    parts: list[str] = []
    hundreds = n // 100
    tens = (n % 100) // 10
    ones = n % 10

    if hundreds:
        parts.append(digits[str(hundreds)] + "百")
        if tens == 0 and ones > 0:
            parts.append("零")

    if tens:
        if tens == 1 and hundreds == 0:
            parts.append("十")
        else:
            parts.append(digits[str(tens)] + "十")

    if ones:
        parts.append(digits[str(ones)])

    if not parts:
        # 覆盖 n 在 1..9 的情况（理论上前面已覆盖）
        return digits[str(n)]
    return "".join(parts)


def _digits_year_style_trad(num_str: str) -> str:
    """将纯数字字符串按“逐位读（年份风格）”转为繁体字。"""
    return num_str.translate(_DIGIT_TO_TRAD)


def convert_numbers_to_traditional(text: str) -> str:
    """按规则转换文本中的阿拉伯数字为繁体中文：
    - 数字 > 1000：按年份风格逐位转写（例：1001→一零零一，1994→一九九四）
    - 0 <= 数字 <= 1000：按中文口语规则转写（例：10→十，11→十一，100→一百，1000→一千）
    """
    def repl(match: re.Match[str]) -> str:
        num_str = match.group(0)
        try:
            value = int(num_str)
        except ValueError:
            return _digits_year_style_trad(num_str)

        if value > 1000:
            return _digits_year_style_trad(num_str)
        return _number_to_spoken_under_1001_trad(value)

    return re.sub(r"\d+", repl, text)


# —— 以下为“简体”版本（逻辑与繁体一致，字形同上，一般结果一致）——
def _number_to_spoken_under_1001_simp(n: int) -> str:
    digits = {str(i): ch for i, ch in enumerate("零一二三四五六七八九")}
    if n == 0:
        return "零"
    if n == 1000:
        return "一千"
    parts: list[str] = []
    hundreds = n // 100
    tens = (n % 100) // 10
    ones = n % 10
    if hundreds:
        parts.append(digits[str(hundreds)] + "百")
        if tens == 0 and ones > 0:
            parts.append("零")
    if tens:
        if tens == 1 and hundreds == 0:
            parts.append("十")
        else:
            parts.append(digits[str(tens)] + "十")
    if ones:
        parts.append(digits[str(ones)])
    if not parts:
        return digits[str(n)]
    return "".join(parts)


def _digits_year_style_simp(num_str: str) -> str:
    return num_str.translate(_DIGIT_TO_SIMP)


def convert_numbers_to_simplified(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        num_str = match.group(0)
        try:
            value = int(num_str)
        except ValueError:
            return _digits_year_style_simp(num_str)
        if value > 1000:
            return _digits_year_style_simp(num_str)
        return _number_to_spoken_under_1001_simp(value)
    return re.sub(r"\d+", repl, text)


def trad_to_simplified_full(text: str) -> str:
    """将整段文本的繁体字转为简体字（依赖 opencc，未安装则直接返回原文）。"""
    if not text:
        return ""
    if _OPENCC_T2S is None:
        return text
    return _OPENCC_T2S.convert(text)


def process_cell(raw: object) -> str:
    """对单个单元格执行清洗：
    1) 去掉标点和空格
    2) 英文字母变小写
    3) 阿拉伯数字变中文繁体
    """
    s = "" if pd.isna(raw) else str(raw)
    s = remove_punctuation_and_spaces(s)
    s = to_lowercase_english(s)
    # [需修改] 阿拉伯数字变中文繁体（>1000 按年份逐位，其余按口语）
    s = convert_numbers_to_traditional(s)
    # 阿拉伯数字变中文简体（如需改用简体，请注释上一行，并取消下一行注释）
    # s = convert_numbers_to_simplified(s)
    return s


def main() -> None:
    # 读取TSV
    df = pd.read_csv(
        INPUT_TSV_PATH,
        sep="\t",
        encoding=ENCODING,
        dtype=str,            # 以字符串读取，避免数值被自动转换
        keep_default_na=False # 空字符串保持为空，而不是NaN
    )

    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"未找到指定列: {TARGET_COLUMN}. 现有列名: {list(df.columns)}")

    # 生成新列名，并插入到原列的右侧
    new_col_name = f"{TARGET_COLUMN}_{CLEAN_SUFFIX}"
    col_index = list(df.columns).index(TARGET_COLUMN)

    cleaned_series = df[TARGET_COLUMN].apply(process_cell)
    df.insert(col_index + 1, new_col_name, cleaned_series)

    # [可选] 将新列从繁体转为简体（可按需开启或注释）
    if CONVERT_NEW_COLUMN_TRAD_TO_SIMP:
        if _OPENCC_T2S is None:
            print("提示：未检测到 opencc，已跳过‘新列繁转简’步骤。")
            if '_OPENCC_IMPORT_ERROR' in globals() and _OPENCC_IMPORT_ERROR:
                print(f"opencc 导入错误: {_OPENCC_IMPORT_ERROR}")
            print("当前 Python 可执行文件：", sys.executable)
            print("解决方案：pip install opencc-python-reimplemented （注意在与上述 Python 一致的环境中安装）")
        else:
            df[new_col_name] = df[new_col_name].apply(trad_to_simplified_full)

    # 保存结果
    df.to_csv(OUTPUT_TSV_PATH, sep="\t", encoding=ENCODING, index=False)
    print(
        f"已完成清洗：输入='{INPUT_TSV_PATH}', 目标列='{TARGET_COLUMN}', 新列='{new_col_name}', 输出='{OUTPUT_TSV_PATH}'"
    )


if __name__ == "__main__":
    main()


