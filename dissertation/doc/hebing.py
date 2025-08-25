import csv
import os
from typing import Dict, List, Set


def read_tsv_as_dicts(file_path: str, delimiter: str = "\t") -> List[Dict[str, str]]:
    with open(file_path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter=delimiter)
        return list(reader)


def write_tsv_from_dicts(
    file_path: str,
    rows: List[Dict[str, str]],
    fieldnames: List[str],
    delimiter: str = "\t",
) -> None:
    with open(file_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def main() -> None:
    # Resolve paths relative to this script's directory
    base_dir: str = os.path.dirname(os.path.abspath(__file__))
    other_path: str = os.path.join(base_dir, "other.tsv")
    validated_path: str = os.path.join(base_dir, "validated.tsv")
    invalidated_path: str = os.path.join(base_dir, "invalidated.tsv")
    output_path: str = os.path.join(base_dir, "hebing.tsv")

    # Read existing data
    other_rows: List[Dict[str, str]] = read_tsv_as_dicts(other_path)
    if not other_rows:
        raise RuntimeError("other.tsv 为空或没有数据行")

    # Use the column order from other.tsv
    with open(other_path, "r", encoding="utf-8", newline="") as f:
        other_reader = csv.reader(f, delimiter="\t")
        other_header: List[str] = next(other_reader)

    # Build a set of existing paths for fast membership checks
    if "path" not in other_header:
        raise RuntimeError("未在 other.tsv 中找到 'path' 列")

    existing_paths: Set[str] = set()
    for row in other_rows:
        path_value: str = row.get("path", "")
        if path_value:
            existing_paths.add(path_value)

    # Read validated + invalidated data
    validated_rows: List[Dict[str, str]] = read_tsv_as_dicts(validated_path)
    invalidated_rows: List[Dict[str, str]] = read_tsv_as_dicts(invalidated_path)

    added_count_validated: int = 0
    added_count_invalidated: int = 0
    added_paths: Set[str] = set()

    def maybe_append(row: Dict[str, str]) -> bool:
        """Append row if its path is new; return True if appended."""
        vpath: str = row.get("path", "")
        if not vpath:
            return False
        if vpath in existing_paths or vpath in added_paths:
            return False
        normalized_row: Dict[str, str] = {col: row.get(col, "") for col in other_header}
        other_rows.append(normalized_row)
        added_paths.add(vpath)
        return True

    # Append only rows with path not present in other.tsv (validated first, then invalidated)
    for vrow in validated_rows:
        if maybe_append(vrow):
            added_count_validated += 1

    for irow in invalidated_rows:
        if maybe_append(irow):
            added_count_invalidated += 1

    # Write merged output
    write_tsv_from_dicts(output_path, other_rows, fieldnames=other_header)

    print(
        f"完成合并：原始 {len(existing_paths)} 条，新增（validated) {added_count_validated} 条，新增（invalidated）{added_count_invalidated} 条，合并后共 {len(other_rows)} 条。\n"
        f"输出文件：{output_path}"
    )


if __name__ == "__main__":
    main()


