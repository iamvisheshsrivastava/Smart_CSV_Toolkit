"""Tabular file readers shared by all three upload widgets."""

from pathlib import Path
from typing import BinaryIO

import pandas as pd


TABLE_TYPES = ("csv", "tsv", "xlsx", "xls")
EXCEL_TYPES = {".xlsx", ".xls"}


def worksheet_names(file: BinaryIO) -> list[str]:
    """List sheets in workbook order without loading each sheet into a DataFrame."""
    if Path(file.name).suffix.lower() not in EXCEL_TYPES:
        return []
    file.seek(0)
    try:
        with pd.ExcelFile(file) as workbook:
            names = workbook.sheet_names
    except Exception as exc:
        raise ValueError(
            f"Could not open {file.name}. Check that it is a valid Excel workbook."
        ) from exc
    if not names:
        raise ValueError(f"{file.name} has no worksheets.")
    return names


def read_table(file: BinaryIO, sheet_name: str | None = None) -> pd.DataFrame:
    """Read one table, rewinding after worksheet discovery or a Streamlit rerun."""
    file.seek(0)
    suffix = Path(file.name).suffix.lower()
    if suffix in EXCEL_TYPES:
        return pd.read_excel(file, sheet_name=sheet_name if sheet_name is not None else 0)
    if suffix == ".tsv":
        return pd.read_csv(file, sep="\t")
    if suffix == ".csv":
        return pd.read_csv(file)
    raise ValueError(f"Unsupported file type for {file.name}. Choose CSV, TSV, XLSX or XLS.")
