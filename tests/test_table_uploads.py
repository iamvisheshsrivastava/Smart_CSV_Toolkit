"""Input formats shared by the cleaner, batch runner and merge UI."""

from io import BytesIO

import pandas as pd
import pytest

from table_uploads import read_table, worksheet_names


def upload(name, contents):
    file = BytesIO(contents)
    file.name = name
    return file


@pytest.mark.parametrize(
    "name, contents",
    [
        ("cities.csv", b'id,city\n1,"Paris, France"\n'),
        ("cities.TSV", b"id\tcity\n1\tParis, France\n"),
    ],
)
def test_text_uploads_can_be_read_again_on_rerun(name, contents):
    file = upload(name, contents)
    assert worksheet_names(file) == []
    expected = pd.DataFrame({"id": [1], "city": ["Paris, France"]})
    for _ in range(2):
        pd.testing.assert_frame_equal(read_table(file), expected)


def test_excel_defaults_to_first_sheet_and_reads_the_selected_sheet():
    file = upload("cities.XLSX", b"")
    first = pd.DataFrame({"id": [1], "city": ["London"]})
    second = pd.DataFrame({"id": [2], "city": ["東京"]})
    with pd.ExcelWriter(file, engine="openpyxl") as writer:
        first.to_excel(writer, sheet_name="Europe", index=False)
        second.to_excel(writer, sheet_name="Asia", index=False)

    assert worksheet_names(file) == ["Europe", "Asia"]
    pd.testing.assert_frame_equal(read_table(file), first)
    pd.testing.assert_frame_equal(read_table(file, "Asia"), second)
    assert worksheet_names(file) == ["Europe", "Asia"]


def test_invalid_workbook_identifies_the_file():
    with pytest.raises(ValueError, match="cities.xlsx"):
        worksheet_names(upload("cities.xlsx", b"not an Excel workbook"))


def test_switching_worksheets_clears_previous_cleaner_output(monkeypatch):
    import sys
    from unittest.mock import MagicMock

    import streamlit as st
    from streamlit.testing.v1 import AppTest

    file = upload("cities.xlsx", b"")
    with pd.ExcelWriter(file, engine="openpyxl") as writer:
        pd.DataFrame({"city": ["London"]}).to_excel(writer, sheet_name="Europe", index=False)
        pd.DataFrame({"city": ["東京"]}).to_excel(writer, sheet_name="Asia", index=False)
    file.file_id = "cities"
    file.size = len(file.getvalue())

    # AppTest does not provide a file uploader driver.
    def uploader(label, type, key=None, **kwargs):
        if type == ["json"]:
            return None
        assert set(type) == {"csv", "tsv", "xlsx", "xls"}
        return [] if kwargs.get("accept_multiple_files") else file

    monkeypatch.setattr(st, "file_uploader", uploader)
    monkeypatch.setitem(sys.modules, "vector_store.store", MagicMock())
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    assert app.dataframe[0].value["city"].tolist() == ["London"]

    app.session_state["cleaned_df"] = app.dataframe[0].value
    app.selectbox(key="cleaner_sheet_cities").select("Asia").run()
    assert not app.exception
    assert app.dataframe[0].value["city"].tolist() == ["東京"]
    assert "cleaned_df" not in app.session_state
