"""The data contract must reject bad inputs with a clear message."""

import pandas as pd
import pytest

from qcoverage.data import ContractError, dedup_keep_longest, to_binary


def test_labels_normalised():
    s = pd.Series([" Related", "unrelated ", "RELATED"])
    assert list(to_binary(s, {"related": 1, "unrelated": 0}, "t")) == [1, 0, 1]


def test_unknown_label_rejected():
    with pytest.raises(ContractError, match="outside"):
        to_binary(pd.Series(["related", "maybe"]), {"related": 1, "unrelated": 0}, "t")


def test_dedup_keeps_longest_and_logs():
    df = pd.DataFrame({"Post_ID": ["a", "a", "b"], "Post_Content": ["short", "much longer", "x"]})
    log: list[str] = []
    out = dedup_keep_longest(df, log, "t")
    assert len(out) == 2
    assert out.loc[out.Post_ID == "a", "Post_Content"].item() == "much longer"
    assert log and "a" in log[0]


def test_find_file_searches_subfolders_and_formats(tmp_path):
    from qcoverage.data import find_file
    (tmp_path / "Q1").mkdir()
    (tmp_path / "Q1" / "Q1_Human_Label.csv").write_text("x")
    (tmp_path / "Q10").mkdir()
    (tmp_path / "Q10" / "Q10_Human_Label.xlsx").write_text("x")
    assert find_file(tmp_path, "Q1_Human_Label*").name == "Q1_Human_Label.csv"   # not Q10
    assert find_file(tmp_path, "Q10_Human_Label*").suffix == ".xlsx"
    assert not find_file(tmp_path, "Q2_Human_Label*").exists()


def test_find_file_rejects_ambiguous(tmp_path):
    from qcoverage.data import find_file
    (tmp_path / "Q1_Human_Label.csv").write_text("x")
    (tmp_path / "Q1_Human_Label_new.csv").write_text("x")
    with pytest.raises(ContractError, match="several"):
        find_file(tmp_path, "Q1_Human_Label*")


def test_read_table_drops_empty_rows_and_unnamed(tmp_path):
    from qcoverage.data import read_table
    f = tmp_path / "t.csv"
    f.write_text("Post_ID,True_Label,\na,related,\n,,\n")
    df = read_table(f)
    assert list(df.columns) == ["Post_ID", "True_Label"] and len(df) == 1


def test_unclear_policy(tmp_path):
    from qcoverage.data import load_prediction_file
    f = tmp_path / "Q10_results.csv"
    pd.DataFrame({"Post_ID": ["a", "b", "c", "d"], "User_ID": ["u"] * 4,
                  "Post_Content": ["w", "x", "y", "z"],
                  "Related_Question_Label": ["related", "unclear", "unclear", "unclear"],
                  "Explanation": ["", 'text." Answer: 1. related 2. because',
                                  "Answer:  1. unrelated 2. no", "cannot tell"]}).to_csv(f, index=False)
    log: list[str] = []
    y, y0 = load_prediction_file(f, log, "reparse")
    assert list(y) == [1, 1, 0, 0]          # explicit answers recovered, no answer -> 0
    assert list(y0) == [1, 0, 0, 0]         # original parsing kept for the audit
    assert "1 related, 1 unrelated (explicit answer), 1 unrelated (no answer)" in log[0]
    y, _ = load_prediction_file(f, [], "unrelated")
    assert list(y) == [1, 0, 0, 0]
    with pytest.raises(ContractError):
        load_prediction_file(f, [], "fail")
