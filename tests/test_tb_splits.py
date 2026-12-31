"""Patient isolation and source balance for TB metadata workbooks."""
import json

import pandas as pd
import pytest

from src.data.make_tb_splits import generate_tb_split, patient_stem


def test_patient_grouped_strata_and_repeatability(tmp_path):
    for diagnosis in ("Normal", "Tuberculosis"):
        rows = [{"FILE NAME": f"{diagnosis}_{site}_{i}_{view}", "PaTiEnT ID": f"{diagnosis}-{site}-{i}",
                 "SiTe": site} for site in ("A", "B") for i in range(20) for view in ("front", "other")]
        pd.DataFrame(rows).to_excel(tmp_path / f"{diagnosis}.metadata.xlsx", index=False)
    path = tmp_path / "tb.csv"
    a = generate_tb_split(tmp_path, path, 42)
    b = generate_tb_split(tmp_path, path, 42)
    pd.testing.assert_frame_equal(a, b)
    assert a.groupby("patient_id").split.nunique().max() == 1
    for _, group in a.groupby(["label", "data_source"]):
        assert group.split.value_counts().to_dict() == {"train": 28, "val": 4, "test": 8}
    summary = json.loads(path.with_suffix(".summary.json").read_text())
    assert summary == a.attrs["summary"]
    for stats in summary["splits"].values():
        assert stats["positive_rate"] == .5 and set(stats["by_source"]) == {"A", "B"}


def test_missing_ids_and_mixed_sources(tmp_path):
    rows = [{"FILE NAME": name, "subject_id": pid, "data_source": site} for name, pid, site in [
        ("S7_PA.png", "P1", "A"), ("s7_LAT_copy (2).png", "", "B"), ("diff", "p1", "C"),
        ("s8_view1", "", "A"), ("S8-view2", "", "A"), ("s9", "", "A"), ("s10", "", "A")]]
    pd.DataFrame(rows).to_excel(tmp_path / "Normal.metadata.xlsx", index=False)
    frame = generate_tb_split(tmp_path, tmp_path / "out.csv")
    assert frame.patient_id.tolist()[:5] == ["p1", "p1", "p1", "s8", "s8"]
    assert frame.groupby("patient_id").split.nunique().max() == 1
    assert set(frame.split) == {"train", "val", "test"}
    assert patient_stem("Normal-1.png") != patient_stem("Normal-2.png")


def test_ambiguous_partial_identity_fails_closed(tmp_path):
    pd.DataFrame({"FILE NAME": ["x_pa", "x_ap", "x_lat"], "PID": ["p1", "p2", ""]}).to_excel(
        tmp_path / "Normal.metadata.xlsx", index=False)
    with pytest.raises(ValueError, match="Ambiguous"):
        generate_tb_split(tmp_path, tmp_path / "out.csv")
