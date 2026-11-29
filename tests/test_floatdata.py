"""Reading a float's profile file."""

import numpy as np
import pytest

from argoui.floatdata import ArgoFloat, View, decode_flags, open_profile_file
from conftest import BGC_FLOAT, CORE_FLOAT, ROOT, needs


def test_flags_decode_from_bytes_objects_and_text():
    assert decode_flags(np.array([b"1", b"4", b" "])).tolist() == ["1", "4", ""]
    assert decode_flags(np.array([b"1", None, float("nan")], dtype=object)).tolist() == [
        "1", "", "nan"]
    assert decode_flags(np.array([["1", " 2"]])).tolist() == [["1", "2"]]


def test_views():
    assert View.of("Adjusted (A/D)") is View.ADJUSTED
    assert View.of("anything else") is View.ADJUSTED
    assert View.REALTIME.qc is False and View.QC.qc and View.ADJUSTED.adjusted
    assert not View.QC.adjusted


@pytest.fixture(scope="module")
def bgc(cat):
    wmo, rel = BGC_FLOAT
    path = str(ROOT / rel)
    return ArgoFloat(wmo, open_profile_file(path), path, cat.row(wmo), cat.sensors_of(wmo))


@needs(BGC_FLOAT)
def test_bgc_float_frames_and_derived_fields(bgc):
    assert {"SIGMA0", "CT", "SA", "PT", "AOU", "MLD"}.issubset(bgc.ds.variables)
    opts = bgc.plottable()
    assert "TEMP" in opts and "NITRATE" in opts and opts[-1] in ("AOU", "SIGMA0", "SA",
                                                                 "CT", "PT")
    raw, _p, _v = bgc.frame("TEMP", View.REALTIME)
    qc, _p, _v = bgc.frame("TEMP", View.QC)
    assert len(qc) <= len(raw) and "qc" in qc.columns
    assert set(qc["qc"].unique()).issubset({1, 2, 5, 8})
    assert {"pres", "value", "cycle", "lat", "lon", "time"}.issubset(raw.columns)


@needs(BGC_FLOAT)
def test_bgc_float_metadata(bgc):
    assert bgc.is_bgc and bgc.type_label == "BGC"
    assert bgc.tag.startswith(f"Float {bgc.wmo}  ·  latest profile ")
    assert bgc.cycles() == sorted(bgc.cycles()) and len(bgc.cycles()) > 100
    assert bgc.median_position() is not None
    table, pos = bgc.qc_summary()
    assert "TEMP" in set(table["parameter"]) and "Position" in pos
    assert bgc.data_mode("TEMP").startswith(("R:", "A:", "D:", "(float)"))


@needs(CORE_FLOAT)
def test_core_float_has_no_bgc_parameters(cat):
    wmo, rel = CORE_FLOAT
    path = str(ROOT / rel)
    f = ArgoFloat(wmo, open_profile_file(path), path, cat.row(wmo), cat.sensors_of(wmo))
    assert not f.is_bgc and "Deep" in f.type_label
    assert "DOXY" not in f.plottable()
    df, pcol, vcol = f.frame("TEMP", View.ADJUSTED)
    assert pcol == "PRES_ADJUSTED" and vcol == "TEMP_ADJUSTED" and len(df) > 1000
