"""Deep-link parsing."""

from argoui.ui.state import _ids


def test_url_lists_are_digits_only_and_deduplicated():
    # a repeated WMO would become two buttons with the same key and crash
    assert _ids("6903132.6903132.1902304") == ["6903132", "1902304"]
    assert _ids("6903132, abc.  1902304 ") == ["6903132", "1902304"]
    assert _ids("1.2.3.4", limit=3) == ["1", "2", "3"]
    assert _ids(None) == []
