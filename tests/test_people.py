"""PI names grouped into people."""

from argoui.people import pi_directory, pi_key, split_pi_field


def test_split_rosters_and_junk():
    assert [p for p, _ in split_pi_field("Susan WIJFFELS/Steven JAYNE; Pelle ROBBINS")] == [
        "Susan WIJFFELS", "Steven JAYNE", "Pelle ROBBINS"]
    assert split_pi_field("n/a") == []
    assert split_pi_field("   ") == []
    long = "A PERSON, B PERSON, C PERSON, D PERSON, E PERSON, KEN JOHNSO"
    assert split_pi_field(long)[-1] == ("KEN JOHNSO", True)


def test_keys_fold_case_and_name_order():
    assert pi_key("GREGORY JOHNSON") == pi_key("Gregory Johnson") == "JOHNSON|G"
    assert pi_key("Xavier ANDRE") == "ANDRE|X"
    assert pi_key("RISER") == "RISER"


def test_directory_makes_one_entry_per_person():
    raw = ["GREGORY JOHNSON", "Gregory Johnson", "Gregory C. Johnson",
           "Dean ROEMMICH, Sarah PURKEY", "Dean ROEMMICH", "ROEMMICH, GILSON"]
    labels, groups = pi_directory(raw)
    johnsons = [L for L in labels if L.lower().startswith("gregory")]
    assert len(johnsons) == 1
    roemmich = next(L for L in labels if "Roemmich" in L)
    # solo floats, team floats and bare-surname rosters all reach the person
    assert groups[roemmich] == {"Dean ROEMMICH, Sarah PURKEY", "Dean ROEMMICH",
                                "ROEMMICH, GILSON"}
    assert any("Purkey" in L for L in labels)


def test_truncated_tail_name_folds_into_the_full_person():
    roster = "ANNA ONE, BEN TWO, CARL THREE, DAN FOUR, EVE FIVE, KEN JOHNSO"
    assert len(roster) >= 60           # the fixed-width meta field was full
    labels, groups = pi_directory(["Ken Johnson", roster])
    assert "Ken Johnso" not in labels
    assert roster in groups["Ken Johnson"]
