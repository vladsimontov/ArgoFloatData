"""Principal investigators as people, not spellings.

Argo pi_name fields mix case, initials, name order and multi-PI rosters, so
one person appears under many spellings ('STEPHEN RISER', 'Steve Riser',
'STEPHEN RISER/KEN JOHNSON'). The directory splits rosters, keys each person
by (surname, first initial), labels the group with its most common spelling,
and remembers every raw field value the person appears in, so a filter on a
person matches their solo and team floats alike.
"""

import pandas as pd

_JUNK = {"", "n/a", "na", "unknown", "-", "none"}


def split_pi_field(raw):
    """One pi_name field -> [(person, maybe_truncated)].

    Argo meta strings are fixed width, so the LAST person of a long roster
    can be cut mid-name ('..., KEN JOHNSO'); the flag marks that suspicion."""
    s = str(raw).strip()
    if s.lower() in _JUNK:
        return []
    truncated = len(s) >= 60
    for sep in ("/", ";", " and ", " AND ", " And "):
        s = s.replace(sep, ",")
    out = []
    for part in s.split(","):
        part = " ".join(part.replace(".", " ").split())
        if sum(c.isalpha() for c in part) >= 2:
            out.append(part)
    return [(p, truncated and i == len(out) - 1) for i, p in enumerate(out)]


def pi_key(person):
    """'SURNAME|I' key folding case, initials and nicknames into one person.

    In a mixed-case name the all-caps token is the surname (Coriolis style,
    'Xavier ANDRE'); otherwise the last token is. A one-word name keys as the
    bare surname and may fold into a full name later."""
    toks = [t for t in person.replace("-", " ").split()
            if any(c.isalpha() for c in t)]
    if not toks:
        return None
    if len(toks) == 1:
        return toks[0].upper()
    ups = [t for t in toks if t.isupper() and len(t) > 1]
    sur = ups[-1] if (ups and len(ups) < len(toks)) else toks[-1]
    first = next((t for t in toks if t is not sur), toks[0])
    return f"{sur.upper()}|{first[0].upper()}"


def pi_directory(pi_values):
    """People behind a column of raw pi_name values.

    Returns (labels sorted by surname, {label: frozenset of raw values})."""
    raw = pd.Series(pi_values).dropna().astype(str).str.strip()
    counts = raw[raw != ""].value_counts()
    groups, suspects = {}, {}
    for rv, n in counts.items():
        for person, trunc in split_pi_field(rv):
            k = pi_key(person)
            if k is None:
                continue
            g = (suspects if trunc else groups).setdefault(
                k, {"spellings": {}, "raws": set()})
            g["spellings"][person] = g["spellings"].get(person, 0) + int(n)
            g["raws"].add(rv)

    # a truncated tail name folds into the unique full person it prefixes; the
    # cut spelling never becomes a label, only its floats carry over
    for k, g in suspects.items():
        if k in groups:
            groups[k]["raws"] |= g["raws"]
            continue
        if "|" in k:
            sur, ini = k.split("|")
            cands = [fk for fk in groups if "|" in fk
                     and fk.split("|")[1] == ini and fk.split("|")[0].startswith(sur)]
        else:
            cands = [fk for fk in groups if fk.split("|")[0].startswith(k)]
        if len(cands) == 1:
            groups[cands[0]]["raws"] |= g["raws"]
        else:
            groups[k] = g          # ambiguous or unknown: keep it, never lose floats

    # 'WIJFFELS, JAYNE, ROBBINS' rosters: a bare surname joins the one full-name
    # group with that surname; an ambiguous surname stays its own entry
    for k in [x for x in list(groups) if "|" not in x]:
        full = [fk for fk in groups if "|" in fk and fk.split("|")[0] == k]
        if len(full) == 1:
            groups[full[0]]["raws"] |= groups.pop(k)["raws"]

    label_raws, surname_of = {}, {}
    for k, g in groups.items():
        best = max(g["spellings"].items(), key=lambda kv: (kv[1], len(kv[0])))[0].title()
        label_raws.setdefault(best, set()).update(g["raws"])
        surname_of[best] = k.split("|")[0].title()
    labels = sorted(label_raws, key=lambda L: (surname_of.get(L, L), L))
    return labels, {L: frozenset(r) for L, r in label_raws.items()}


def people_by_raw(groups):
    """Invert pi_directory's groups: raw pi_name value -> [person labels]."""
    out = {}
    for label, raws in groups.items():
        for rv in raws:
            out.setdefault(rv, []).append(label)
    return out
