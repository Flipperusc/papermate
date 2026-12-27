"""Verify optional publication data, privacy and conflicting saves with no DOI lookup."""

from __future__ import annotations

import csv
import io
from concurrent.futures import ThreadPoolExecutor

from test_support import use_test_runtime

runtime = use_test_runtime()
from src import literature_card_service as cards
from src import publication
from src.auth_service import create_user
from src.card_catalog import CardCatalog
from src.card_formats import EXTENDED_CSV, format_cards
from src.db import save_paper_and_chunks
from src.team_service import add_team_member_by_username, ensure_user_workspace


def rejects(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (ValueError, PermissionError):
        return
    raise AssertionError(f"Unexpected success: {fn.__name__}")


def formats():
    assert publication.normalize({})["doi"] == ""
    valid = "10.1234/Test_5.四"
    for value in (
        valid,
        "doi: " + valid,
        "https://doi.org/" + valid + "?src=demo",
        "HTTP://DX.DOI.ORG/10.1234/Test_5.%E5%9B%9B",
    ):
        assert publication.normalize({"doi": value})["doi"] == valid
    for value in (
        "https://invalid.example/" + valid,
        "10.1234/",
        valid + "}",
        "10.123/test",
        "10.1234/test thing",
        "https://doi.org/10.1234/a%0Db",
        "10.1234/\x00",
        "10.1234/b\nER  - ",
        "doi: " + "x" * 600,
    ):
        rejects(publication.normalize, {"doi": value})
    for key, value in (
        ("publication_type", "unsupported"),
        ("venue", "A\nDO  - data"),
        ("issue", "x" * 51),
        ("pages", 1),
    ):
        rejects(publication.normalize, {key: value})
    row = {
        "card_id": 3,
        "title": "Test",
        "publication_type": "conference",
        "venue": "Proceedings & Notes",
        "pages": "A3–A9",
        "doi": valid,
    }
    bib = format_cards([row], "BibTeX")
    assert (
        "@inproceedings{" in bib
        and r"booktitle = {Proceedings \& Notes}" in bib
        and "pages = {A3--A9}" in bib
    )
    assert "doi = {" + valid + "}" in bib
    ris = format_cards([row], "RIS")
    assert "TY  - CPAPER" in ris and "C3  - Proceedings & Notes" in ris
    assert "SP  - A3\r\nEP  - A9" in ris and f"DO  - {valid}" in ris
    assert "SP  - e50" in format_cards([{**row, "pages": "e50"}], "RIS")
    assert "EP  -" not in format_cards([{**row, "pages": "e50"}], "RIS")
    row["venue"] = "=formula"
    output = format_cards([row], EXTENDED_CSV)
    assert "'=formula" in output


def persistence():
    owner, editor = [create_user(name, "local-fixture")["user_id"] for name in ("test-owner", "editor")]
    scope = ensure_user_workspace(owner)
    team, project = scope["team_id"], scope["project_id"]
    add_team_member_by_username(owner, team, "editor", "editor")
    save_paper_and_chunks(
        {
            "paper_id": "publications",
            "file_name": "Test.pdf",
            "file_size_bytes": 5,
            "save_path": "fixture",
            "page_count": 1,
            "total_chars": 0,
            "team_id": team,
            "project_id": project,
            "owner_user_id": owner,
        },
        [],
    )
    lib = cards.ensure_default_card_library(owner, team)
    lid = lib["library_id"]
    fields = {"title": "A title", "year": "2026", "authors": "张三；Wang, Wei"}
    ref = {
        "publication_type": "journal",
        "venue": "Journal of Tests",
        "volume": "42",
        "issue": "1",
        "pages": "99-106",
        "doi": "doi: 10.1234/Test_6",
    }
    cid, other = [
        cards.save_literature_card(
            "publications", cards.build_card_markdown(fields), owner, lid, team, project
        )
        for _ in range(2)
    ]
    mine, shared = [CardCatalog(uid, team, project) for uid in (owner, editor)]
    assert not shared.details()
    initial = (lib["name"], lib["visibility"])
    cards.configure_library(owner, team, lid, "Published", True, expected=initial)
    rejects(cards.configure_library, owner, team, lid, "stale", False, expected=initial)
    assert shared.options()["libraries"][0]["name"] == "Published"
    rejects(cards.update_literature_card, cid, fields, editor, team, revision=1, reference=ref)
    rejects(cards.update_literature_card, cid, fields, owner, team, revision=1, reference={"doi": "bad"})

    def apply(_):
        try:
            cards.update_literature_card(cid, fields, owner, team, revision=1, reference=ref)
            return 1
        except ValueError:
            return 0

    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(apply, range(2))) == 1
    card = mine.details(cid)[0]
    assert card["revision"] == 2 and card["doi"] == "10.1234/Test_6"
    assert CardCatalog(editor, team, project, search="TEST_6").page()[1] == 1
    assert CardCatalog(editor, team, project, search="journal of").details()[0]["card_id"] == cid
    for kind in ("Markdown", "RIS", "BibTeX", EXTENDED_CSV):
        assert card["doi"] in shared.export(cid, kind)
    assert "JF  - Journal of Tests" in shared.export(cid, "RIS")
    assert "@article" in shared.export(cid, "BibTeX") and "number = {1}" in shared.export(cid, "BibTeX")
    assert len(next(csv.reader(io.StringIO(shared.export(cid, "CSV"))))) == 7
    assert len(next(csv.reader(io.StringIO(shared.export(cid, EXTENDED_CSV))))) == 13
    cards.update_literature_card(cid, dict(fields, title="Revised"), owner, team)
    assert mine.details(cid)[0]["doi"] == card["doi"]
    rejects(cards.delete_literature_cards, [cid, other], owner, team, revisions={cid: 2, other: 1})
    assert mine.page()[1] == 2
    cards.configure_library(owner, team, lid, "Private", False, expected=("Published", "team"))
    rejects(shared.export, cid, "BibTeX")
    assert not CardCatalog(editor, team, project, search="TEST_6").page()[0]
    cards.update_literature_card(cid, fields, owner, team, revision=3, reference={})
    assert "DOI" not in mine.export(cid) and "@misc" in mine.export(cid, "BibTeX")
    assert cards.delete_literature_cards([cid, other], owner, team, revisions={cid: 4, other: 1}) == 2


if __name__ == "__main__":
    formats()
    persistence()
    print("Publication identifiers, formats, search, sharing and optimistic writes passed")
