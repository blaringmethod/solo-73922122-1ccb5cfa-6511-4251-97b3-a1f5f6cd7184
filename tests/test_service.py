"""End-to-end tests for the rescan regrading service."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sqlite3
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

os.environ.setdefault("AK_DB_PATH", tempfile.mkdtemp(prefix="ak-test-") + "/ak.db")

import app.main as main_module  # noqa: E402


def make_sheet_png(path: Path, boxes: dict[str, tuple[int, int, int, int]],
                   size: tuple[int, int] = (200, 160),
                   marks: dict[str, int] | None = None,
                   base: int = 255) -> bytes:
    """Create an 8-bit grayscale sheet; each box optionally contains a mark."""
    image = Image.new("L", size, base)
    marks = marks or {}
    for qid, (x, y, w, h) in boxes.items():
        value = marks.get(qid)
        if value is None:
            continue
        for yy in range(y + 2, y + h - 2):
            for xx in range(x + 2, x + w - 2):
                image.putpixel((xx, yy), value)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


BOXES = {
    "Q1": (10, 10, 80, 60),
    "Q2": (110, 10, 80, 60),
    "Q3": (10, 90, 80, 60),
}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db = tmp_path / "ak.db"
    monkeypatch.setattr(main_module, "DB_PATH", str(db))
    main_module.store = None
    with TestClient(main_module.app) as c:
        yield c


def register(client, sheet_id="S1", marks=None, boxes=BOXES, size=(200, 160)):
    png = make_sheet_png(Path("/tmp"), boxes, size=size, marks=marks)
    resp = client.post(
        "/sheets",
        data={"sheet_id": sheet_id, "boxes": json.dumps([
            {"qid": q, "x": v[0], "y": v[1], "w": v[2], "h": v[3]} for q, v in boxes.items()
        ])},
        files={"image": ("sheet.png", png, "image/png")},
    )
    assert resp.status_code == 201, resp.text
    return png


def score_all(client, sheet_id, scores):
    creds = {}
    for qid, value in scores.items():
        resp = client.post(f"/sheets/{sheet_id}/questions/{qid}/credential")
        assert resp.status_code == 200, resp.text
        cred = resp.json()["credential"]
        creds[qid] = cred
        resp = client.post(
            f"/sheets/{sheet_id}/questions/{qid}/score",
            json={"score": value, "credential": cred},
        )
        assert resp.status_code == 200, resp.text
    return creds


def test_register_and_eligibility(client):
    register(client)
    view = client.get("/sheets/S1").json()
    assert view["total_questions"] == 3
    assert view["pending_questions"] == ["Q1", "Q2", "Q3"]
    assert view["total_score"] is None

    cred = client.post("/sheets/S1/questions/Q1/credential").json()
    assert cred["status"] == "pending"
    crop = client.get("/sheets/S1/questions/Q1/image")
    assert crop.status_code == 200
    assert crop.headers["content-type"] == "image/png"
    assert crop.headers["x-fingerprint"] == cred["fingerprint"]

    bad = client.post("/sheets/S1/questions/Q1/score", json={"score": 1, "credential": "forged"})
    assert bad.status_code == 403

    ok = client.post("/sheets/S1/questions/Q1/score",
                     json={"score": 8, "credential": cred["credential"]})
    assert ok.status_code == 200


def test_unaffected_question_credential_still_usable(client):
    """A credential issued before a rescan keeps working for an unchanged,
    still-ungraded question."""
    register(client, marks={"Q1": 0, "Q2": 0, "Q3": 0})
    score_all(client, "S1", {"Q1": 80, "Q2": 90})
    pending_q3 = client.post("/sheets/S1/questions/Q3/credential").json()
    assert pending_q3["status"] == "pending"

    changed = make_sheet_png(Path("/tmp"), BOXES, marks={"Q1": 0, "Q2": 30, "Q3": 0})
    resp = client.post("/sheets/S1/rescans",
                       files={"image": ("rescan.png", changed, "image/png")})
    assert resp.json()["changed_questions"] == ["Q2"]

    usable = client.post("/credentials/verify",
                         json={"credential": pending_q3["credential"]}).json()
    assert usable["usable_for_grading"] is True
    assert usable["fingerprint_matches_current"] is True

    resp = client.post("/sheets/S1/questions/Q3/score",
                       json={"score": 70, "credential": pending_q3["credential"]})
    assert resp.status_code == 200
    view = client.get("/sheets/S1").json()
    assert view["pending_questions"] == ["Q2"]


def test_revoked_credential_cannot_grade_after_revert(client):
    original = register(client, marks={"Q1": 0, "Q2": 0, "Q3": 0})
    score_all(client, "S1", {"Q1": 80, "Q2": 90, "Q3": 70})
    changed = make_sheet_png(Path("/tmp"), BOXES, marks={"Q1": 0, "Q2": 30, "Q3": 0})
    client.post("/sheets/S1/rescans",
                files={"image": ("rescan.png", changed, "image/png")})
    fresh = client.post("/sheets/S1/questions/Q2/credential").json()
    assert client.post("/sheets/S1/questions/Q2/score",
                       json={"score": 60, "credential": fresh["credential"]}).status_code == 200

    client.post("/sheets/S1/rescans",
                files={"image": ("revert.png", original, "image/png")})
    resp = client.post("/sheets/S1/questions/Q2/score",
                       json={"score": 90, "credential": fresh["credential"]})
    assert resp.status_code == 403
    view = client.get("/sheets/S1").json()
    assert view["questions"][1]["score"] is None


def test_total_only_when_complete(client):
    register(client)
    score_all(client, "S1", {"Q1": 80, "Q2": 90})
    view = client.get("/sheets/S1").json()
    assert view["pending_questions"] == ["Q3"]
    assert view["total_score"] is None
    assert view["submitted_state_complete"] is False

    score_all(client, "S1", {"Q3": 70})
    view = client.get("/sheets/S1").json()
    assert view["pending_questions"] == []
    assert view["total_score"] == 240
    assert view["submitted_state_complete"] is True


def test_rescan_only_changed_question_regrades(client):
    original = register(client, marks={"Q1": 0, "Q2": 0, "Q3": 0})
    creds = score_all(client, "S1", {"Q1": 80, "Q2": 90, "Q3": 70})

    # Change only Q2's answered pixels.
    changed = make_sheet_png(Path("/tmp"), BOXES, marks={"Q1": 0, "Q2": 30, "Q3": 0})
    resp = client.post("/sheets/S1/rescans",
                       files={"image": ("rescan.png", changed, "image/png")})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["changed_questions"] == ["Q2"]

    view = client.get("/sheets/S1").json()
    statuses = {q["qid"]: q["status"] for q in view["questions"]}
    scores = {q["qid"]: q["score"] for q in view["questions"]}
    assert statuses == {"Q1": "graded", "Q2": "pending", "Q3": "graded"}
    assert scores == {"Q1": 80, "Q2": None, "Q3": 70}
    assert view["pending_questions"] == ["Q2"]
    assert view["total_score"] is None

    # Old Q2 credential is dead; Q1/Q3 credentials remain usable.
    old_q2 = client.post("/credentials/verify", json={"credential": creds["Q2"]}).json()
    assert old_q2["usable_for_grading"] is False
    assert old_q2["status"] == "revoked"
    old_q1 = client.post("/credentials/verify", json={"credential": creds["Q1"]}).json()
    # Q1's credential was consumed by record_score; signature remains valid.
    assert old_q1["signature_valid"] is True
    assert old_q1["fingerprint_matches_current"] is True
    assert old_q1["usable_for_grading"] is False
    assert old_q1["reason"] == "凭据已用于录分"

    # The unchanged Q1/Q3 crops are still exactly the ones graded.
    q1_fp = client.get("/sheets/S1/questions/Q1/image").headers["x-fingerprint"]
    old_q1_row = client.get("/sheets/S1/questions/Q1").json()
    assert q1_fp == old_q1_row["fingerprint"] == creds["Q1"].split("|")[2]

    # Fresh Q2 credential reflects the new crop and can be graded.
    fresh = client.post("/sheets/S1/questions/Q2/credential").json()
    assert fresh["status"] == "pending"
    resp = client.post("/sheets/S1/questions/Q2/score",
                       json={"score": 60, "credential": fresh["credential"]})
    assert resp.status_code == 200
    view = client.get("/sheets/S1").json()
    assert view["total_score"] == 210  # 80 + 60 + 70

    # Reverting the rescan to the original image invalidates Q2 again.
    resp = client.post("/sheets/S1/rescans",
                       files={"image": ("revert.png", original, "image/png")})
    assert resp.status_code == 200
    assert resp.json()["changed_questions"] == ["Q2"]
    view = client.get("/sheets/S1").json()
    assert view["pending_questions"] == ["Q2"]
    assert view["total_score"] is None
    dead = client.post("/credentials/verify", json={"credential": fresh["credential"]}).json()
    assert dead["usable_for_grading"] is False


def test_bad_rescan_keeps_original(client):
    register(client, marks={"Q1": 0, "Q2": 0, "Q3": 0})
    score_all(client, "S1", {"Q1": 80, "Q2": 90, "Q3": 70})

    wrong_size = make_sheet_png(Path("/tmp"), BOXES, size=(210, 170), marks={"Q2": 30})
    resp = client.post("/sheets/S1/rescans",
                       files={"image": ("bad.png", wrong_size, "image/png")})
    assert resp.status_code == 422
    not_png = client.post("/sheets/S1/rescans",
                          files={"image": ("bad.txt", b"not a png", "image/png")})
    assert not_png.status_code == 422

    rgb = io.BytesIO()
    Image.new("RGB", (200, 160), (255, 255, 255)).save(rgb, format="PNG")
    colour = client.post("/sheets/S1/rescans",
                         files={"image": ("rgb.png", rgb.getvalue(), "image/png")})
    assert colour.status_code == 422

    view = client.get("/sheets/S1").json()
    assert view["pending_questions"] == []
    assert view["total_score"] == 240
    assert view["submitted_sha256"] == view["registered_sha256"]
    subs = client.get("/sheets/S1/submissions").json()
    assert [s["status"] for s in subs] == ["rejected", "rejected", "rejected"]
    assert all(s["changed_questions"] == [] for s in subs)


def test_register_rejects_bad_images(client):
    png16 = io.BytesIO()
    Image.new("I;16", (50, 40), 100).save(png16, format="PNG")
    resp = client.post("/sheets",
                       data={"sheet_id": "X", "boxes": json.dumps([{"qid": "Q1", "x": 0, "y": 0, "w": 10, "h": 10}])},
                       files={"image": ("x.png", png16.getvalue(), "image/png")})
    assert resp.status_code == 422

    resp = client.post("/sheets",
                       data={"sheet_id": "Y", "boxes": json.dumps([{"qid": "Q1", "x": 0, "y": 0, "w": 210, "h": 10}])},
                       files={"image": ("y.png", make_sheet_png(Path("/tmp"), BOXES), "image/png")})
    assert resp.status_code == 422  # box outside image

    dub = client.post("/sheets",
                      data={"sheet_id": "S2", "boxes": json.dumps([
                          {"qid": "Q1", "x": 0, "y": 0, "w": 10, "h": 10},
                          {"qid": "Q1", "x": 20, "y": 0, "w": 10, "h": 10}])},
                      files={"image": ("s.png", make_sheet_png(Path("/tmp"), BOXES), "image/png")})
    assert dub.status_code == 422


def test_credentials_survive_restart(client, tmp_path):
    register(client)
    cred = client.post("/sheets/S1/questions/Q1/credential").json()["credential"]
    before = client.post("/credentials/verify", json={"credential": cred}).json()
    assert before["usable_for_grading"] is True

    # Simulate a process restart: fresh Store instance, same DB and secret.
    main_module.store = None
    main_module.store = main_module.Store(main_module.DB_PATH)
    after = client.post("/credentials/verify", json={"credential": cred}).json()
    assert after["signature_valid"] is True
    assert after["known"] is True
    assert after["usable_for_grading"] is True

    # The credential still works for grading after the restart.
    resp = client.post("/sheets/S1/questions/Q1/score",
                       json={"score": 88, "credential": cred})
    assert resp.status_code == 200


def test_duplicate_sheet_conflict(client):
    register(client)
    with pytest.raises(Exception):
        register(client, sheet_id="S1")


def test_unknown_sheet_and_question(client):
    assert client.get("/sheets/NOPE").status_code == 404
    assert client.get("/sheets/S1/questions/Q9").status_code == 404
    register(client)
    assert client.get("/sheets/S1/questions/Q9/image").status_code == 404


def test_rescan_during_review_keeps_endpoints_live(client):
    """While a bad rescan is being rejected, taking questions/scoring/querying work."""
    register(client, marks={"Q1": 0, "Q2": 0, "Q3": 0})
    score_all(client, "S1", {"Q1": 80})
    client.post("/sheets/S1/rescans",
                files={"image": ("bad.png", b"garbage", "image/png")})
    assert client.get("/sheets/S1").status_code == 200
    cred = client.post("/sheets/S1/questions/Q2/credential").json()
    assert client.post("/sheets/S1/questions/Q2/score",
                       json={"score": 90, "credential": cred["credential"]}).status_code == 200


# ----------------------------------------------------------- anonymity masks
def _solid_png(fill: int, size=(200, 160)) -> bytes:
    """Whole-sheet image with one uniform grayscale value."""
    buf = io.BytesIO()
    Image.new("L", size, fill).save(buf, format="PNG")
    return buf.getvalue()


def _png_pixels(data: bytes):
    return Image.open(io.BytesIO(data)).convert("L")


def test_mask_blackens_crop_and_binds_credential_to_visible_pixels(client):
    # A grey sheet: anything black (0) in a returned crop must come from a mask.
    resp = client.post(
        "/sheets",
        data={"sheet_id": "M1", "boxes": json.dumps([
            {"qid": "Q1", "x": 10, "y": 10, "w": 80, "h": 60}])},
        files={"image": ("sheet.png", _solid_png(128), "image/png")},
    )
    assert resp.status_code == 201, resp.text
    rect = {"x": 20, "y": 20, "w": 30, "h": 20}  # sheet coords, inside Q1
    resp = client.put("/sheets/M1/masks", json={"masks": [rect]})
    assert resp.status_code == 200, resp.text
    assert resp.json()["masks"] == [rect]

    # GET crop: masked intersection is black, everything else keeps the value.
    crop = _png_pixels(client.get("/sheets/M1/questions/Q1/image").content)
    assert crop.size == (80, 60)
    assert crop.getpixel((0, 0)) == 128
    # crop-local intersection of the rect: x 10..39, y 10..29
    assert crop.getpixel((10, 10)) == 0
    assert crop.getpixel((39, 29)) == 0
    assert crop.getpixel((40, 29)) == 128
    assert crop.getpixel((10, 30)) == 128

    # Credential endpoint returns the same blackened crop and the stored
    # fingerprint equals the X-Fingerprint of the image endpoint.
    issued = client.post("/sheets/M1/questions/Q1/credential").json()
    assert issued["applied_masks"] == [rect]
    issued_crop = _png_pixels(base64_decoded(issued["crop_png_base64"]))
    assert issued_crop.getpixel((10, 10)) == 0
    header_fp = client.get("/sheets/M1/questions/Q1/image").headers["x-fingerprint"]
    assert issued["fingerprint"] == header_fp
    assert issued["crop_sha256"] == sha256_hex_png(issued["crop_png_base64"])


def test_rescan_inside_mask_keeps_score_and_credential(client):
    """Only pixels hidden by the mask change on rescan: no regrading."""
    sheet = _solid_png(128)
    client.post(
        "/sheets",
        data={"sheet_id": "M2", "boxes": json.dumps([
            {"qid": "Q1", "x": 10, "y": 10, "w": 80, "h": 60}])},
        files={"image": ("sheet.png", sheet, "image/png")},
    )
    rect = {"x": 20, "y": 20, "w": 30, "h": 20}
    client.put("/sheets/M2/masks", json={"masks": [rect]})
    cred = client.post("/sheets/M2/questions/Q1/credential").json()
    assert client.post("/sheets/M2/questions/Q1/score",
                       json={"score": 55, "credential": cred["credential"]}).status_code == 200

    # Rescan changes the exact region the mask covers (set it to 200 in the
    # raw image). Visible pixels stay identical, so the hash must not change.
    image = Image.open(io.BytesIO(sheet)).convert("L")
    for yy in range(rect["y"], rect["y"] + rect["h"]):
        for xx in range(rect["x"], rect["x"] + rect["w"]):
            image.putpixel((xx, yy), 200)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    resp = client.post("/sheets/M2/rescans",
                       files={"image": ("rescan.png", buf.getvalue(), "image/png")})
    assert resp.status_code == 200, resp.text
    assert resp.json()["changed_questions"] == []

    view = client.get("/sheets/M2").json()
    assert view["pending_questions"] == []
    assert view["questions"][0]["score"] == 55
    # The served crop still shows black over that region, no raw 200 leaks.
    crop = _png_pixels(client.get("/sheets/M2/questions/Q1/image").content)
    assert crop.getpixel((10, 10)) == 0
    verify = client.post("/credentials/verify",
                         json={"credential": cred["credential"]}).json()
    assert verify["fingerprint_matches_current"] is True
    assert verify["status"] == "used"


def test_rescan_of_visible_pixels_regrades_even_under_mask(client):
    """A change outside the masked region is still visible and must regrade."""
    client.post(
        "/sheets",
        data={"sheet_id": "M3", "boxes": json.dumps([
            {"qid": "Q1", "x": 10, "y": 10, "w": 80, "h": 60}])},
        files={"image": ("sheet.png", _solid_png(128), "image/png")},
    )
    client.put("/sheets/M3/masks", json={"masks": [{"x": 20, "y": 20, "w": 30, "h": 20}]})
    cred = client.post("/sheets/M3/questions/Q1/credential").json()
    client.post("/sheets/M3/questions/Q1/score",
                json={"score": 55, "credential": cred["credential"]})

    # Change a visible pixel (outside the mask): (12, 12) is inside Q1 but not
    # inside the mask rect (which starts at 20,20).
    image = Image.new("L", (200, 160), 128)
    image.putpixel((12, 12), 0)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    resp = client.post("/sheets/M3/rescans",
                       files={"image": ("rescan.png", buf.getvalue(), "image/png")})
    assert resp.json()["changed_questions"] == ["Q1"]
    view = client.get("/sheets/M3").json()
    assert view["pending_questions"] == ["Q1"]
    assert view["questions"][0]["score"] is None
    dead = client.post("/credentials/verify",
                       json={"credential": cred["credential"]}).json()
    assert dead["status"] == "revoked"


def test_moving_mask_changes_only_newly_visible_pixels(client):
    """Move a mask box: newly hidden pixels are irrelevant; newly revealed
    pixels drive the comparison."""
    # Sheet: grey 128 with a naturally black block (value 0) and a single
    # distinctive mark (value 10) that starts hidden.
    image = Image.new("L", (200, 160), 128)
    for yy in range(50, 90):
        for xx in range(50, 90):
            image.putpixel((xx, yy), 0)  # black block inside Q1
    image.putpixel((15, 15), 10)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    client.post(
        "/sheets",
        data={"sheet_id": "M4", "boxes": json.dumps([
            {"qid": "Q1", "x": 10, "y": 10, "w": 80, "h": 60}])},
        files={"image": ("sheet.png", buf.getvalue(), "image/png")},
    )
    # First mask hides the mark at (15,15).
    first = {"x": 12, "y": 12, "w": 10, "h": 10}
    client.put("/sheets/M4/masks", json={"masks": [first]})
    cred = client.post("/sheets/M4/questions/Q1/credential").json()
    assert client.post("/sheets/M4/questions/Q1/score",
                       json={"score": 9, "credential": cred["credential"]}).status_code == 200
    before_fp = client.get("/sheets/M4/questions/Q1").json()["fingerprint"]

    # Move the mask away: the mark at (15,15) becomes visible -> regrade.
    moved = {"x": 60, "y": 60, "w": 10, "h": 10}
    resp = client.put("/sheets/M4/masks", json={"masks": [moved]})
    assert resp.status_code == 200
    assert resp.json()["changed_questions"] == ["Q1"]
    view = client.get("/sheets/M4").json()
    assert view["masks"] == [moved]
    assert view["questions"][0]["score"] is None
    assert view["questions"][0]["fingerprint"] != before_fp
    # The revealed mark is now served in the crop (crop-local 5,5).
    crop = _png_pixels(client.get("/sheets/M4/questions/Q1/image").content)
    assert crop.getpixel((5, 5)) == 10

    # Now move the mask strictly inside the naturally black block: revealing
    # 0-valued pixels and blacking 0-valued pixels changes nothing visible.
    cred2 = client.post("/sheets/M4/questions/Q1/credential").json()
    client.post("/sheets/M4/questions/Q1/score",
                json={"score": 8, "credential": cred2["credential"]})
    fp_before_black_move = client.get("/sheets/M4/questions/Q1").json()["fingerprint"]
    resp = client.put("/sheets/M4/masks",
                      json={"masks": [{"x": 70, "y": 70, "w": 8, "h": 8}]})
    assert resp.json()["changed_questions"] == []
    view = client.get("/sheets/M4").json()
    assert view["questions"][0]["score"] == 8
    assert view["questions"][0]["fingerprint"] == fp_before_black_move


def test_empty_mask_list_clears_cover_and_regrades_revealed_question(client):
    image = Image.new("L", (200, 160), 128)
    image.putpixel((15, 15), 10)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    client.post(
        "/sheets",
        data={"sheet_id": "M5", "boxes": json.dumps([
            {"qid": "Q1", "x": 10, "y": 10, "w": 80, "h": 60}])},
        files={"image": ("sheet.png", buf.getvalue(), "image/png")},
    )
    client.put("/sheets/M5/masks",
               json={"masks": [{"x": 12, "y": 12, "w": 10, "h": 10}]})
    cred = client.post("/sheets/M5/questions/Q1/credential").json()
    client.post("/sheets/M5/questions/Q1/score",
                json={"score": 7, "credential": cred["credential"]})

    resp = client.put("/sheets/M5/masks", json={"masks": []})
    assert resp.status_code == 200
    assert resp.json()["masks"] == []
    assert resp.json()["changed_questions"] == ["Q1"]
    assert client.get("/sheets/M5/masks").json()["masks"] == []
    crop = _png_pixels(client.get("/sheets/M5/questions/Q1/image").content)
    assert crop.getpixel((5, 5)) == 10  # nothing blacked out anymore
    assert min(crop.getpixel((x, y)) for x in range(80) for y in range(60)) == 10


def test_out_of_bounds_mask_keeps_previous_list_and_scores(client):
    client.post(
        "/sheets",
        data={"sheet_id": "M6", "boxes": json.dumps([
            {"qid": "Q1", "x": 10, "y": 10, "w": 80, "h": 60}])},
        files={"image": ("sheet.png", _solid_png(128), "image/png")},
    )
    good = {"x": 20, "y": 20, "w": 10, "h": 10}
    client.put("/sheets/M6/masks", json={"masks": [good]})
    cred = client.post("/sheets/M6/questions/Q1/credential").json()
    client.post("/sheets/M6/questions/Q1/score",
                json={"score": 66, "credential": cred["credential"]})

    # Pydantic-level negative/zero and store-level out-of-bounds are both 422.
    bad1 = client.put("/sheets/M6/masks",
                      json={"masks": [{"x": 190, "y": 10, "w": 30, "h": 10}]})
    assert bad1.status_code == 422
    bad2 = client.put("/sheets/M6/masks",
                      json={"masks": [{"x": 0, "y": 0, "w": 0, "h": 10}]})
    assert bad2.status_code == 422
    bad3 = client.put("/sheets/M6/masks", json={"masks": [{"x": -1, "y": 0, "w": 5, "h": 5}]})
    assert bad3.status_code == 422

    view = client.get("/sheets/M6").json()
    assert view["masks"] == [good]
    assert view["questions"][0]["score"] == 66
    # The same guard applies to a combined rescan request.
    resp = client.post(
        "/sheets/M6/rescans",
        data={"masks": json.dumps([{"x": 0, "y": 0, "w": 9999, "h": 9999}])},
        files={"image": ("r.png", _solid_png(128), "image/png")},
    )
    assert resp.status_code == 422
    assert client.get("/sheets/M6/masks").json()["masks"] == [good]
    assert client.get("/sheets/M6").json()["questions"][0]["score"] == 66


def test_combined_rescan_and_mask_uses_pre_change_baseline(client):
    """Rescan + mask replacement in one request: baseline is the image and
    list immediately before both take effect."""
    # Original: grey 128, with rect A initially holding value 40 (but hidden
    # by the old mask) and a naturally black block around rect B.
    original = Image.new("L", (200, 160), 128)
    rect_a = {"x": 20, "y": 20, "w": 20, "h": 20}
    for yy in range(rect_a["y"], rect_a["y"] + rect_a["h"]):
        for xx in range(rect_a["x"], rect_a["x"] + rect_a["w"]):
            original.putpixel((xx, yy), 40)
    for yy in range(55, 75):
        for xx in range(55, 75):
            original.putpixel((xx, yy), 0)
    obuf = io.BytesIO()
    original.save(obuf, format="PNG")
    client.post(
        "/sheets",
        data={"sheet_id": "M7", "boxes": json.dumps([
            {"qid": "Q1", "x": 10, "y": 10, "w": 80, "h": 60}])},
        files={"image": ("sheet.png", obuf.getvalue(), "image/png")},
    )
    client.put("/sheets/M7/masks", json={"masks": [rect_a]})
    cred = client.post("/sheets/M7/questions/Q1/credential").json()
    client.post("/sheets/M7/questions/Q1/score",
                json={"score": 77, "credential": cred["credential"]})
    baseline_fp = client.get("/sheets/M7/questions/Q1").json()["fingerprint"]

    # New image rewrites only the old-mask region: 40 -> black (0). The old
    # mask hid those pixels, so the grader never saw the 40; after moving the
    # cover onto rect B (naturally black in both images), the revealed pixels
    # are black in both views. Visible pixels are therefore unchanged even
    # though raw pixels and the mask list both changed at once.
    new_image = original.copy()
    for yy in range(rect_a["y"], rect_a["y"] + rect_a["h"]):
        for xx in range(rect_a["x"], rect_a["x"] + rect_a["w"]):
            new_image.putpixel((xx, yy), 0)
    buf = io.BytesIO()
    new_image.save(buf, format="PNG")
    rect_b = {"x": 60, "y": 60, "w": 15, "h": 15}
    resp = client.post(
        "/sheets/M7/rescans",
        data={"masks": json.dumps([rect_b])},
        files={"image": ("r.png", buf.getvalue(), "image/png")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["mask_replaced"] is True
    assert body["changed_questions"] == []
    assert body["effective_masks"] == [rect_b]
    view = client.get("/sheets/M7").json()
    assert view["masks"] == [rect_b]
    assert view["questions"][0]["score"] == 77
    assert view["questions"][0]["fingerprint"] == baseline_fp
    # The new list is what every crop now renders under; rect B is black and
    # the old rect A area shows the new raw black, not the former value 40.
    crop = _png_pixels(client.get("/sheets/M7/questions/Q1/image").content)
    assert crop.getpixel((50, 50)) == 0  # rect B -> crop local (50,50)
    assert crop.getpixel((10, 10)) == 0  # old rect A corner -> crop local
    events = client.get("/sheets/M7/mask-events").json()
    assert events[-1]["reason"] == "rescan"
    assert events[-1]["previous_masks"] == [rect_a]
    assert events[-1]["masks"] == [rect_b]


def test_combined_rescan_visible_change_regrades_and_commits_mask(client):
    client.post(
        "/sheets",
        data={"sheet_id": "M8", "boxes": json.dumps([
            {"qid": "Q1", "x": 10, "y": 10, "w": 80, "h": 60}])},
        files={"image": ("sheet.png", _solid_png(128), "image/png")},
    )
    cred = client.post("/sheets/M8/questions/Q1/credential").json()
    client.post("/sheets/M8/questions/Q1/score",
                json={"score": 50, "credential": cred["credential"]})
    new_image = Image.new("L", (200, 160), 128)
    new_image.putpixel((12, 12), 0)  # visible change
    buf = io.BytesIO()
    new_image.save(buf, format="PNG")
    rect = {"x": 30, "y": 30, "w": 10, "h": 10}
    resp = client.post(
        "/sheets/M8/rescans",
        data={"masks": json.dumps([rect])},
        files={"image": ("r.png", buf.getvalue(), "image/png")},
    )
    body = resp.json()
    assert body["changed_questions"] == ["Q1"]
    view = client.get("/sheets/M8").json()
    assert view["masks"] == [rect]
    assert view["questions"][0]["score"] is None


def test_mask_save_failure_keeps_old_list_and_grading_state(tmp_path):
    """A persistence failure inside the mask transaction rolls everything back:
    previous list, fingerprints, scores and credentials stay untouched."""
    db = tmp_path / "fail.db"
    store = main_module.Store(str(db))
    image = Image.new("L", (200, 160), 128)
    box = {"qid": "Q1", "x": 10, "y": 10, "w": 80, "h": 60}
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    png = buf.getvalue()
    store.create_sheet("M9", png, 200, 160, [box],
                       {"Q1": main_module.images.crop_fingerprint(image, box, [])})
    good = [{"x": 20, "y": 20, "w": 10, "h": 10}]
    store.replace_masks("M9", good)
    issued = store.issue_credential("M9", "Q1")
    store.record_score("M9", "Q1", 44, issued["credential"])

    class FailingStore(main_module.Store):
        def _write_masks(self, conn, sheet_id, rects, ts):
            raise sqlite3.OperationalError("simulated disk I/O error")

    failing = FailingStore(str(db))
    with pytest.raises(sqlite3.OperationalError):
        failing.replace_masks("M9", [{"x": 50, "y": 50, "w": 5, "h": 5}])

    # Reopen with a healthy store: nothing from the failed transaction survived.
    healthy = main_module.Store(str(db))
    assert healthy.get_masks("M9")["masks"] == good
    view = healthy.sheet_view("M9")
    assert view["questions"][0]["score"] == 44
    # Only the earlier successful replacement event exists; the failed one
    # rolled back together with its mask write and fingerprint updates.
    events = healthy.mask_events("M9")
    assert len(events) == 1
    assert events[0]["masks"] == good
    verify = healthy.verify_credential(issued["credential"])
    assert verify["signature_valid"] is True
    assert verify["status"] == "used"


def test_crop_always_uses_latest_mask_no_stale_leak(client):
    """After a new mask takes effect, crop requests render under that list."""
    image = Image.new("L", (200, 160), 128)
    image.putpixel((15, 15), 10)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    client.post(
        "/sheets",
        data={"sheet_id": "MA", "boxes": json.dumps([
            {"qid": "Q1", "x": 10, "y": 10, "w": 80, "h": 60}])},
        files={"image": ("sheet.png", buf.getvalue(), "image/png")},
    )
    # No mask yet: the mark is visible. Issue a credential on that view.
    crop = _png_pixels(client.get("/sheets/MA/questions/Q1/image").content)
    assert crop.getpixel((5, 5)) == 10
    stale_cred = client.post("/sheets/MA/questions/Q1/credential").json()["credential"]
    # Apply a mask covering the mark; every subsequent request blacks it out.
    client.put("/sheets/MA/masks", json={"masks": [{"x": 12, "y": 12, "w": 10, "h": 10}]})
    crop = _png_pixels(client.get("/sheets/MA/questions/Q1/image").content)
    assert crop.getpixel((5, 5)) == 0
    issued = client.post("/sheets/MA/questions/Q1/credential").json()
    assert _png_pixels(base64_decoded(issued["crop_png_base64"])).getpixel((5, 5)) == 0
    # The credential issued before the mask is revoked by the replacement.
    dead = client.post("/credentials/verify",
                       json={"credential": stale_cred}).json()
    assert dead["status"] == "revoked"
    assert dead["usable_for_grading"] is False
    assert client.post("/sheets/MA/questions/Q1/score",
                       json={"score": 3, "credential": stale_cred}).status_code == 403


def test_store_rejects_malformed_mask_shapes(tmp_path):
    """The store-level guard rejects booleans, wrong types and oversize lists
    even if a caller bypasses the HTTP/Pydantic layer."""
    db = tmp_path / "shapes.db"
    store = main_module.Store(str(db))
    image = Image.new("L", (50, 50), 128)
    box = {"qid": "Q1", "x": 0, "y": 0, "w": 50, "h": 50}
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    store.create_sheet("S", buf.getvalue(), 50, 50, [box],
                       {"Q1": main_module.images.crop_fingerprint(image, box, [])})
    import app.store as store_mod
    for bad in (
        "not-a-list",
        [{"x": True, "y": 0, "w": 5, "h": 5}],
        [{"x": 0, "y": 0, "w": 50, "h": 51}],
        [{"x": -1, "y": 0, "w": 5, "h": 5}],
        [{"x": 0, "y": 0, "w": 0, "h": 5}],
        [{"x": [], "y": 0, "w": 5, "h": 5}],
    ):
        with pytest.raises(store_mod.ValidationError):
            store.replace_masks("S", bad)
    # The empty list and a normal integer list are accepted and normalised.
    assert store.replace_masks("S", [])["masks"] == []
    out = store.replace_masks("S", [{"x": 0, "y": 0, "w": 50, "h": 50}])
    assert out["masks"] == [{"x": 0, "y": 0, "w": 50, "h": 50}]
    assert all(isinstance(v, int) for v in out["masks"][0].values())


# --------------------------------------------------------------------- helpers
def base64_decoded(text: str) -> bytes:
    return base64.b64decode(text)


def sha256_hex_png(text: str) -> str:
    return hashlib.sha256(base64.b64decode(text)).hexdigest()
