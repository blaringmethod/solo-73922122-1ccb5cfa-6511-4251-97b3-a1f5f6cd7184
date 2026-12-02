#!/usr/bin/env python3
"""Live demo against a running service (default http://127.0.0.1:8000).

Run:  python3 scripts/demo.py [base_url]
Requires: httpx, pillow (see requirements-dev.txt)
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time

import httpx
from PIL import Image

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
BOXES = {"Q1": (10, 10, 90, 60), "Q2": (110, 10, 90, 60), "Q3": (10, 90, 90, 60)}
SIZE = (210, 160)
ORIGINAL_MARKS = {"Q1": 0, "Q3": 0}  # Q2 原卷空白；补扫后 Q2 才有笔画


def sheet_png(marks: dict[str, int], size: tuple[int, int] = SIZE) -> bytes:
    image = Image.new("L", size, 255)
    for qid, (x, y, w, h) in BOXES.items():
        if qid in marks:
            for yy in range(y + 2, y + h - 2):
                for xx in range(x + 2, x + w - 2):
                    image.putpixel((xx, yy), marks[qid])
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def show(client: httpx.Client, sheet: str) -> None:
    view = client.get(f"/sheets/{sheet}").json()
    rows = [
        f"  {q['qid']}: {q['status']:>7} score={q['score']} fp={q['fingerprint'][:8]}"
        for q in view["questions"]
    ]
    print("  遮盖:", view["masks"])
    print("  待评:", view["pending_questions"], "| 总分:", view["total_score"])
    print("\n".join(rows))


def register(client: httpx.Client, sheet: str) -> None:
    boxes = [{"qid": q, "x": b[0], "y": b[1], "w": b[2], "h": b[3]} for q, b in BOXES.items()]
    resp = client.post(
        "/sheets",
        data={"sheet_id": sheet, "boxes": json.dumps(boxes)},
        files={"image": ("sheet.png", sheet_png(ORIGINAL_MARKS), "image/png")},
    )
    resp.raise_for_status()
    print(f"[登记] {sheet}: {resp.json()['total_questions']} 题，全部待评")


def grade(client: httpx.Client, sheet: str, qid: str, score: float) -> str:
    cred = client.post(f"/sheets/{sheet}/questions/{qid}/credential").json()
    resp = client.post(
        f"/sheets/{sheet}/questions/{qid}/score",
        json={"score": score, "credential": cred["credential"]},
    )
    resp.raise_for_status()
    print(f"[录分] {qid}={score} 凭据={cred['credential'][:28]}…")
    return cred["credential"]


def demo_rescan_flow(client: httpx.Client) -> None:
    sheet = f"DEMO-{int(time.time())}"

    print("== 1. 登记答卷，填三题答题框 ==")
    register(client, sheet)
    print("\n== 2. 逐题领取凭据并录分 ==")
    for qid, value in (("Q1", 80), ("Q2", 90), ("Q3", 70)):
        grade(client, sheet, qid, value)
    print("[查卷] 三题已评，总分 =", client.get(f"/sheets/{sheet}").json()["total_score"])

    print("\n== 3. 补扫：只改 Q2 的作答像素 ==")
    resp = client.post(
        f"/sheets/{sheet}/rescans",
        files={"image": ("rescan.png", sheet_png({"Q1": 0, "Q2": 30, "Q3": 0}), "image/png")},
    )
    resp.raise_for_status()
    print("[补扫] 变化题:", resp.json()["changed_questions"])
    show(client, sheet)

    print("\n== 4. 重新领取 Q2 凭据并录分 ==")
    grade(client, sheet, "Q2", 60)
    print("[查卷] 总分 =", client.get(f"/sheets/{sheet}").json()["total_score"])

    print("\n== 5. 换回原图补扫：Q2 再次失效，Q1/Q3 照用 ==")
    resp = client.post(
        f"/sheets/{sheet}/rescans",
        files={"image": ("revert.png", sheet_png(ORIGINAL_MARKS), "image/png")},
    )
    resp.raise_for_status()
    print("[补扫] 变化题:", resp.json()["changed_questions"])
    show(client, sheet)

    print("\n== 6. 坏图退回：尺寸不符的补扫不改动原卷 ==")
    bad = client.post(
        f"/sheets/{sheet}/rescans",
        files={"image": ("bad.png", sheet_png(ORIGINAL_MARKS, size=(SIZE[0] + 1, SIZE[1])), "image/png")},
    )
    print("[坏图] HTTP", bad.status_code, bad.json()["detail"])
    print("[查卷] 待评与分数保持:", client.get(f"/sheets/{sheet}").json()["pending_questions"])


def demo_mask_flow(client: httpx.Client) -> None:
    """匿名阅卷：遮盖涂黑、遮盖内补扫不动分、移动遮盖框按可见像素重评。"""
    sheet = f"MASK-{int(time.time())}"
    print("\n\n########## 匿名阅卷遮盖流程 ##########")
    print("== M1. 登记一张灰底（128）单题卷 ==")
    image = Image.new("L", SIZE, 128)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    box = {"qid": "Q1", "x": 10, "y": 10, "w": 90, "h": 60}
    resp = client.post(
        "/sheets",
        data={"sheet_id": sheet, "boxes": json.dumps([box])},
        files={"image": ("sheet.png", buf.getvalue(), "image/png")},
    )
    resp.raise_for_status()

    print("== M2. 提交遮盖矩形（卷坐标 30,30,40x30，落在 Q1 框内）并录分 ==")
    rect = {"x": 30, "y": 30, "w": 40, "h": 30}
    resp = client.put(f"/sheets/{sheet}/masks", json={"masks": [rect]})
    resp.raise_for_status()
    issued = client.post(f"/sheets/{sheet}/questions/Q1/credential").json()
    crop = Image.open(io.BytesIO(base64.b64decode(issued["crop_png_base64"])))
    print("  遮盖交点（裁图局部 20,20）像素 =", crop.getpixel((20, 20)),
          "| 未遮盖点（0,0）像素 =", crop.getpixel((0, 0)))
    client.post(
        f"/sheets/{sheet}/questions/Q1/score",
        json={"score": 88, "credential": issued["credential"]},
    ).raise_for_status()
    print("  已录分 88；指纹 =", issued["fingerprint"][:12])

    print("== M3. 遮盖内补扫：只改遮盖区原始像素（128 -> 200） ==")
    new_image = Image.new("L", SIZE, 128)
    for yy in range(rect["y"], rect["y"] + rect["h"]):
        for xx in range(rect["x"], rect["x"] + rect["w"]):
            new_image.putpixel((xx, yy), 200)
    buf = io.BytesIO()
    new_image.save(buf, format="PNG")
    resp = client.post(
        f"/sheets/{sheet}/rescans",
        files={"image": ("rescan.png", buf.getvalue(), "image/png")},
    )
    resp.raise_for_status()
    body = resp.json()
    print("  变化题 =", body["changed_questions"], "（期望 []，阅卷人可见像素未变）")
    view = client.get(f"/sheets/{sheet}").json()
    print("  Q1 分数保持 =", view["questions"][0]["score"],
          "| 状态 =", view["questions"][0]["status"])
    crop = Image.open(io.BytesIO(
        client.get(f"/sheets/{sheet}/questions/Q1/image").content))
    print("  取图复核：遮盖点 =", crop.getpixel((20, 20)),
          "（仍为黑色 0，原始 200 未泄露）")

    print("== M4. 移动遮盖框：露出原来被遮住的 200 区域，可见像素变化 -> 重评 ==")
    moved = {"x": 70, "y": 40, "w": 20, "h": 20}
    resp = client.put(f"/sheets/{sheet}/masks", json={"masks": [moved]})
    resp.raise_for_status()
    print("  变化题 =", resp.json()["changed_questions"], "（期望 ['Q1']）")
    view = client.get(f"/sheets/{sheet}").json()
    print("  Q1 分数 =", view["questions"][0]["score"],
          "| 待评 =", view["pending_questions"])
    old_cred = client.post(
        "/credentials/verify", json={"credential": issued["credential"]}
    ).json()
    print("  旧凭据状态 =", old_cred["status"],
          "| 可录分 =", old_cred["usable_for_grading"])

    print("== M5. 空清单清除遮盖，全部原始像素重新可见 ==")
    resp = client.put(f"/sheets/{sheet}/masks", json={"masks": []})
    resp.raise_for_status()
    print("  当前遮盖 =", resp.json()["masks"],
          "| 变化题 =", resp.json()["changed_questions"])
    crop = Image.open(io.BytesIO(
        client.get(f"/sheets/{sheet}/questions/Q1/image").content))
    print("  原遮盖点（裁图局部 20,20）像素 =", crop.getpixel((20, 20)), "（期望 200）")

    print("== M6. 越界清单被拒，沿用原清单与评分状态 ==")
    bad = client.put(
        f"/sheets/{sheet}/masks",
        json={"masks": [{"x": 200, "y": 0, "w": 50, "h": 50}]},
    )
    print("  HTTP", bad.status_code, bad.json()["detail"])
    print("  遮盖清单仍为 =", client.get(f"/sheets/{sheet}/masks").json()["masks"])

    print("== M7. 补扫与改遮盖一次办结（masks 表单随补扫提交） ==")
    another = {"x": 15, "y": 15, "w": 10, "h": 10}
    buf = io.BytesIO()
    new_image.save(buf, format="PNG")
    resp = client.post(
        f"/sheets/{sheet}/rescans",
        data={"masks": json.dumps([another])},
        files={"image": ("combo.png", buf.getvalue(), "image/png")},
    )
    resp.raise_for_status()
    print("  一次办结：mask_replaced =", resp.json()["mask_replaced"],
          "| 生效遮盖 =", resp.json()["effective_masks"])
    print("  清单变更记录条数 =",
          len(client.get(f"/sheets/{sheet}/mask-events").json()))


def main() -> None:
    client = httpx.Client(base_url=BASE, timeout=30)
    demo_rescan_flow(client)
    demo_mask_flow(client)
    print("\n演示完成。接口文档见", BASE + "/docs")


if __name__ == "__main__":
    main()
