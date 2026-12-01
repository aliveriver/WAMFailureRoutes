"""Static local previews selected by fixed hashes before inspecting labels."""
import html
import json
from pathlib import Path

from controlled_common import atomic_bytes, digest, dump, now, read, rows


def export(context):
    import h5py
    import numpy as np
    from PIL import Image, ImageDraw
    root = context["root"]
    states = rows(root / "manifests/states.jsonl")
    candidate_map = {r["candidate_id"]: r for r in rows(root / "manifests/candidates.jsonl")}
    seed = context["execution"]["preview_seed"]
    selected = sorted(states, key=lambda row: digest([seed, row["state_id"]]))[:12]
    dump(root / "previews/selection.json", {"time": now(), "seed": seed, "requested": 12,
         "actual": len(selected), "rule": "smallest SHA256(seed,state_id), no outcome replacement",
         "state_ids": [s["state_id"] for s in selected]})
    sections = []
    for state in selected:
        sid = state["state_id"]
        directory = root / "previews" / sid
        directory.mkdir(exist_ok=True)
        frames = []
        records = []
        for cid in state["candidate_ids"]:
            row = candidate_map[cid]
            with h5py.File(row["data_file"], "r") as handle:
                primary = handle["truth/primary_image"][:17]
                wrist = handle["truth/wrist_image"][:17]
                frames.append(np.concatenate([primary, wrist], axis=1))
                records.append({"candidate_id": cid, "slot": row["candidate_slot"],
                                "terminal_success": row["terminal_success"], "raw_file": row["data_file"],
                                "action_l2": float(np.linalg.norm(handle["actions/executed_actions"][:]))})
        for t in (0, 8, 16):
            Image.fromarray(np.concatenate([f[t] for f in frames], axis=1)).save(directory / f"t{t}.png")
        import imageio.v2 as imageio
        with imageio.get_writer(str(directory / "four_branches.mp4"), fps=20, codec="libx264", quality=7) as writer:
            for t in range(17):
                writer.append_data(np.concatenate([f[t] for f in frames], axis=1))
        dump(directory / "index.json", {"state": state, "candidates": records})
        sections.append(f'<section><h2>{html.escape(sid)}</h2><p>{html.escape(state["task"])} · {state["split"]}</p>'
                        f'<video controls src="{sid}/four_branches.mp4"></video>'
                        f'<p>t / t+8 / t+16</p>' + ''.join(f'<img src="{sid}/t{t}.png">' for t in (0, 8, 16)) +
                        '<pre>' + html.escape(json.dumps(records, ensure_ascii=False, indent=2)) + '</pre></section>')
    page = '<!doctype html><meta charset="utf-8"><title>受控分支采集预览</title><style>body{font:16px system-ui;max-width:1400px;margin:auto}img,video{max-width:100%}pre{white-space:pre-wrap}</style><h1>受控分支采集预览</h1>'
    page += f'<p>固定种子 {seed}，已提交完整状态 {len(states)}，展示 {len(selected)}/12。</p>'
    if not selected:
        page += '<p>当前没有已提交完整四候选状态。恢复验证或失败尝试保留在 qa 与 tmp，不能计入正式预览。</p>'
    page += ''.join(sections)
    atomic_bytes(root / "previews/index.html", page.encode())
