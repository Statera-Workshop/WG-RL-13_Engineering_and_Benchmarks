# rl04: 결과 표 (runs/<이름>/seed*/summary.json → 이름별 집계)
"""python tools/summarize.py [--runs runs] [--filter dqn] [--seeds 10-14]
출력: 화면 표 + runs/_tables/summary.csv, summary.md
보고 원칙: 보고용 시드(기본 10~14)만 집계할 때는 --seeds 10-14."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def parse_seeds(text):
    if not text:
        return None
    out = set()
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out |= set(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out


def fmt(x, nd=1):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--filter", default="")
    ap.add_argument("--seeds", default="")
    a = ap.parse_args()
    seeds = parse_seeds(a.seeds)
    groups: dict = {}
    for p in sorted(Path(a.runs).glob("*/seed*/summary.json")):
        if p.parts[-3].startswith("_") or a.filter not in p.parts[-3]:
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        if seeds is not None and s["seed"] not in seeds:
            continue
        groups.setdefault(s["name"], []).append(s)
    rows = []
    for name, ss in groups.items():
        solved_eps = [s["solved_episode"] for s in ss if s["solved"]]
        finals = [s["final_mean"] for s in ss if s["final_mean"] is not None]
        rows.append({
            "name": name, "algo": ss[0].get("algo", name), "env": ss[0]["env"],
            "seeds": ",".join(str(s["seed"]) for s in sorted(ss, key=lambda x: x["seed"])),
            "solved": f"{len(solved_eps)}/{len(ss)}",
            "solved_ep_mean": float(np.mean(solved_eps)) if solved_eps else None,
            "solved_ep_min": min(solved_eps) if solved_eps else None,
            "solved_ep_max": max(solved_eps) if solved_eps else None,
            "final_mean": float(np.mean(finals)) if finals else None,
            "final_min": min(finals) if finals else None,
            "final_max": max(finals) if finals else None,
            "first_success_step_mean": float(np.mean([s["first_success_step"] for s in ss
                                                      if s["first_success_step"] is not None]))
            if any(s["first_success_step"] is not None for s in ss) else None,
            "wall_min_mean": float(np.mean([s["wall_sec"] for s in ss])) / 60,
        })
    if not rows:
        print("집계할 summary.json이 없습니다")
        return 1
    out = Path(a.runs) / "_tables"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    head = ("| 이름 | 환경 | 시드 | 판정 통과 | 통과 episode 평균 [범위] | 최종 100ep 평균 [범위] "
            "| 첫 성공 step | 시간(분) |\n|---|---|---|---|---|---|---|---|")
    lines = [head]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['env']} | {r['seeds']} | {r['solved']} | "
            f"{fmt(r['solved_ep_mean'], 0)} [{fmt(r['solved_ep_min'], 0)}, {fmt(r['solved_ep_max'], 0)}] | "
            f"{fmt(r['final_mean'])} [{fmt(r['final_min'])}, {fmt(r['final_max'])}] | "
            f"{fmt(r['first_success_step_mean'], 0)} | {fmt(r['wall_min_mean'])} |")
    md = "\n".join(lines)
    (out / "summary.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
