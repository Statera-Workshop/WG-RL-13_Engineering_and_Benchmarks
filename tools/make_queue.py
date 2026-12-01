# WG-RL-13: 저장소의 단일 파일 전체를 큐 파일로 (tools/rl_queue.py run 으로 실행)
"""python tools/make_queue.py <저장소 폴더> --seeds 0-2 [--game FrozenLake] [--out queues/<저장소>_s0-2.txt]
줄 형식: 이름 | python <파일> --seed k --out <저장소>/runs"""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--game", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    files = sorted(p for p in repo.glob(f"{a.game or '*'}/*.py"))
    lines = [f"# {repo.name} seeds {a.seeds}  ({len(files)} files)"]
    for f in files:
        for s in range(lo, hi + 1):
            name = f"{f.parent.name}_{f.stem}_s{s}"
            lines.append(f'{name} | python "{f}" --seed {s} --out "{repo / "runs"}"')
    lines.append("end")
    out = Path(a.out) if a.out else Path(__file__).resolve().parents[1] / "queues" / f"{repo.name}_s{a.seeds}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"QUEUE {out}  jobs={len(lines) - 2}")


if __name__ == "__main__":
    main()
