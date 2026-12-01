# WG-RL-13: GitHub에 올리기 전 저장소 점검
"""python tools/release_check.py <저장소 ID, 예: WG-RL-01> [--level smoke|report]
점검: (1) 의사코드 순서 (2) smoke 실행 (3) README를 엑셀에서 다시 만들어 최신인지 (4) .gitignore·LICENSE
     (5) 올리면 안 되는 파일(runs/, *.pt, 50 MB 이상) (6) --level report면 results/summary.csv(시드 10~14) 존재
마지막 줄 RELEASE_CHECK ok=<True|False>"""
import argparse
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
WS = TOOLS.parents[1]


def run(cmd):
    p = subprocess.run([sys.executable] + cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    last = (p.stdout.strip().splitlines() or [""])[-1]
    return p.returncode == 0 and "ok=True" in last, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id")
    ap.add_argument("--level", default="smoke", choices=["smoke", "report"])
    a = ap.parse_args()
    repo = next(WS.glob(f"{a.repo_id}_*"))
    results = []
    ok, msg = run([str(TOOLS / "check_pc_order.py"), str(WS)])
    results.append(("pseudocode order", ok, msg))
    ok, msg = run([str(TOOLS / "smoke_all.py"), str(WS), "--repo", a.repo_id])
    results.append(("smoke run", ok, msg))
    before = (repo / "README.md").read_text(encoding="utf-8") if (repo / "README.md").exists() else ""
    subprocess.run([sys.executable, str(TOOLS / "make_repo_readme.py"), str(WS), "--repo", a.repo_id], capture_output=True)
    after = (repo / "README.md").read_text(encoding="utf-8")
    results.append(("README regenerated from Excel", True, "changed (commit it)" if before != after else "up to date"))
    for f in (".gitignore", "LICENSE"):
        results.append((f, (repo / f).exists(), "present" if (repo / f).exists() else "MISSING"))
    big = [p for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts and "runs" not in p.parts
           and (p.suffix in (".pt", ".npy") or p.stat().st_size > 50 * 2**20)]
    results.append(("no weights / large files outside runs/", not big, ", ".join(str(b.relative_to(repo)) for b in big[:5]) or "clean"))
    if a.level == "report":
        f = repo / "results" / "summary.csv"
        results.append(("results/summary.csv (seeds 10-14)", f.exists(), "present" if f.exists() else "MISSING: run tools/collect_results.py"))
    for name, ok, msg in results:
        print(f"[{'OK ' if ok else 'FAIL'}] {name}: {msg}")
    allok = all(ok for _, ok, _ in results)
    print(f"RELEASE_CHECK ok={allok} repo={repo.name} level={a.level}")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
