# WG-RL-13: 모든 단일 파일을 작은 예산으로 끝까지 실행 (출력은 파일로 리디렉션 → 영문 Windows의 cp1252 출력도 함께 점검)
"""python tools/smoke_all.py [작업 폴더] [--repo WG-RL-01] [--timeout 300]
마지막 줄 SMOKE_END ok=<True|False>. 결과는 임시 폴더에 쓰고 지운다."""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def smoke_args(src: str):
    if "def run_episodes(policy" in src:       # BC·DAgger: 예산 = epoch / 반복 수
        return ["--steps", "3"]
    if "class WorldModel" in src:              # MPC: prefill(최대 5000)을 넘겨 계획 episode까지
        return ["--steps", "6000"]
    if "--steps" in src:                       # 딥 RL: warm-up(2000)을 넘겨 갱신까지 실행
        return ["--steps", "2600"]
    if "q_star" in src:
        return ["--budget", "50"]
    if "L_max" in src:
        return ["--budget", "4"]
    if "reference_v" in src or "rec = Recorder" in src:
        return ["--budget", "60"]
    return []                                  # DP: 수렴까지


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ws", nargs="?", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--repo", default="WG-RL-")
    ap.add_argument("--timeout", type=int, default=300)
    a = ap.parse_args()
    ws = Path(a.ws)
    files = sorted(p for p in ws.glob(f"{a.repo}*/*/*.py") if "WG-RL-13" not in p.parts[-3])
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}   # 기본 콘솔 인코딩 그대로
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            src = f.read_text(encoding="utf-8")
            cmd = [sys.executable, str(f), "--seed", "1", "--out", tmp] + smoke_args(src)
            t0 = time.time()
            log = Path(tmp) / "log.txt"
            with open(log, "w", encoding="utf-8", errors="replace") as out:
                try:
                    rc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, timeout=a.timeout).returncode
                except subprocess.TimeoutExpired:
                    rc = "timeout"
            tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] or [""]
            ok = rc == 0 and "RL_RUN_END status=ok" in tail[0]
            bad += 0 if ok else 1
            print(f"[{'OK ' if ok else 'FAIL'}] {f.relative_to(ws)}  rc={rc}  {time.time() - t0:5.1f}s  {'' if ok else tail[0][:120]}", flush=True)
    print(f"SMOKE_END ok={bad == 0} files={len(files)} failed={bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
