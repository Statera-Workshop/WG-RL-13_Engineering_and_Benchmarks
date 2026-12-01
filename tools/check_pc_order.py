# WG-RL-13: 단일 파일 점검 — [PC] 주석이 의사코드 줄과 글자까지 같고, train() 안에서 의사코드 순서대로인지.
"""python tools/check_pc_order.py [작업 폴더]   → 마지막 줄 PC_CHECK_END ok=<True|False>
fD 계열처럼 update_step()을 episode 반복 앞에 정의한 파일은 그 함수 블록을 따로 검사한다."""
import re
import sys
from pathlib import Path

WS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]


def check(path):
    src = path.read_text(encoding="utf-8")
    head = src.split('"""', 2)[1]
    pc = [l.strip().replace("   ◀", "") for l in head.split("Pseudocode", 1)[1].splitlines()[1:] if l.strip()]
    body = src[src.index("def train("):]
    blocks = [body]
    if "def update_step" in body:
        a = body.index("def update_step")
        ends = [body.find(m, a) for m in ("@torch.no_grad()", "# [PC] for k = 1, pretrain_steps")]
        b = min(e for e in ends if e > 0)
        blocks = [body[:a] + body[b:], body[a:b]]
    problems = []
    for blk in blocks:
        idx = []
        for t in re.findall(r"# \[PC\] (.+)", blk):
            if t.strip() not in pc:
                problems.append(f"not in pseudocode: {t.strip()[:60]}")
            else:
                idx.append(pc.index(t.strip()))
        problems += [f"order: {pc[idx[i]][:40]} -> {pc[idx[i + 1]][:40]}" for i in range(len(idx) - 1) if idx[i + 1] < idx[i]]
    return problems


bad = 0
files = sorted(p for p in WS.glob("WG-RL-*/*/*.py") if not p.parts[-3].startswith("WG-RL-13"))
for f in files:
    probs = check(f)
    if probs:
        bad += 1
        print(f"[FAIL] {f.relative_to(WS)}: {probs[:3]}")
print(f"PC_CHECK_END ok={bad == 0} files={len(files)} failed={bad}")
sys.exit(0 if bad == 0 else 1)
