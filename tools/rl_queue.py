# WG-RL-13: 무인 실행 큐 (Windows·Linux 공통, tmux 불필요)
"""큐 파일 한 줄 = 작업 하나:   이름 | 명령
   '#'로 시작하면 주석, 'end' 한 줄이 있으면 그 위의 작업이 모두 끝난 뒤 큐 종료.
   큐 파일은 실행 중에도 고칠 수 있다(매 주기 다시 읽음).

명령:
  python tools/rl_queue.py run    --queue queues/q.txt [--slots 3]
  python tools/rl_queue.py add    --queue queues/q.txt --config configs/x.yaml --seeds 10-14 [--set k=v ...]
  python tools/rl_queue.py status --queue queues/q.txt
  python tools/rl_queue.py stop   --queue queues/q.txt      (지금 도는 작업 뒤 멈춤)

상태 파일(큐 파일 옆 <큐이름>_state/):
  <이름>.done / <이름>.fail  완료 표시 (done이 있으면 다시 돌리지 않음 → 다시 돌릴 땐 이름을 바꾼다)
  <이름>.log                 작업 출력
  queue.log                  START / END / QUEUE_END 줄 (기다림은 이 줄로 판단)
  queue.stop                 있으면 새 작업을 시작하지 않고 QUEUE_END stopped
교훈 반영: 프로세스 이름이 아니라 로그 종료 줄로 판단, 끝난 단계 건너뛰기, 정지 파일."""
from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IS_WIN = os.name == "nt"
POLL_SEC = 2


def state_dir(queue: Path) -> Path:
    d = queue.parent / f"{queue.stem}_state"
    d.mkdir(parents=True, exist_ok=True)
    return d


def qlog(sd: Path, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(sd / "queue.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse_queue(queue: Path):
    jobs, has_end = [], False
    if not queue.exists():
        return jobs, has_end
    for raw in queue.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower() == "end":
            has_end = True
            break
        if "|" not in line:
            print(f"[queue] 무시(형식 '이름 | 명령' 아님): {line}")
            continue
        name, cmd = (s.strip() for s in line.split("|", 1))
        jobs.append((name, cmd))
    return jobs, has_end


def start_job(name: str, cmd: str, sd: Path):
    out = open(sd / f"{name}.log", "w", encoding="utf-8")
    # 'python'은 지금 큐를 돌리는 인터프리터(conda 환경)로 바꾼다
    args = shlex.split(cmd, posix=not IS_WIN)
    args = [x[1:-1] if len(x) > 1 and x[0] == x[-1] == '"' else x for x in args]   # Windows: 따옴표 제거
    if args and args[0] in ("python", "python3"):
        args[0] = sys.executable
    kw = {"cwd": ROOT, "stdout": out, "stderr": subprocess.STDOUT}
    if IS_WIN:
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    return subprocess.Popen(args, env=env, **kw), out, time.time()


def stop_proc(p) -> None:
    try:
        if IS_WIN:
            p.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(p.pid, signal.SIGTERM)
    except Exception:
        p.terminate()


def cmd_run(a) -> int:
    queue = Path(a.queue).resolve()
    sd = state_dir(queue)
    running: dict = {}
    qlog(sd, f"QUEUE_START queue={queue.name} slots={a.slots} pid={os.getpid()}")
    try:
        while True:
            for name, (p, out, t0) in list(running.items()):
                rc = p.poll()
                if rc is None:
                    continue
                out.close()
                (sd / f"{name}.{'done' if rc == 0 else 'fail'}").write_text(
                    time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
                qlog(sd, f"END {name} rc={rc} sec={time.time() - t0:.0f}")
                del running[name]
            stop = (sd / "queue.stop").exists()
            jobs, has_end = parse_queue(queue)
            pending = [(n, c) for n, c in jobs if n not in running
                       and not (sd / f"{n}.done").exists()
                       and not (sd / f"{n}.fail").exists()]
            if stop:
                if not running:
                    qlog(sd, "QUEUE_END stopped")
                    return 0
            else:
                while pending and len(running) < a.slots:
                    n, c = pending.pop(0)
                    running[n] = start_job(n, c, sd)
                    qlog(sd, f"START {n} | {c}")
                if not pending and not running:
                    if has_end or a.once:
                        qlog(sd, "QUEUE_END done")
                        return 0
            time.sleep(POLL_SEC if running or not a.once else 1)
    except KeyboardInterrupt:
        for name, (p, out, _) in running.items():
            stop_proc(p)
            out.close()
            qlog(sd, f"END {name} rc=interrupted")
        qlog(sd, "QUEUE_END interrupted")
        return 130


def parse_seeds(text: str) -> list[int]:
    seeds = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            seeds += list(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    return seeds


def cmd_add(a) -> int:
    queue = Path(a.queue)
    queue.parent.mkdir(parents=True, exist_ok=True)
    jobs, has_end = parse_queue(queue)
    names = {n for n, _ in jobs}
    stem = a.name or Path(a.config).stem
    extra = "".join(f" --set {s}" for s in a.set)
    if a.name:
        extra += f" --name {a.name}"
    new = []
    for s in parse_seeds(a.seeds):
        n = f"{stem}_s{s}"
        if n in names:
            print(f"[add] 이미 있음: {n}")
            continue
        new.append(f"{n} | python train.py --config {Path(a.config).as_posix()} --seed {s}{extra}")
    if not new:
        return 0
    text = queue.read_text(encoding="utf-8") if queue.exists() else ""
    lines = text.splitlines()
    if has_end:     # end 줄 앞에 넣는다
        idx = max(i for i, l in enumerate(lines) if l.strip().lower() == "end")
        lines = lines[:idx] + new + lines[idx:]
    else:
        lines += new
    queue.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for l in new:
        print(f"[add] {l}")
    return 0


def cmd_status(a) -> int:
    queue = Path(a.queue).resolve()
    sd = state_dir(queue)
    jobs, has_end = parse_queue(queue)
    started = set()
    if (sd / "queue.log").exists():
        for l in (sd / "queue.log").read_text(encoding="utf-8").splitlines():
            parts = l.split()
            if len(parts) > 3 and parts[2] == "START":
                started.add(parts[3])
        tail = (sd / "queue.log").read_text(encoding="utf-8").splitlines()[-1:]
    else:
        tail = []
    for n, _ in jobs:
        st = ("done" if (sd / f"{n}.done").exists() else "FAIL" if (sd / f"{n}.fail").exists()
              else "running?" if n in started else "pending")
        print(f"  {st:9s} {n}")
    print(f"end 줄: {has_end}, stop 파일: {(sd / 'queue.stop').exists()}, 마지막 로그: {tail}")
    return 0


def cmd_stop(a) -> int:
    sd = state_dir(Path(a.queue).resolve())
    (sd / "queue.stop").write_text("stop", encoding="utf-8")
    print(f"정지 파일 생성: {sd / 'queue.stop'} (다시 시작하려면 지운다)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--queue", required=True)
    r.add_argument("--slots", type=int, default=1)
    r.add_argument("--once", action="store_true", help="할 일이 없으면 end 줄 없이도 종료")
    ad = sub.add_parser("add")
    ad.add_argument("--queue", required=True)
    ad.add_argument("--config", required=True)
    ad.add_argument("--seeds", required=True, help="예: 10-14 또는 0,1,2")
    ad.add_argument("--name", default=None)
    ad.add_argument("--set", action="append", default=[])
    for n in ("status", "stop"):
        s = sub.add_parser(n)
        s.add_argument("--queue", required=True)
    a = ap.parse_args()
    return {"run": cmd_run, "add": cmd_add, "status": cmd_status, "stop": cmd_stop}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
