# -*- coding: utf-8 -*-
# WG-RL-13: 고전·표 기반 단일 파일 템플릿 (torch 없음). 문법은 build_single.py와 같다.
TAB_IMPORTS = '''
import argparse
import csv
import heapq
import json
import os
import random
import time
from collections import defaultdict, deque

import numpy as np
#@if family != "bandit"
import gymnasium as gym
#@endif
'''

# Recorder는 build_single.UTILS에서 잘라 붙인다(같은 코드 재사용) → {RECORDER}
TAB_UTILS = '''

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 성공 판정, 결과 기록
# ======================================================================
#@if disc
{DISCRETIZE}


#@elif family != "bandit"
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


#@endif
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)


def is_success(terminated, reward):
#@if game in ("fl", "fl8")
    """FrozenLake: 구멍에 빠져도 terminated이므로 보상 > 0(목표 도착)일 때만 성공."""
    return bool(terminated and reward > 0)
#@elif game in ("cp", "ip")
    """CartPole·InvertedPendulum: 쓰러지면 terminated → 시간 끝까지 버티면(terminated 아님) 성공."""
    return not bool(terminated)
#@elif game in ("pend", "hc")
    """Pendulum·HalfCheetah: 종료 상태가 없어 성공 개념 없음 (판정은 반환 기준값으로만)."""
    return False
#@else
    """MountainCar·Acrobot·Taxi: 목표 도달 = terminated."""
    return bool(terminated)
#@endif


def finish(out_dir, summary):
    """의사코드 밖: 에피소드 판정이 없는 알고리즘(밴딧, 탐색, DP, 예측)의 결과 저장."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[done] " + ", ".join(f"{k}={v}" for k, v in summary.items() if not isinstance(v, (list, dict))), flush=True)
    print("RL_RUN_END status=ok", flush=True)
#@if family in ("ctrl", "mcctrl", "linear", "irl")
{RECORDER}
#@endif
'''

# ---------------------------------------------------------------------- 밴딧
BANDIT = '''

# ======================================================================
# train(): 의사코드 순서 (모든 run을 numpy 배열로 동시에 진행)
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    k, runs, T = cfg["k"], cfg["runs"], budget
    q_star = rng.normal(0.0, 1.0, size=(runs, k))                 # 10-armed testbed
    best = q_star.argmax(1)
    rows = np.arange(runs)

    def argmax_random_ties(x):
        return (x + 1e-9 * rng.random(x.shape)).argmax(1)

    # [PC:input] k arms
    # [PC:params] parameters
#@if method == "eps"
    eps = cfg["eps"]
#@elif method == "ucb"
    c = cfg["c"]
#@elif method == "softmax"
    tau = cfg["tau"]
#@elif method == "gradient"
    alpha = cfg["alpha"]
#@elif method == "thompson"
    mu0, tau0 = cfg["mu0"], cfg["tau0"]
#@endif
    avg_reward, pct_optimal = np.zeros(T), np.zeros(T)
    # [PC:run_loop] all runs in parallel
    # [PC:init] initialize estimates
#@if method == "gradient"
    H = np.zeros((runs, k))
    r_bar = np.zeros(runs)
#@elif method == "thompson"
    mu_hat = np.full((runs, k), mu0)
    prec = np.full((runs, k), tau0)
#@else
    Q = np.zeros((runs, k))
    N = np.zeros((runs, k))
#@endif
    # [PC:t_loop] steps
    for t in range(1, T + 1):
        # [PC:select] select arms
#@if method == "eps"
        explore = rng.random(runs) < eps
        A = np.where(explore, rng.integers(0, k, runs), argmax_random_ties(Q))
#@elif method == "ucb"
        bonus = c * np.sqrt(np.log(t) / np.maximum(N, 1e-12))
        A = argmax_random_ties(np.where(N == 0, np.inf, Q + bonus))
#@elif method == "softmax"
        z = Q / tau
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        A = (p.cumsum(1) > rng.random((runs, 1))).argmax(1)
#@elif method == "gradient"
        p = np.exp(H - H.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        A = (p.cumsum(1) > rng.random((runs, 1))).argmax(1)
#@elif method == "thompson"
        theta = rng.normal(mu_hat, 1.0 / np.sqrt(prec))
        A = argmax_random_ties(theta)
#@endif
        # [PC:execute] pull arms
        R = rng.normal(q_star[rows, A], 1.0)
#@if method == "gradient"
        # [PC:count] average reward
        r_bar += (R - r_bar) / t
        # [PC:update] preference update
        one_hot = np.zeros((runs, k))
        one_hot[rows, A] = 1.0
        H += alpha * (R - r_bar)[:, None] * (one_hot - p)
#@elif method == "thompson"
        # [PC:count] precision
        prec[rows, A] += 1.0
        # [PC:update] posterior mean
        mu_hat[rows, A] += (R - mu_hat[rows, A]) / prec[rows, A]
#@else
        # [PC:count] count
        N[rows, A] += 1
        # [PC:update] sample-average update
        Q[rows, A] += (R - Q[rows, A]) / N[rows, A]
#@endif
        avg_reward[t - 1] = R.mean()
        pct_optimal[t - 1] = (A == best).mean()

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "curve.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "avg_reward", "pct_optimal"])
        w.writerows([(i + 1, round(a, 5), round(b, 5)) for i, (a, b) in enumerate(zip(avg_reward, pct_optimal))])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].plot(avg_reward)
        ax[0].set_title(f"{name}: average reward")
        ax[1].plot(pct_optimal)
        ax[1].set_title("% optimal action")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "curve.png"), dpi=100)
        plt.close(fig)
    except Exception as ex:
        print(f"[plot] skipped: {ex}")
    finish(out_dir, dict(name=name, seed=seed, runs=runs, steps=T,
                         final_avg_reward=round(float(avg_reward[-100:].mean()), 4),
                         final_pct_optimal=round(float(pct_optimal[-100:].mean()), 4)))
'''

# ---------------------------------------------------------------------- 전수 탐색
BRUTE = '''

# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    n_actions = env.action_space.n
    t0 = time.time()

    def rollout(plan):
        s, _ = env.reset(seed=seed)
        G = 0.0
        for a in plan:
            s, r, terminated, truncated, _ = env.step(a)
            G += float(r)
            if terminated or truncated:
                break
        return G

    # [PC:input] deterministic environment
    # [PC:params] maximum plan length
    L_max = budget
    # [PC:init] counters
    evaluated, G_best, best_plan = 0, -np.inf, None
    per_length = []
    # [PC:len_loop] plan length
    for L in range(1, L_max + 1):
        n_before = evaluated
        # [PC:enum] every action sequence of length L
        for code in range(n_actions ** L):
            plan = [(code // n_actions ** i) % n_actions for i in range(L)]
            # [PC:simulate] run and record return
            G = rollout(plan)
            # [PC:count] count
            evaluated += 1
            # [PC:best] keep the best
            if G > G_best:
                G_best, best_plan = G, plan
        per_length.append({"L": L, "sequences": evaluated - n_before, "best_return": G_best})
        print(f"[L={L}] sequences={evaluated - n_before} total={evaluated} best_return={G_best}", flush=True)
        # [PC:stop] stop at the maximum possible return
        if G_best >= cfg["max_return"]:
            break
    env.close()
    names = ["LEFT", "DOWN", "RIGHT", "UP"]
    finish(out_dir, dict(name=name, seed=seed, evaluated=evaluated, best_return=G_best,
                         best_plan=[names[a] for a in best_plan], plan_length=len(best_plan),
                         per_length=per_length, wall_sec=round(time.time() - t0, 2)))
'''

# ---------------------------------------------------------------------- 동적계획
DP = '''

# ======================================================================
# train(): 의사코드 순서 (환경 모델 p = env.unwrapped.P 사용)
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    t0 = time.time()

    # [PC:input] MDP model
    P = env.unwrapped.P                         # P[s][a] = [(prob, s', r, terminal), ...]
    nS, nA = env.observation_space.n, env.action_space.n

    def q_of(V, s, a):
        return sum(p * (r + gamma * (0.0 if done else V[s2])) for p, s2, r, done in P[s][a])

    # [PC:params] parameters
    gamma, theta = cfg["gamma"], cfg["theta"]
    sweeps = 0
#@if method == "pe"
    pi = np.full((nS, nA), 1.0 / nA)            # 평가할 정책: 균등 무작위
#@endif
#@if method == "pi"
    # [PC:init] V and an arbitrary policy
    V = np.zeros(nS)
    policy = np.zeros(nS, dtype=int)
    improvements = 0
    # [PC:repeat] repeat
    while True:
        # [PC:evaluate] policy evaluation
        while True:
            delta = 0.0
            for s in range(nS):
                v = V[s]
                V[s] = q_of(V, s, policy[s])
                delta = max(delta, abs(v - V[s]))
            sweeps += 1
            if delta < theta:
                break
        # [PC:stable] policy_stable
        policy_stable = True
        # [PC:for_s] each state
        for s in range(nS):
            # [PC:improve] greedy improvement
            old = policy[s]
            policy[s] = int(np.argmax([q_of(V, s, a) for a in range(nA)]))
            # [PC:check] stability check
            if old != policy[s]:
                policy_stable = False
        improvements += 1
        # [PC:until] until stable
        if policy_stable:
            break
    # [PC:output] output
    extra = dict(policy_iterations=improvements)
#@else
    # [PC:init] V
    V = np.zeros(nS)
    # [PC:repeat] repeat
    while True:
        # [PC:delta] delta
        delta = 0.0
        # [PC:for_s] each state
        for s in range(nS):
#@if method == "pe"
            # [PC:backup] expectation backup
            v = V[s]
            V[s] = sum(pi[s, a] * q_of(V, s, a) for a in range(nA))
#@else
            # [PC:backup] max backup
            v = V[s]
            V[s] = max(q_of(V, s, a) for a in range(nA))
#@endif
            # [PC:upd_delta] update delta
            delta = max(delta, abs(v - V[s]))
        sweeps += 1
        # [PC:until] until converged
        if delta < theta:
            break
    # [PC:output] output
#@if method == "vi"
    policy = np.array([int(np.argmax([q_of(V, s, a) for a in range(nA)])) for s in range(nS)])
#@endif
    extra = {}
#@endif
    side = int(round(nS ** 0.5))
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "V.npy"), V)
    print("V:\\n" + np.array2string(V.reshape(side, side), precision=3), flush=True)
#@if method == "pe"
    finish(out_dir, dict(name=name, seed=seed, gamma=gamma, sweeps=sweeps, V_start=round(float(V[0]), 6),
                         wall_sec=round(time.time() - t0, 3), **extra))
#@else
    arrows = np.array(["<", "v", ">", "^"])[policy].reshape(side, side)
    print("policy:\\n" + "\\n".join("".join(row) for row in arrows), flush=True)
    np.save(os.path.join(out_dir, "policy.npy"), policy)
    success = 0
    for k in range(cfg["eval_episodes"]):                    # 의사코드 밖: greedy 정책을 실제 환경에서 확인
        s, _ = env.reset(seed=seed + 10_000 + k)
        while True:
            s, r, terminated, truncated, _ = env.step(int(policy[s]))
            if terminated or truncated:
                success += int(is_success(terminated, r))
                break
    finish(out_dir, dict(name=name, seed=seed, gamma=gamma, sweeps=sweeps, V_start=round(float(V[0]), 6),
                         greedy_success_rate=success / cfg["eval_episodes"], wall_sec=round(time.time() - t0, 3), **extra))
#@endif
    env.close()
'''

# ---------------------------------------------------------------------- 예측 (MC / TD)
PRED = '''

# ======================================================================
# 의사코드 밖: 비교 기준 v_π (모델로 정확히 계산)
# ======================================================================
def reference_v(env, gamma, theta=1e-10):
    P, nS, nA = env.unwrapped.P, env.observation_space.n, env.action_space.n
    V = np.zeros(nS)
    while True:
        delta = 0.0
        for s in range(nS):
            v = V[s]
            V[s] = sum(p * (r + gamma * (0.0 if done else V[s2])) for a in range(nA) for p, s2, r, done in P[s][a]) / nA
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            return V


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    nS, nA = env.observation_space.n, env.action_space.n
    t0 = time.time()

    # [PC:input] policy to evaluate (uniform random)
    pi = lambda s: int(rng.integers(nA))
#@if method == "mc"
    # [PC:params] parameters
    gamma, M = cfg["gamma"], budget
    # [PC:init] V and Returns
    V = np.zeros(nS)
    ret_sum, ret_cnt = np.zeros(nS), np.zeros(nS)        # average(Returns(s)) = 합 / 개수
#@else
    # [PC:params] parameters
    alpha, gamma, M = cfg["alpha"], cfg["gamma"], budget
    # [PC:init] V
    V = np.zeros(nS)
#@endif
    v_true = reference_v(env, gamma)
    log = []
    # [PC:ep_loop] episodes
    for episode in range(1, M + 1):
#@if method == "mc"
        # [PC:generate] generate an episode with π
        traj = []
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        while True:
            a = pi(s)
            s2, r, terminated, truncated, _ = env.step(a)
            traj.append((s, float(r)))
            s = s2
            if terminated or truncated:
                break
        # [PC:g0] G = 0
        G = 0.0
        first_visit = {}
        for t, (s_t, _) in enumerate(traj):
            first_visit.setdefault(s_t, t)
        # [PC:back] backward over the episode
        for t in reversed(range(len(traj))):
            s_t, r_t = traj[t]
            # [PC:ret] return
            G = gamma * G + r_t
            # [PC:first] first visit
            if first_visit[s_t] == t:
                # [PC:update] average update
                ret_sum[s_t] += G
                ret_cnt[s_t] += 1
                V[s_t] = ret_sum[s_t] / ret_cnt[s_t]
#@else
        # [PC:reset] reset
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        # [PC:t_loop] steps
        while True:
            # [PC:select] action from π
            a = pi(s)
            # [PC:execute] execute
            s2, r, terminated, truncated, _ = env.step(a)
            d = float(terminated)
            # [PC:update] TD(0) update
            V[s] += alpha * (float(r) + gamma * (1.0 - d) * V[s2] - V[s])
            # [PC:advance] advance
            s = s2
            if terminated or truncated:
                break
#@endif
        if episode % cfg["log_every"] == 0 or episode == M:
            rmse = float(np.sqrt(np.mean((V - v_true) ** 2)))
            log.append((episode, rmse))
    env.close()
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "rmse.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episode", "rmse_vs_true_v"])
        w.writerows(log)
    np.save(os.path.join(out_dir, "V.npy"), V)
    finish(out_dir, dict(name=name, seed=seed, episodes=M, final_rmse=round(log[-1][1], 6),
                         V_start=round(float(V[0]), 6), true_V_start=round(float(v_true[0]), 6),
                         wall_sec=round(time.time() - t0, 2)))
'''

# ---------------------------------------------------------------------- 제어 (MC control)
MCCTRL = '''

# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    nS, nA = env.observation_space.n, env.action_space.n

    def eps_greedy(s, eps):
        if rng.random() < eps:
            return int(rng.integers(nA))
        return int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))      # 같은 값이면 무작위

    def act_greedy(s):
        return int(np.argmax(Q[s]))

    # [PC:params] parameters
    gamma, M = cfg["gamma"], budget
    eps, eps_end = cfg["eps_start"], cfg["eps_end"]
    eps_step = (cfg["eps_start"] - cfg["eps_end"]) / max(1, int(cfg["eps_decay_frac"] * M))
    # [PC:init] Q and Returns
    Q = np.zeros((nS, nA))
    ret_sum, ret_cnt = np.zeros((nS, nA)), np.zeros((nS, nA))
    total_step = 0
    # [PC:ep_loop] episodes
    for episode in range(1, M + 1):
        # [PC:generate] generate an episode with ε-greedy(Q)
        traj = []
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        while True:
            a = eps_greedy(s, eps)
            s2, r, terminated, truncated, _ = env.step(a)
            traj.append((s, a, float(r)))
            total_step += 1
            s = s2
            if terminated or truncated:
                break
        # [PC:g0] G = 0
        G = 0.0
        first_visit = {}
        for t, (s_t, a_t, _) in enumerate(traj):
            first_visit.setdefault((s_t, a_t), t)
        # [PC:back] backward over the episode
        for t in reversed(range(len(traj))):
            s_t, a_t, r_t = traj[t]
            # [PC:ret] return
            G = gamma * G + r_t
            # [PC:first] first visit of (S_t, A_t)
            if first_visit[(s_t, a_t)] == t:
                # [PC:update] average update
                ret_sum[s_t, a_t] += G
                ret_cnt[s_t, a_t] += 1
                Q[s_t, a_t] = ret_sum[s_t, a_t] / ret_cnt[s_t, a_t]
        # [PC:decay] decay epsilon
        eps = max(eps_end, eps - eps_step)
        rec.episode(total_step, sum(x[2] for x in traj), len(traj), is_success(terminated, r))
        if episode % cfg["eval_every"] == 0:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
    env.close()
    np.save(os.path.join(out_dir, "Q.npy"), Q)
    rec.close()
'''

# ---------------------------------------------------------------------- 제어 (TD 계열 + Dyna 계열)
CTRL = '''

# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    nS, nA = env.observation_space.n, env.action_space.n

    def eps_greedy(s, eps):
        if rng.random() < eps:
            return int(rng.integers(nA))
        return int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))      # 같은 값이면 무작위

    def act_greedy(s):
        return int(np.argmax(Q[s]))

    # [PC:params] parameters
    alpha, gamma, M = cfg["alpha"], cfg["gamma"], budget
    eps, eps_end = cfg["eps_start"], cfg["eps_end"]
    eps_step = (cfg["eps_start"] - cfg["eps_end"]) / max(1, int(cfg["eps_decay_frac"] * M))
#@if mode == "sarsa_lambda"
    lam = cfg["lam"]
#@endif
#@if mode in ("nstep_sarsa", "nstep_q")
    n = cfg["n_step"]
#@endif
#@if mode in ("dyna", "dynaplus", "psweep")
    n_plan = cfg["planning_steps"]
#@endif
#@if mode == "dynaplus"
    kappa = cfg["kappa"]
#@endif
#@if mode == "psweep"
    theta = cfg["theta"]
#@endif
#@if disc
    # [PC:disc] discretization (make_env wraps the environment with Discretize)
    print(f"[disc] bins={cfg['bins']} states={nS} actions={nA}", flush=True)
#@endif
    # [PC:init] Q (and the model)
    Q = np.zeros((nS, nA))
#@if mode in ("dyna", "dynaplus", "psweep")
    model = {}                                   # (s, a) -> (r, s', d)
#@endif
#@if mode == "dynaplus"
    last_tried = {}
    visited = []
#@endif
#@if mode == "psweep"
    pqueue = []                                  # (-priority, s, a)
    predecessors = defaultdict(set)              # s' -> {(s, a)}
#@endif
    total_step = 0
    # [PC:ep_loop] episodes
    for episode in range(1, M + 1):
        # [PC:reset] reset
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
#@if mode == "sarsa_lambda"
        # [PC:trace0] clear traces
        E = np.zeros_like(Q)
#@endif
#@if mode in ("nstep_sarsa", "nstep_q")
        # [PC:buffer0] clear n-step buffer
        buf = deque()
#@endif
#@if mode in ("sarsa", "sarsa_lambda", "nstep_sarsa")
        # [PC:select] first action
        a = eps_greedy(s, eps)
#@endif
        ep_return, ep_len = 0.0, 0
        # [PC:t_loop] steps
        while True:
#@if mode not in ("sarsa", "sarsa_lambda", "nstep_sarsa")
            # [PC:select] action
            a = eps_greedy(s, eps)
#@endif
            # [PC:execute] execute
            s2, r, terminated, truncated, _ = env.step(a)
            r, d = float(r), float(terminated)
            total_step += 1
            ep_return += r
            ep_len += 1
#@if mode in ("sarsa", "sarsa_lambda", "nstep_sarsa")
            # [PC:next_a] next action
            a2 = eps_greedy(s2, eps)
#@endif
#@if mode == "sarsa"
            # [PC:update] SARSA update
            Q[s, a] += alpha * (r + gamma * (1 - d) * Q[s2, a2] - Q[s, a])
#@elif mode in ("q", "dyna", "dynaplus")
            # [PC:update] Q-learning update
            Q[s, a] += alpha * (r + gamma * (1 - d) * Q[s2].max() - Q[s, a])
#@elif mode == "expected"
            # [PC:update] expected SARSA update
            pi = np.full(nA, eps / nA)
            pi[int(np.argmax(Q[s2]))] += 1.0 - eps
            Q[s, a] += alpha * (r + gamma * (1 - d) * float(pi @ Q[s2]) - Q[s, a])
#@elif mode == "sarsa_lambda"
            # [PC:update] TD error and trace
            delta = r + gamma * (1 - d) * Q[s2, a2] - Q[s, a]
            E[s, a] += 1.0
            # [PC:trace_upd] update all (s, a)
            Q += alpha * delta * E
            E *= gamma * lam
#@elif mode in ("nstep_sarsa", "nstep_q")
            # [PC:update] n-step update of the oldest buffer item
            buf.append((s, a, r))
            if len(buf) == n:
#@if mode == "nstep_sarsa"
                boot = Q[s2, a2]
#@else
                boot = Q[s2].max()
#@endif
                G = sum(gamma ** i * buf[i][2] for i in range(n)) + gamma ** n * (1 - d) * boot
                s0, a0, _ = buf.popleft()
                Q[s0, a0] += alpha * (G - Q[s0, a0])
#@elif mode == "psweep"
            # [PC:update] priority of (S, A)
            p = abs(r + gamma * (1 - d) * Q[s2].max() - Q[s, a])
            if p > theta:
                heapq.heappush(pqueue, (-p, s, a))
#@endif
#@if mode in ("dyna", "dynaplus", "psweep")
            # [PC:model] model update
            model[(s, a)] = (r, s2, d)
#@endif
#@if mode == "dynaplus"
            last_tried[(s, a)] = total_step
            if s not in visited:
                visited.append(s)
                for b in range(nA):
                    model.setdefault((s, b), (0.0, s, 0.0))          # 안 해 본 행동: 제자리, 보상 0
#@endif
#@if mode == "psweep"
            predecessors[s2].add((s, a))
#@endif
#@if mode == "dyna"
            # [PC:plan] planning with the model
            seen = list(model.keys())
            for _ in range(n_plan):
                sp, ap = seen[rng.integers(len(seen))]
                rp, s2p, dp = model[(sp, ap)]
                Q[sp, ap] += alpha * (rp + gamma * (1 - dp) * Q[s2p].max() - Q[sp, ap])
#@elif mode == "dynaplus"
            # [PC:plan] planning with exploration bonus
            for _ in range(n_plan):
                sp = visited[rng.integers(len(visited))]
                ap = int(rng.integers(nA))
                rp, s2p, dp = model[(sp, ap)]
                rp = rp + kappa * np.sqrt(total_step - last_tried.get((sp, ap), 0))
                Q[sp, ap] += alpha * (rp + gamma * (1 - dp) * Q[s2p].max() - Q[sp, ap])
#@elif mode == "psweep"
            # [PC:plan] prioritized planning
            for _ in range(n_plan):
                if not pqueue:
                    break
                _, sp, ap = heapq.heappop(pqueue)
                rp, s2p, dp = model[(sp, ap)]
                Q[sp, ap] += alpha * (rp + gamma * (1 - dp) * Q[s2p].max() - Q[sp, ap])
                for (sb, ab) in predecessors[sp]:
                    rb, _, db = model[(sb, ab)]
                    pb = abs(rb + gamma * (1 - db) * Q[sp].max() - Q[sb, ab])
                    if pb > theta:
                        heapq.heappush(pqueue, (-pb, sb, ab))
#@endif
#@if mode in ("sarsa", "sarsa_lambda", "nstep_sarsa")
            # [PC:advance] advance
            s, a = s2, a2
#@else
            # [PC:advance] advance
            s = s2
#@endif
            if terminated or truncated:
                break
#@if mode in ("nstep_sarsa", "nstep_q")
        # [PC:flush] flush the buffer at episode end
        while buf:
#@if mode == "nstep_sarsa"
            boot = Q[s, a] if (truncated and not terminated) else 0.0
#@else
            boot = Q[s].max() if (truncated and not terminated) else 0.0
#@endif
            G = sum(gamma ** i * buf[i][2] for i in range(len(buf))) + gamma ** len(buf) * boot
            s0, a0, _ = buf.popleft()
            Q[s0, a0] += alpha * (G - Q[s0, a0])
#@endif
        # [PC:decay] decay epsilon
        eps = max(eps_end, eps - eps_step)
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if episode % cfg["eval_every"] == 0:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
    env.close()
    np.save(os.path.join(out_dir, "Q.npy"), Q)
    rec.close()
'''

TAB_MAIN = '''

# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None, help="{budget_help} (default: CFG['budget'])")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{{args.seed}}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {{out}}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.budget or CFG["budget"], out, NAME)
'''
