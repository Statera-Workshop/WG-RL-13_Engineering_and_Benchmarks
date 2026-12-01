# -*- coding: utf-8 -*-
# WG-RL-13: 고전·표 기반(C, D) 일반 형식 의사코드. 형식은 pc_plain과 같다 (key, 들여쓰기, ◀ = 기준 대비 바뀐 줄).
from __future__ import annotations

from pc_plain import P, R, apply_ops, mark

# ====================================================================== 밴딧 (10-armed testbed)
BANDIT = [
    P("input", 0, "Input  : k arms with unknown reward distributions R ~ N(q*(a), 1)"),
    P("params", 0, "Parameters : ε, number of runs R_n, steps per run T"),
    P("run_loop", 0, "for run = 1, R_n do   (all runs are simulated in parallel)"),
    P("init", 1, "Initialize Q(a) ← 0, N(a) ← 0 for all a"),
    P("t_loop", 1, "for t = 1, T do"),
    P("select", 2, "With probability ε select a random arm, otherwise A ← argmax_a Q(a)   (ties broken randomly)"),
    P("execute", 2, "Pull arm A and observe reward R"),
    P("count", 2, "N(A) ← N(A) + 1"),
    P("update", 2, "Q(A) ← Q(A) + (1 / N(A)) [R − Q(A)]"),
    P("end_t", 1, "end for"),
    P("end_run", 0, "end for"),
]
UCB = apply_ops(BANDIT, [
    ("replace", "params", R("params", 0, "Parameters : exploration constant c, number of runs R_n, steps per run T")),
    ("replace", "select", R("select", 2, "A ← argmax_a [Q(a) + c √(ln t / N(a))]   (an arm with N(a) = 0 is selected first)")),
])
SOFTMAX = apply_ops(BANDIT, [
    ("replace", "params", R("params", 0, "Parameters : temperature τ, number of runs R_n, steps per run T")),
    ("replace", "select", R("select", 2, "Sample A with π(a) = exp(Q(a) / τ) / Σ_b exp(Q(b) / τ)")),
])
GRADIENT = apply_ops(SOFTMAX, [
    ("replace", "params", R("params", 0, "Parameters : step size α, number of runs R_n, steps per run T")),
    ("replace", "init", R("init", 1, "Initialize preferences H(a) ← 0 for all a, average reward R̄ ← 0")),
    ("replace", "select", P("select", 2, "Sample A with π(a) = exp(H(a)) / Σ_b exp(H(b))")),
    ("replace", "count", R("count", 2, "R̄ ← R̄ + (R − R̄) / t")),
    ("replace", "update", R("update", 2, "H(A) ← H(A) + α (R − R̄)(1 − π(A)),   H(a) ← H(a) − α (R − R̄) π(a) for all a ≠ A")),
])
THOMPSON = apply_ops(BANDIT, [
    ("replace", "params", R("params", 0, "Parameters : prior N(μ_0, 1/τ_0) for every arm, number of runs R_n, steps per run T")),
    ("replace", "init", R("init", 1, "Initialize posterior mean μ̂(a) ← μ_0, precision τ(a) ← τ_0 for all a")),
    ("replace", "select", R("select", 2, "Sample θ(a) ~ N(μ̂(a), 1 / τ(a)) for every arm, then A ← argmax_a θ(a)")),
    ("replace", "count", R("count", 2, "τ(A) ← τ(A) + 1")),
    ("replace", "update", R("update", 2, "μ̂(A) ← μ̂(A) + (R − μ̂(A)) / τ(A)   (Gaussian posterior with unit reward variance)")),
])

# ====================================================================== 전수 탐색
BRUTE = [
    P("input", 0, "Input  : deterministic environment (reset + step), start state s_0"),
    P("params", 0, "Parameters : maximum plan length L_max"),
    P("init", 0, "evaluated ← 0,  G_best ← −∞"),
    P("len_loop", 0, "for L = 1, L_max do"),
    P("enum", 1, "for each action sequence (a_1, …, a_L) ∈ A^L do"),
    P("simulate", 2, "Run the sequence from s_0 (stop early at a terminal state) and record its return G"),
    P("count", 2, "evaluated ← evaluated + 1"),
    P("best", 2, "if G > G_best then G_best ← G and keep the sequence"),
    P("end_enum", 1, "end for"),
    P("stop", 1, "if G_best equals the maximum possible return then stop"),
    P("end_len", 0, "end for"),
]

# ====================================================================== 동적계획 (모델 p 사용)
PE = [
    P("input", 0, "Input  : MDP model p(s', r | s, a) (FrozenLake env.unwrapped.P), policy π to evaluate (uniform random)"),
    P("params", 0, "Parameters : discount γ, accuracy threshold θ > 0"),
    P("init", 0, "Initialize V(s) ← 0 for all s"),
    P("repeat", 0, "repeat"),
    P("delta", 1, "Δ ← 0"),
    P("for_s", 1, "for each state s do"),
    P("backup", 2, "v ← V(s),   V(s) ← Σ_a π(a | s) Σ_{s', r} p(s', r | s, a) [r + γ V(s')]"),
    P("upd_delta", 2, "Δ ← max(Δ, |v − V(s)|)"),
    P("end_s", 1, "end for"),
    P("until", 0, "until Δ < θ"),
    P("output", 0, "Output V ≈ v_π"),
]
PI = [
    P("input", 0, "Input  : MDP model p(s', r | s, a) (FrozenLake env.unwrapped.P)"),
    P("params", 0, "Parameters : discount γ, accuracy threshold θ > 0"),
    R("init", 0, "Initialize V(s) ← 0 and π(s) ← an arbitrary action for all s"),
    R("repeat", 0, "repeat"),
    R("evaluate", 1, "Policy evaluation: sweep V(s) ← Σ_{s', r} p(s', r | s, π(s)) [r + γ V(s')] until Δ < θ"),
    R("stable", 1, "policy_stable ← True"),
    R("for_s", 1, "for each state s do"),
    R("improve", 2, "old ← π(s),   π(s) ← argmax_a Σ_{s', r} p(s', r | s, a) [r + γ V(s')]"),
    R("check", 2, "if old ≠ π(s) then policy_stable ← False"),
    R("end_s", 1, "end for"),
    R("until", 0, "until policy_stable"),
    R("output", 0, "Output V ≈ v*, π ≈ π*"),
]
VI = apply_ops(PE, [
    ("replace", "input", P("input", 0, "Input  : MDP model p(s', r | s, a) (FrozenLake env.unwrapped.P)")),
    ("replace", "backup", R("backup", 2, "v ← V(s),   V(s) ← max_a Σ_{s', r} p(s', r | s, a) [r + γ V(s')]")),
    ("replace", "output", R("output", 0, "Output π(s) ← argmax_a Σ_{s', r} p(s', r | s, a) [r + γ V(s')]  (≈ π*)")),
])

# ====================================================================== 예측 (모델 없음)
MC_PRED = [
    P("input", 0, "Input  : policy π to evaluate (uniform random)"),
    P("params", 0, "Parameters : discount γ, number of episodes M"),
    P("init", 0, "Initialize V(s) ← 0 and Returns(s) ← empty list for all s"),
    P("ep_loop", 0, "for episode = 1, M do"),
    P("generate", 1, "Generate an episode S_0, A_0, R_1, …, S_{T−1}, A_{T−1}, R_T following π"),
    P("g0", 1, "G ← 0"),
    P("back", 1, "for t = T − 1, T − 2, …, 0 do"),
    P("ret", 2, "G ← γ G + R_{t+1}"),
    P("first", 2, "if S_t does not appear in S_0, …, S_{t−1} then"),
    P("update", 3, "Append G to Returns(S_t),   V(S_t) ← average(Returns(S_t))"),
    P("end_back", 1, "end for"),
    P("end_ep", 0, "end for"),
]
TD_PRED = [
    P("input", 0, "Input  : policy π to evaluate (uniform random)"),
    R("params", 0, "Parameters : step size α ∈ (0, 1], discount γ, number of episodes M"),
    R("init", 0, "Initialize V(s) ← 0 for all s"),
    P("ep_loop", 0, "for episode = 1, M do"),
    R("reset", 1, "Initialize S (reset the environment)"),
    R("t_loop", 1, "for each step of the episode (until S is terminal or truncated) do"),
    R("select", 2, "A ← action given by π for S"),
    R("execute", 2, "Take action A, observe R, S' and d (d = 1 only if S' is terminal)"),
    R("update", 2, "V(S) ← V(S) + α [R + γ (1 − d) V(S') − V(S)]"),
    R("advance", 2, "S ← S'"),
    R("end_t", 1, "end for"),
    P("end_ep", 0, "end for"),
]

# ====================================================================== 제어 (SARSA 기준)
SARSA = [
    P("params", 0, "Parameters : step size α ∈ (0, 1], ε schedule (decaying), discount γ, number of episodes M"),
    P("init", 0, "Initialize Q(s, a) ← 0 for all s, a"),
    P("ep_loop", 0, "for episode = 1, M do"),
    P("reset", 1, "Initialize S (reset the environment; seed only at the first episode)"),
    P("select", 1, "Choose A from S using ε-greedy(Q)"),
    P("t_loop", 1, "for each step of the episode (until S is terminal or truncated) do"),
    P("execute", 2, "Take action A, observe R, S' and d (d = 1 only if S' is terminal)"),
    P("next_a", 2, "Choose A' from S' using ε-greedy(Q)"),
    P("update", 2, "Q(S, A) ← Q(S, A) + α [R + γ (1 − d) Q(S', A') − Q(S, A)]"),
    P("advance", 2, "S ← S',  A ← A'"),
    P("end_t", 1, "end for"),
    P("decay", 1, "Decay ε"),
    P("end_ep", 0, "end for"),
]
QL = [
    P("params", 0, "Parameters : step size α ∈ (0, 1], ε schedule (decaying), discount γ, number of episodes M"),
    P("init", 0, "Initialize Q(s, a) ← 0 for all s, a"),
    P("ep_loop", 0, "for episode = 1, M do"),
    P("reset", 1, "Initialize S (reset the environment; seed only at the first episode)"),
    P("t_loop", 1, "for each step of the episode (until S is terminal or truncated) do"),
    R("select", 2, "Choose A from S using ε-greedy(Q)"),
    P("execute", 2, "Take action A, observe R, S' and d (d = 1 only if S' is terminal)"),
    R("update", 2, "Q(S, A) ← Q(S, A) + α [R + γ (1 − d) max_a Q(S', a) − Q(S, A)]"),
    R("advance", 2, "S ← S'"),
    P("end_t", 1, "end for"),
    P("decay", 1, "Decay ε"),
    P("end_ep", 0, "end for"),
]
EXPECTED = apply_ops(mark(QL, set()), [
    ("replace", "update", R("update", 2, "Q(S, A) ← Q(S, A) + α [R + γ (1 − d) Σ_a π(a | S') Q(S', a) − Q(S, A)],  π = ε-greedy(Q)")),
    ("replace", "select", R("select", 2, "Choose A from S using ε-greedy(Q)   (the next action is chosen at the next step)")),
])
SARSA_L = apply_ops(SARSA, [
    ("replace", "params", R("params", 0, "Parameters : α, trace decay λ ∈ [0, 1], ε schedule, γ, number of episodes M")),
    ("insert_after", "reset", R("trace0", 1, "E(s, a) ← 0 for all s, a")),
    ("replace", "update", R("update", 2, "δ ← R + γ (1 − d) Q(S', A') − Q(S, A),   E(S, A) ← E(S, A) + 1   (accumulating trace)")),
    ("insert_after", "update", R("trace_upd", 2, "for all s, a:  Q(s, a) ← Q(s, a) + α δ E(s, a),   E(s, a) ← γ λ E(s, a)")),
])
NSTEP_SARSA = apply_ops(SARSA, [
    ("replace", "params", R("params", 0, "Parameters : α, number of steps n, ε schedule, γ, number of episodes M")),
    ("insert_after", "reset", R("buffer0", 1, "Clear the n-step buffer of (S_t, A_t, R_{t+1})")),
    ("replace", "update", R("update", 2, "Store (S, A, R) in the buffer; if it holds n items, update its oldest (S_τ, A_τ):",
                             "G ← Σ_{i=0}^{n−1} γ^i R_{τ+i+1} + γ^n (1 − d) Q(S', A'),   Q(S_τ, A_τ) ← Q(S_τ, A_τ) + α [G − Q(S_τ, A_τ)]")),
    ("insert_after", "end_t", R("flush", 1, "Update the remaining buffer items with shorter returns (bootstrap with Q(S', A') only if truncated)")),
])
NSTEP_Q = apply_ops(QL, [
    ("replace", "params", R("params", 0, "Parameters : α, number of steps n, ε schedule, γ, number of episodes M")),
    ("insert_after", "reset", R("buffer0", 1, "Clear the n-step buffer of (S_t, A_t, R_{t+1})")),
    ("replace", "update", R("update", 2, "Store (S, A, R) in the buffer; if it holds n items, update its oldest (S_τ, A_τ):",
                             "G ← Σ_{i=0}^{n−1} γ^i R_{τ+i+1} + γ^n (1 − d) max_a Q(S', a),   Q(S_τ, A_τ) ← Q(S_τ, A_τ) + α [G − Q(S_τ, A_τ)]",
                             "(uncorrected n-step Q: no importance sampling or tree backup)")),
    ("insert_after", "end_t", R("flush", 1, "Update the remaining buffer items with shorter returns (bootstrap with max_a Q(S', a) only if truncated)")),
])
MC_CTRL = [
    P("params", 0, "Parameters : ε schedule (decaying), discount γ, number of episodes M"),
    R("init", 0, "Initialize Q(s, a) ← 0 and Returns(s, a) ← empty list for all s, a"),
    P("ep_loop", 0, "for episode = 1, M do"),
    R("generate", 1, "Generate an episode S_0, A_0, R_1, …, S_{T−1}, A_{T−1}, R_T following ε-greedy(Q)"),
    P("g0", 1, "G ← 0"),
    P("back", 1, "for t = T − 1, T − 2, …, 0 do"),
    P("ret", 2, "G ← γ G + R_{t+1}"),
    R("first", 2, "if (S_t, A_t) does not appear in (S_0, A_0), …, (S_{t−1}, A_{t−1}) then"),
    R("update", 3, "Append G to Returns(S_t, A_t),   Q(S_t, A_t) ← average(Returns(S_t, A_t))"),
    P("end_back", 1, "end for"),
    R("decay", 1, "Decay ε   (the policy is ε-greedy(Q), so improving Q improves the policy)"),
    P("end_ep", 0, "end for"),
]
DYNA = apply_ops(mark(QL, set()), [
    ("replace", "params", R("params", 0, "Parameters : α, ε schedule, γ, number of episodes M, planning steps n")),
    ("replace", "init", R("init", 0, "Initialize Q(s, a) ← 0 and Model(s, a) ← empty for all s, a")),
    ("insert_after", "update", R("model", 2, "Model(S, A) ← (R, S', d)   (deterministic environment)")),
    ("insert_after", "model", R("plan", 2, "for i = 1, n do",
                                "S_p ← random previously observed state,  A_p ← random action previously taken in S_p",
                                "(R_p, S'_p, d_p) ← Model(S_p, A_p),   Q(S_p, A_p) ← Q(S_p, A_p) + α [R_p + γ (1 − d_p) max_a Q(S'_p, a) − Q(S_p, A_p)]")),
])
DYNA_PLUS = apply_ops(mark(DYNA, set()), [
    ("replace", "params", R("params", 0, "Parameters : α, ε schedule, γ, number of episodes M, planning steps n, bonus κ")),
    ("replace", "model", R("model", 2, "Model(S, A) ← (R, S', d),   last_tried(S, A) ← t   (untried actions of a visited state: model (0, S, 0))")),
    ("replace", "plan", R("plan", 2, "for i = 1, n do",
                          "S_p ← random previously observed state,  A_p ← random action (tried or not)",
                          "(R_p, S'_p, d_p) ← Model(S_p, A_p),   R_p ← R_p + κ √(t − last_tried(S_p, A_p))   (exploration bonus)",
                          "Q(S_p, A_p) ← Q(S_p, A_p) + α [R_p + γ (1 − d_p) max_a Q(S'_p, a) − Q(S_p, A_p)]")),
])
PSWEEP = apply_ops(mark(DYNA, set()), [
    ("replace", "params", R("params", 0, "Parameters : α, ε schedule, γ, number of episodes M, planning steps n, priority threshold θ")),
    ("replace", "init", R("init", 0, "Initialize Q(s, a) ← 0, Model(s, a) ← empty, priority queue PQueue ← empty")),
    ("replace", "update", R("update", 2, "P ← |R + γ (1 − d) max_a Q(S', a) − Q(S, A)|;  if P > θ then insert (S, A) into PQueue with priority P")),
    ("replace", "plan", R("plan", 2, "for i = 1, n while PQueue is not empty do",
                          "(S_p, A_p) ← pop the highest priority,  (R_p, S'_p, d_p) ← Model(S_p, A_p)",
                          "Q(S_p, A_p) ← Q(S_p, A_p) + α [R_p + γ (1 − d_p) max_a Q(S'_p, a) − Q(S_p, A_p)]",
                          "for all (S̄, Ā) predicted to lead to S_p: P̄ ← |R̄ + γ max_a Q(S_p, a) − Q(S̄, Ā)|; if P̄ > θ insert with priority P̄")),
])


def catalog():
    return {
        "Multi-armed Bandit (ε-greedy)": (BANDIT, "-", "표본 평균 가치 + ε 탐색"),
        "UCB": (UCB, "Multi-armed Bandit (ε-greedy)", "신뢰 상한으로 탐색"),
        "Gradient Bandit": (GRADIENT, "Softmax / Boltzmann Exploration", "선호도 softmax + 보상 기준선"),
        "Brute-force Search": (BRUTE, "-", "결정적 행동열 전수 평가"),
        "Softmax / Boltzmann Exploration": (SOFTMAX, "Multi-armed Bandit (ε-greedy)", "가치의 softmax로 확률적 선택"),
        "Thompson Sampling": (THOMPSON, "Multi-armed Bandit (ε-greedy)", "사후 분포 표본으로 선택"),
        "Policy Iteration": (PI, "Iterative Policy Evaluation", "평가 ↔ greedy 개선 반복"),
        "Value Iteration": (VI, "Iterative Policy Evaluation", "기대 대신 max backup"),
        "Monte Carlo Prediction": (MC_PRED, "-", "first-visit 반환 평균"),
        "TD(0) Prediction": (TD_PRED, "Monte Carlo Prediction", "1-step bootstrap"),
        "Monte Carlo Control": (MC_CTRL, "Monte Carlo Prediction", "(S, A) 반환 평균 + ε-greedy 개선"),
        "SARSA": (SARSA, "TD(0) Prediction", "on-policy TD 제어"),
        "Q-Learning (Q-Table)": (QL, "SARSA", "off-policy max 목표"),
        "Expected SARSA": (EXPECTED, "Q-Learning (Q-Table)", "다음 행동 기댓값 목표"),
        "SARSA(λ)": (SARSA_L, "SARSA", "eligibility trace"),
        "n-step SARSA": (NSTEP_SARSA, "SARSA", "n-step 반환"),
        "Dyna-Q": (DYNA, "Q-Learning (Q-Table)", "학습한 모델로 계획 갱신"),
        "Dyna-Q+": (DYNA_PLUS, "Dyna-Q", "오래 안 간 (s, a)에 탐색 보너스"),
        "Prioritized Sweeping (Prioritized Value Iteration)": (PSWEEP, "Dyna-Q", "변화 큰 선행 상태부터 갱신"),
        "Iterative Policy Evaluation": (PE, "-", "Bellman 기대 방정식 반복"),
        "n-step Q-Learning": (NSTEP_Q, "Q-Learning (Q-Table)", "n-step off-policy 목표 (보정 없음)"),
    }
