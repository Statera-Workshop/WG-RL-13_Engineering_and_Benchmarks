# -*- coding: utf-8 -*-
# rl04: 일반 형식 의사코드 (줄 번호 없음, 들여쓰기 = tab 1단계 = 공백 4칸, LaTeX 없음)
"""각 줄 = Item(key, depth, text, more, red).
  depth : 들여쓰기 단계 (0 = 최상위, 1 = episode 반복 안, 2 = step 반복 안, ...)
  more  : 같은 줄의 이어지는 줄 (depth + 1로 출력)
  red   : 기준(parent) 대비 바뀐 줄 → 출력 끝에 ' ◀'
key는 코드의 `# [PC:key]` 표시와 연결되고, 코드에는 그 줄의 text가 주석으로 들어간다.
변형 알고리즘은 기준 목록에 replace / insert_after / delete / depth 연산을 적용해 만든다."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

TAB = "    "


@dataclass
class Item:
    key: str
    depth: int
    text: str
    more: list = field(default_factory=list)
    red: bool = False


def P(key, depth, text, *more):
    return Item(key, depth, text, list(more), False)


def R(key, depth, text, *more):
    return Item(key, depth, text, list(more), True)


def apply_ops(base, ops):
    items = copy.deepcopy(base)
    for op in ops:
        kind, key = op[0], op[1]
        idx = next((i for i, it in enumerate(items) if it.key == key), None)
        if idx is None:
            raise KeyError(f"{kind}: key '{key}' 없음")
        if kind == "replace":
            items[idx] = copy.deepcopy(op[2])
        elif kind == "insert_after":
            items.insert(idx + 1, copy.deepcopy(op[2]))
        elif kind == "delete":
            items.pop(idx)
        elif kind == "depth":
            items[idx].depth = op[2]
    return items


def mark(items, keys):
    items = copy.deepcopy(items)
    for it in items:
        it.red = it.key in keys
    return items


def render(items):
    """(줄 목록, key → 첫 줄 text) 반환."""
    out, text_of = [], {}
    for it in items:
        tail = "   ◀" if it.red else ""
        out.append(TAB * it.depth + it.text + tail)
        for m in it.more:
            out.append(TAB * (it.depth + 1) + m)
        text_of[it.key] = it.text
    return out, text_of


END = [P("end_for_j", 3, "end for"), P("end_if", 2, "end if"), P("end_t", 1, "end for"), P("end_ep", 0, "end for")]

# ====================================================================== DQN Nature2015 (가치 기반 기준)
DQN = [
    P("input", 0, "Input  : Q-network Q(s, a; θ)"),
    P("target", 0, "Target : Q(s, a; θ_targ),  θ_targ ← θ"),
    P("params", 0, "Parameters : learning rate α, discount γ, batch size |B|"),
    P("memory", 0, "Initialize replay memory D to capacity N"),
    P("counters", 0, "total_step ← 0,  policy_update_freq ← C"),
    P("trial", 0, "trial_step ← T"),
    P("eps", 0, "Set ε_max, ε_min and the ε decay schedule"),
    P("ep_loop", 0, "for episode = 1, M do"),
    P("done_false", 1, "done ← False"),
    P("reset", 1, "Reset the environment and observe s_1   (seed only at the first episode)"),
    P("t_loop", 1, "for t = 1, T do   (or while not done)"),
    P("select", 2, "With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)"),
    P("execute", 2, "Execute a_t in the environment"),
    P("observe", 2, "Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)"),
    P("store", 2, "Store (s_t, a_t, r_t, s_{t+1}, d_t) in D"),
    P("advance", 2, "s_t ← s_{t+1}"),
    P("if_update", 2, "if it is time to update then"),
    P("for_j", 3, "for j = 1, (number of updates) do"),
    P("sample", 4, "Sample a random minibatch B = {(s, a, r, s', d)} from D"),
    P("targets", 4, "y ← r + γ (1 − d) max_a' Q(s', a'; θ_targ)"),
    P("reset_grad", 4, "Reset gradient dθ ← 0"),
    P("grad_step", 4, "Take a gradient descent step on (y − Q(s, a; θ))²"),
    P("if_target", 4, "if total_step mod C = 0 then"),
    P("target_update", 5, "θ_targ ← θ   (hard target update)"),
    P("update_eps", 4, "Decay ε"),
    *END,
]
NATURE_RED = {"target", "counters", "targets", "if_target", "target_update"}

NIPS = apply_ops(DQN, [
    ("delete", "target"),
    ("replace", "counters", P("counters", 0, "total_step ← 0")),
    ("replace", "targets", P("targets", 4, "y ← r + γ (1 − d) max_a' Q(s', a'; θ)")),
    ("delete", "if_target"), ("delete", "target_update"),
])
NIPS_RED = {"memory", "store", "if_update", "for_j", "sample", "end_for_j", "end_if"}

QNET = apply_ops(NIPS, [
    ("delete", "memory"), ("delete", "store"), ("delete", "for_j"), ("delete", "sample"),
    ("delete", "end_for_j"), ("delete", "end_if"),
    ("replace", "if_update", P("if_update", 2, "Use the current transition (s_t, a_t, r_t, s_{t+1}, d_t) as the minibatch B   (|B| = 1)")),
    ("depth", "targets", 2), ("depth", "reset_grad", 2), ("depth", "grad_step", 2), ("depth", "update_eps", 2),
    ("delete", "advance"),
    ("insert_after", "update_eps", P("advance", 2, "s_t ← s_{t+1}")),
])

# ---------------------------------------------------------------------- 가치 기반 변형 연산
I_BETA = R("anneal_beta", 2, "β ← β_0 + (1 − β_0) · min(total_step / num_steps, 1)")
I_ISW = R("is_weights", 4, "w_j ← (N · P(j))^(−β) / max_i w_i   (importance-sampling weights)")
I_PRIO = R("update_prio", 4, "p_j ← ℓ_j + ε_p   (ℓ_j : element-wise loss)")
I_NOISE = R("reset_noise", 4, "Resample the noise ξ of Q(·; θ) and Q(·; θ_targ)")
I_NOISY_SEL = R("select", 2, "a_t ← argmax_a Q(s_t, a, ξ; θ)   (exploration by noise, no ε-greedy)")
I_NMEM = R("n_mem", 0, "Initialize an n-step deque of length n")
I_NSTORE = R("store", 2, "Push (s_t, a_t, r_t, s_{t+1}, d_t) into the n-step deque; when it is full or the episode ends",
             "store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D,  G_t = Σ_{i<k} γ^i r_{t+i},  k ≤ n   (flush at episode end)")
I_PMEM = R("memory", 0, "Initialize prioritized replay memory D to capacity N (sum tree),  p_max ← 1")
I_PSTORE = R("store", 2, "Store (s_t, a_t, r_t, s_{t+1}, d_t) in D with priority p_max")
I_PSAMPLE = R("sample", 4, "Sample a minibatch B from D with P(j) = p_j^α / Σ_i p_i^α")
I_PNSTORE = R("store", 2, "Push into the n-step deque; store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D with priority p_max")

OPS = {
    "Double": [("replace", "targets", R("targets", 4, "y ← r + γ (1 − d) Q(s', argmax_a' Q(s', a'; θ); θ_targ)"))],
    "PER": [
        ("replace", "params", R("params", 0, "Parameters : α, γ, |B|, priority exponent α_p, IS exponent β_0, ε_p")),
        ("replace", "memory", I_PMEM), ("replace", "store", I_PSTORE),
        ("insert_after", "advance", I_BETA), ("replace", "sample", I_PSAMPLE),
        ("insert_after", "sample", I_ISW),
        ("replace", "grad_step", R("grad_step", 4, "Take a gradient descent step on (1/|B|) Σ_j w_j (y_j − Q(s_j, a_j; θ))²")),
        ("insert_after", "grad_step", I_PRIO),
    ],
    "Dueling": [
        ("replace", "input", R("input", 0, "Input  : Dueling Q-network Q(s, a; θ) = V(s; θ) + A(s, a; θ) − mean_a' A(s, a'; θ)")),
        ("replace", "grad_step", R("grad_step", 4, "Take a gradient descent step on (y − Q(s, a; θ))² with ‖∇θ‖ ≤ 10   (gradient clipping)")),
    ],
    "Noisy": [
        ("replace", "input", R("input", 0, "Input  : Noisy Q-network Q(s, a, ξ; θ),  θ = (μ, σ),  ξ : factorized Gaussian noise")),
        ("delete", "eps"), ("replace", "select", I_NOISY_SEL),
        ("insert_after", "grad_step", I_NOISE), ("delete", "update_eps"),
    ],
    "C51": [
        ("replace", "input", R("input", 0, "Input  : distributional network p_i(s, a; θ) on the support z_i = V_min + i Δz,  i = 0 … N_atoms − 1",
                               "Q(s, a; θ) = Σ_i z_i p_i(s, a; θ)")),
        ("replace", "params", R("params", 0, "Parameters : α, γ, |B|, V_min, V_max, N_atoms,  Δz = (V_max − V_min) / (N_atoms − 1)")),
        ("replace", "targets", R("targets", 4, "Project the target distribution onto the support",
                                 "a* ← argmax_a Q(s', a; θ_targ)",
                                 "T z_i ← clip(r + γ (1 − d) z_i, V_min, V_max),  b_i ← (T z_i − V_min) / Δz,  l ← ⌊b_i⌋,  u ← ⌈b_i⌉",
                                 "m_l += p_i(s', a*; θ_targ) (u − b_i),  m_u += p_i(s', a*; θ_targ) (b_i − l)")),
        ("replace", "grad_step", R("grad_step", 4, "Take a gradient descent step on the cross-entropy − Σ_i m_i log p_i(s, a; θ)")),
    ],
    "n-step": [
        ("replace", "params", R("params", 0, "Parameters : α, γ, |B|, n")),
        ("insert_after", "eps", I_NMEM), ("replace", "store", I_NSTORE),
        ("replace", "targets", R("targets", 4, "y ← G + γ^k (1 − d) max_a' Q(s_{+k}, a'; θ_targ)")),
    ],
}
OPS["DQN+n+PER"] = OPS["n-step"] + [op for op in OPS["PER"] if op[1] not in ("params", "store")] + [
    ("replace", "params", R("params", 0, "Parameters : α, γ, |B|, n, α_p, β_0, ε_p")),
    ("replace", "store", I_PNSTORE),
]
OPS["Rainbow"] = [
    ("replace", "input", R("input", 0, "Input  : Dueling + Noisy + distributional network p_i(s, a, ξ; θ) on the support z_i",
                           "Q(s, a; θ) = Σ_i z_i p_i(s, a; θ),  p_i = softmax_i(V_i + A_{a,i} − mean_a' A_{a',i})")),
    ("replace", "params", R("params", 0, "Parameters : α, γ, |B|, α_p, β_0, ε_p (PER), V_min, V_max, N_atoms (C51), n (n-step)")),
    ("replace", "memory", I_PMEM),
    ("replace", "eps", I_NMEM),
    ("replace", "select", I_NOISY_SEL),
    ("replace", "store", I_PNSTORE),
    ("insert_after", "advance", I_BETA),
    ("replace", "sample", I_PSAMPLE),
    ("insert_after", "sample", I_ISW),
    ("replace", "targets", R("targets", 4, "Project the target distribution with γ^k   (Double: a* ← argmax_a Q(s_{+k}, a; θ))",
                             "T z_i ← clip(G + γ^k (1 − d) z_i, V_min, V_max), then distribute p_i(s_{+k}, a*; θ_targ) to m_l, m_u")),
    ("replace", "grad_step", R("grad_step", 4, "Take a gradient descent step on (1/|B|) Σ_j w_j ℓ_j,  ℓ_j = − Σ_i m_i log p_i(s_j, a_j; θ),  ‖∇θ‖ ≤ 10")),
    ("insert_after", "grad_step", I_PRIO),
    ("insert_after", "update_prio", I_NOISE),
    ("delete", "update_eps"),
]
# fD (시연) 구성 요소: 기준 위에 덧붙인다
FD_VALUE = [
    ("insert_after", "memory", R("demo_store", 0, "Store demonstrations at the front of D as n-step transitions   (never overwritten, priority bonus ε_D)")),
    ("insert_after", "n_mem", R("pretrain", 0, "for k = 1, pretrain_steps do: update the network on demonstrations only   (update block below)")),
]
JE = "J_E = max_a [Q(s, a) + l(a_E, a)] − Q(s, a_E) on demonstration samples,  l(a_E, a) = margin if a ≠ a_E else 0"
OPS["DQN+fD"] = OPS["DQN+n+PER"] + [
    ("replace", "params", R("params", 0, "Parameters : α, γ, |B|, n, α_p, β_0, ε_p, ε_D, λ_E (margin loss), margin, λ_2 (L2)")),
    *FD_VALUE,
    ("replace", "grad_step", R("grad_step", 4, "Take a gradient descent step on (1/|B|) Σ_j w_j (y_j − Q(s_j, a_j; θ))² + λ_E J_E + λ_2 ‖θ‖²", JE)),
    ("replace", "update_prio", R("update_prio", 4, "p_j ← ℓ_j + ε_p + ε_D [j is a demonstration]")),
]
OPS["Rainbow+fD"] = OPS["Rainbow"] + [
    ("replace", "params", R("params", 0, "Parameters : Rainbow parameters + ε_D, λ_E (margin loss), margin, λ_2 (L2)")),
    *FD_VALUE,
    ("replace", "grad_step", R("grad_step", 4, "Take a gradient descent step on (1/|B|) Σ_j w_j ℓ_j + λ_E J_E + λ_2 ‖θ‖²,  ‖∇θ‖ ≤ 10",
                               JE + ",  Q = Σ_i z_i p_i")),
    ("replace", "update_prio", R("update_prio", 4, "p_j ← ℓ_j + ε_p + ε_D [j is a demonstration]")),
]

# ====================================================================== on-policy
AC1 = [
    P("input", 0, "Input  : actor π(a | s; θ) (Categorical or Gaussian), critic V(s; φ)"),
    P("params", 0, "Parameters : actor learning rate α_θ, critic learning rate α_φ, γ, entropy weight β_H"),
    P("counters", 0, "total_step ← 0"),
    P("trial", 0, "trial_step ← T"),
    P("ep_loop", 0, "for episode = 1, M do"),
    P("done_false", 1, "done ← False"),
    P("reset", 1, "Reset the environment and observe s_1"),
    P("t_loop", 1, "for t = 1, T do   (or while not done)"),
    P("select", 2, "Sample a_t ~ π(· | s_t; θ)"),
    P("execute", 2, "Execute a_t in the environment"),
    P("observe", 2, "Observe r_t, s_{t+1} and the terminal signal d_t"),
    P("targets", 2, "y_t ← r_t + γ (1 − d_t) V(s_{t+1}; φ),   A_t ← y_t − V(s_t; φ)"),
    P("critic_update", 2, "Update the critic by a gradient step on Huber(V(s_t; φ) − y_t)"),
    P("actor_update", 2, "Update the actor by a gradient step on − A_t log π(a_t | s_t; θ) − β_H H(π(· | s_t; θ))"),
    P("advance", 2, "s_t ← s_{t+1}"),
    P("end_t", 1, "end for"),
    P("end_ep", 0, "end for"),
]
REINFORCE = apply_ops(AC1, [
    ("replace", "params", P("params", 0, "Parameters : α_θ, α_φ (baseline), γ, β_H")),
    ("replace", "observe", P("observe", 2, "Observe r_t, s_{t+1}, d_t and store (s_t, a_t, r_t)")),
    ("delete", "targets"), ("delete", "critic_update"), ("delete", "actor_update"),
    ("insert_after", "end_t", P("targets", 1, "G_t ← Σ_{k≥t} γ^(k−t) r_k,   A_t ← G_t − V(s_t; φ)   (Monte-Carlo return)")),
    ("insert_after", "targets", P("actor_update", 1, "Update the actor on − (1/T) Σ_t [A_t log π(a_t | s_t; θ) + β_H H_t]")),
    ("insert_after", "actor_update", P("critic_update", 1, "Update the baseline on (1/T) Σ_t Huber(V(s_t; φ) − G_t)")),
])
AC_RED = {"params", "observe", "targets", "critic_update", "actor_update"}
A2C = apply_ops(AC1, [
    ("replace", "params", R("params", 0, "Parameters : α_θ, α_φ, γ, β_H, rollout length L")),
    ("replace", "observe", R("observe", 2, "Observe r_t, s_{t+1}, d_t and store them in the rollout")),
    ("replace", "targets", R("targets", 2, "if L steps are collected then",
                             "R_t ← r_t + γ (1 − d_t) [R_{t+1}, or V(s_{t+1}; φ) at the rollout end / truncation],   A_t ← R_t − V(s_t; φ)")),
    ("replace", "critic_update", R("critic_update", 3, "Update the critic on (1/L) Σ_t Huber(V(s_t; φ) − R_t)")),
    ("replace", "actor_update", R("actor_update", 3, "Update the actor on − (1/L) Σ_t [A_t log π(a_t | s_t; θ) + β_H H_t];  clear the rollout")),
])
PPO = [
    P("input", 0, "Input  : actor π(a | s; θ), critic V(s; φ)"),
    R("params", 0, "Parameters : α_θ, α_φ, γ, GAE λ, clip ε, epochs K, minibatch size |B|, rollout length L, β_H"),
    R("memory", 0, "Initialize the rollout storage (s, a, r, s', d)"),
    P("counters", 0, "total_step ← 0"),
    R("ep_loop", 0, "while total_step < num_steps do"),
    R("t_loop", 1, "for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)"),
    P("select", 2, "Sample a_t ~ π(· | s_t; θ)"),
    P("execute", 2, "Execute a_t, observe r_t, s_{t+1}, d_t and store them"),
    P("reset", 2, "if the episode ended then reset the environment"),
    P("end_t", 1, "end for"),
    R("targets", 1, "δ_t ← r_t + γ (1 − d_t) V(s_{t+1}) − V(s_t),   Â_t ← Σ_l (γλ)^l δ_{t+l},   R̂_t ← Â_t + V(s_t);   π_old ← π_θ"),
    R("for_j", 1, "for epoch = 1, K do, for each random minibatch B of the rollout"),
    R("actor_update", 2, "Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)"),
    P("critic_update", 2, "Update the critic on mean (R̂_t − V(s_t; φ))²"),
    P("end_for_j", 1, "end for;  clear the rollout storage"),
    P("end_ep", 0, "end while"),
]

# ====================================================================== off-policy actor-critic
DDPG = [
    P("input", 0, "Input  : actor μ(s; θ), critic Q(s, a; φ)"),
    P("target", 0, "Target : μ(s; θ_targ), Q(s, a; φ_targ),  θ_targ ← θ,  φ_targ ← φ"),
    P("params", 0, "Parameters : actor learning rate α_θ, critic learning rate α_φ, τ, γ, |B|"),
    P("memory", 0, "Initialize replay memory D to capacity N"),
    P("counters", 0, "total_step ← 0,  initial_random_steps ← S"),
    P("trial", 0, "trial_step ← T"),
    P("noise", 0, "Initialize the exploration noise process 𝒩 (Ornstein-Uhlenbeck)"),
    P("ep_loop", 0, "for episode = 1, M do"),
    P("done_false", 1, "done ← False"),
    P("reset", 1, "Reset the environment and observe s_1   (seed only at the first episode)"),
    P("t_loop", 1, "for t = 1, T do   (or while not done)"),
    P("select", 2, "if total_step < S then a random action, else a_t ← clip(μ(s_t; θ) + 𝒩_t, a_low, a_high)"),
    P("execute", 2, "Execute a_t in the environment"),
    P("observe", 2, "Observe r_t, s' and d_t   (d_t = 1 only if s' is terminal)"),
    P("store", 2, "Store (s_t, a_t, r_t, s', d_t) in D"),
    P("advance", 2, "s ← s'"),
    P("if_update", 2, "if |D| ≥ |B| and total_step > S then"),
    P("for_j", 3, "for j = 1, (number of updates) do"),
    P("sample", 4, "Sample a random minibatch B = {(s, a, r, s', d)} from D"),
    P("targets", 4, "y ← r + γ (1 − d) Q(s', μ(s'; θ_targ); φ_targ)"),
    P("reset_grad", 4, "Reset gradients dθ, dφ ← 0"),
    P("critic_update", 4, "Update the critic by one gradient descent step on (1/|B|) Σ (Q(s, a; φ) − y)²"),
    P("actor_update", 4, "Update the actor by one gradient ascent step on (1/|B|) Σ Q(s, μ(s; θ); φ)"),
    P("soft_update", 4, "φ_targ ← τ φ + (1 − τ) φ_targ,   θ_targ ← τ θ + (1 − τ) θ_targ   (soft target update)"),
    *END,
]
I_AC_BETA = R("anneal_beta", 2, "β ← β_0 + (1 − β_0) · min(total_step / num_steps, 1)")
I_AC_PSAMPLE = R("sample", 4, "Sample a minibatch B from D with P(j) ∝ p_j^α and weights w_j = (N · P(j))^(−β) / max_i w_i")
I_AC_PCRITIC = R("critic_update", 4, "Update the critic on (1/|B|) Σ_j w_j (Q(s_j, a_j; φ) − y_j)²")
I_AC_PRIO = R("update_prio", 4, "p_j ← δ_j² + ε_p")
I_AC_NSTORE = R("store", 2, "Push into the n-step deque; store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D   (flush at episode end)")
I_AC_NTARGET = R("targets", 4, "y ← G + γ^k (1 − d) Q(s_{+k}, μ(s_{+k}; θ_targ); φ_targ)")
TD3_OPS = [
    ("replace", "input", R("input", 0, "Input  : actor μ(s; θ), critics Q_1(s, a; φ_1), Q_2(s, a; φ_2)")),
    ("replace", "target", R("target", 0, "Target : μ(s; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i")),
    ("replace", "params", R("params", 0, "Parameters : α_θ, α_φ, τ, γ, |B|, target noise σ, noise clip c, policy_update_freq d")),
    ("replace", "noise", R("noise", 0, "Exploration noise ε ~ N(0, σ_explore)   (Gaussian)")),
    ("replace", "select", R("select", 2, "if total_step < S then a random action, else a_t ← clip(μ(s_t; θ) + ε, a_low, a_high)")),
    ("replace", "targets", R("targets", 4, "ã ← clip(μ(s'; θ_targ) + clip(ε, −c, c), a_low, a_high),   y ← r + γ (1 − d) min_i Q_i(s', ã; φ_targ,i)")),
    ("replace", "reset_grad", R("reset_grad", 4, "Reset gradients dθ, dφ_1, dφ_2 ← 0")),
    ("replace", "critic_update", R("critic_update", 4, "Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2")),
    ("insert_after", "critic_update", R("if_delay", 4, "if total_step mod d = 0 then")),
    ("replace", "actor_update", R("actor_update", 5, "Update the actor by one gradient ascent step on (1/|B|) Σ Q_1(s, μ(s; θ); φ_1)")),
    ("replace", "soft_update", R("soft_update", 5, "φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ")),
    ("insert_after", "soft_update", R("end_delay", 4, "end if")),
]
TD3 = apply_ops(DDPG, TD3_OPS)
SAC = apply_ops(TD3, [
    ("replace", "input", R("input", 0, "Input  : stochastic policy π(a | s; θ),  a = tanh(u),  u ~ N(μ_θ(s), σ_θ(s));  critics Q_1, Q_2")),
    ("replace", "target", R("target", 0, "Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)")),
    ("replace", "params", R("params", 0, "Parameters : α_θ, α_φ, τ, γ, |B|, temperature α = exp(log α) (learned), H_target = −|A|, d")),
    ("delete", "noise"),
    ("replace", "select", R("select", 2, "if total_step < S then a random action, else sample a_t ~ π(· | s_t; θ)")),
    ("replace", "targets", R("targets", 4, "ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]")),
    ("replace", "actor_update", R("actor_update", 5, "Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)")),
    ("insert_after", "actor_update", R("alpha_update", 5, "Update the temperature on − log α · (log π(ã | s) + H_target)")),
    ("replace", "soft_update", R("soft_update", 5, "φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)")),
])
AC_OPS = {
    "BC": [
        ("replace", "params", R("params", 0, "Parameters : α_θ, α_φ, τ, γ, |B|, λ_PG, λ_BC, demo batch size |B_D|")),
        ("insert_after", "memory", R("demo_memory", 0, "Initialize the demo memory D_demo with demonstrations (s, a, r, s', d)")),
        ("insert_after", "sample", R("demo_sample", 4, "Sample a demo minibatch B_D = {(s_D, a_D)} from D_demo")),
        ("replace", "actor_update", R("actor_update", 4, "Update the actor by a gradient descent step on λ_PG L_PG + λ_BC L_BC",
                                      "L_PG = − (1/|B|) Σ Q(s, μ(s; θ); φ)",
                                      "L_BC = (1/N_f) Σ ‖μ(s_D; θ) − a_D‖² · 1[Q(s_D, a_D; φ) > Q(s_D, μ(s_D; θ); φ)]   (Q-filter, N_f = kept samples)")),
    ],
    "PER": [
        ("replace", "params", R("params", 0, "Parameters : α_θ, α_φ, τ, γ, |B|, α_p, β_0, ε_p")),
        ("replace", "memory", R("memory", 0, "Initialize prioritized replay memory D to capacity N (sum tree),  p_max ← 1")),
        ("replace", "store", R("store", 2, "Store (s_t, a_t, r_t, s', d_t) in D with priority p_max")),
        ("insert_after", "advance", I_AC_BETA), ("replace", "sample", I_AC_PSAMPLE),
        ("replace", "critic_update", I_AC_PCRITIC), ("insert_after", "soft_update", I_AC_PRIO),
    ],
    "n-step": [
        ("replace", "params", R("params", 0, "Parameters : α_θ, α_φ, τ, γ, |B|, n")),
        ("replace", "memory", R("memory", 0, "Initialize replay memory D to capacity N and an n-step deque of length n")),
        ("replace", "store", I_AC_NSTORE), ("replace", "targets", I_AC_NTARGET),
    ],
}
AC_OPS["PER+n"] = [
    ("replace", "params", R("params", 0, "Parameters : α_θ, α_φ, τ, γ, |B|, n, α_p, β_0, ε_p")),
    ("replace", "memory", R("memory", 0, "Initialize prioritized replay memory D to capacity N and an n-step deque of length n")),
    ("replace", "store", R("store", 2, "Push into the n-step deque; store (s_t, a_t, G_t, s_{t+k}, d_{t+k}, γ^k) in D with priority p_max")),
    ("insert_after", "advance", I_AC_BETA), ("replace", "sample", I_AC_PSAMPLE),
    ("replace", "targets", I_AC_NTARGET), ("replace", "critic_update", I_AC_PCRITIC),
    ("insert_after", "soft_update", I_AC_PRIO),
]
FD_AC = [
    ("replace", "params", R("params", 0, "Parameters : α_θ, α_φ, τ, γ, |B|, n, α_p, β_0, ε_p, ε_D, λ_2 (L2), λ_3 (actor priority)")),
    ("insert_after", "memory", R("demo_store", 0, "Store demonstrations at the front of D as n-step transitions   (never overwritten, priority bonus ε_D)")),
    ("insert_after", "noise", R("pretrain", 0, "for k = 1, pretrain_steps do: update the networks on demonstrations only   (update block below)")),
]


def _fd_ac(base, after_soft):
    items = apply_ops(base, AC_OPS["PER+n"])
    items = apply_ops(items, FD_AC + [
        ("replace", "critic_update", R("critic_update", 4, "Update the critic on (1/|B|) Σ_j w_j (Q(s_j, a_j; φ) − y_j)² + λ_2 ‖φ‖²")),
        ("replace", "update_prio", R("update_prio", after_soft, "p_j ← δ_j² + λ_3 Q(s_j, μ(s_j; θ); φ)² + ε_p + ε_D [j is a demonstration]")),
    ])
    return items


DDPGFD = apply_ops(_fd_ac(DDPG, 4), [
    ("replace", "actor_update", R("actor_update", 4, "Update the actor on − (1/|B|) Σ_j w_j Q(s_j, μ(s_j; θ); φ) + λ_2 ‖θ‖²"))])
TD3FD = apply_ops(_fd_ac(TD3, 4), [
    ("replace", "targets", R("targets", 4, "ã ← clip(μ(s_{+k}; θ_targ) + clip(ε, −c, c), a_low, a_high),   y ← G + γ^k (1 − d) min_i Q_i(s_{+k}, ã; φ_targ,i)")),
    ("replace", "critic_update", R("critic_update", 4, "Update both critics on (1/|B|) Σ_j w_j (Q_i(s_j, a_j; φ_i) − y_j)² + λ_2 ‖φ_i‖²")),
    ("replace", "actor_update", R("actor_update", 5, "Update the actor on − (1/|B|) Σ_j w_j Q_1(s_j, μ(s_j; θ); φ_1) + λ_2 ‖θ‖²")),
    ("delete", "noise"),
])
# TD3fD: 'noise' 줄을 pretrain 앞에 되돌리고, 우선순위 갱신은 지연 블록(end if) 뒤로
_prio = next(it for it in TD3FD if it.key == "update_prio")
TD3FD.remove(_prio)
TD3FD.insert(next(i for i, it in enumerate(TD3FD) if it.key == "end_delay") + 1, _prio)
TD3FD.insert(next(i for i, it in enumerate(TD3FD) if it.key == "pretrain"),
             copy.deepcopy(next(it for it in TD3 if it.key == "noise")))


# ====================================================================== 목록
def catalog():
    """이름 → (항목, 기준, 바뀐 것). 순서 = 파일 번호."""
    v = lambda ops: apply_ops(DQN, ops)
    return {
        "Q-Network": (QNET, "Q-Table", "신경망 Q 근사, 현재 transition 하나로 갱신"),
        "DQN NIPS2013": (mark(NIPS, NIPS_RED), "Q-Network", "experience replay + minibatch"),
        "DQN Nature2015": (mark(DQN, NATURE_RED), "DQN NIPS2013", "target network (hard update)"),
        "Double DQN": (v(OPS["Double"]), "DQN Nature2015", "행동 선택 θ / 평가 θ_targ"),
        "PER": (v(OPS["PER"]), "DQN Nature2015", "우선순위 표집 + IS 가중치"),
        "Dueling DQN": (v(OPS["Dueling"]), "DQN Nature2015", "V + A − mean(A), gradient clipping"),
        "Noisy Net": (v(OPS["Noisy"]), "DQN Nature2015", "NoisyLinear, ε-greedy 제거"),
        "C51": (v(OPS["C51"]), "DQN Nature2015", "51 atom 분포, 투영 target"),
        "n-step DQN": (v(OPS["n-step"]), "DQN Nature2015", "n-step return (episode 끝 flush)"),
        "DQN + n-step + PER": (v(OPS["DQN+n+PER"]), "DQN Nature2015", "n-step + PER"),
        "Rainbow": (v(OPS["Rainbow"]), "DQN Nature2015", "Double + PER + Dueling + Noisy + C51 + n-step"),
        "DQN + fD": (v(OPS["DQN+fD"]), "DQN + n-step + PER", "시연 영구 보관 + pretrain + margin loss J_E + L2 (DQfD)"),
        "Rainbow + fD": (v(OPS["Rainbow+fD"]), "Rainbow", "시연 영구 보관 + pretrain + margin loss J_E + L2"),
        "REINFORCE": (REINFORCE, "Policy Gradient", "Monte-Carlo 반환, V baseline"),
        "Actor-Critic": (mark(AC1, AC_RED), "REINFORCE", "1-step TD advantage로 매 step 갱신"),
        "A2C": (A2C, "Actor-Critic", "rollout L step의 n-step advantage"),
        "PPO": (PPO, "A2C", "GAE + clipped surrogate + K epoch minibatch"),
        "DDPG": (DDPG, "DQN Nature2015 + DPG", "결정적 actor, OU noise, soft target update"),
        "TD3": (TD3, "DDPG", "twin critic, 지연 actor 갱신, target smoothing"),
        "SAC": (SAC, "TD3", "확률 정책 + 엔트로피 온도 자동 조절, actor target 없음"),
        "BC (Q-filter)": (apply_ops(DDPG, AC_OPS["BC"]), "DDPG", "demo memory + BC loss (Q-filter)"),
        "DDPG + PER": (apply_ops(DDPG, AC_OPS["PER"]), "DDPG", "우선순위 표집 + IS 가중치"),
        "DDPG + n-step": (apply_ops(DDPG, AC_OPS["n-step"]), "DDPG", "n-step return"),
        "DDPG + PER + n-step": (apply_ops(DDPG, AC_OPS["PER+n"]), "DDPG", "PER + n-step"),
        "DDPGfD": (DDPGFD, "DDPG + PER + n-step", "시연 영구 보관 + pretrain + L2 + λ_3 우선순위"),
        "TD3fD": (TD3FD, "TD3", "TD3 + DDPGfD의 시연 구성 요소"),
    }
