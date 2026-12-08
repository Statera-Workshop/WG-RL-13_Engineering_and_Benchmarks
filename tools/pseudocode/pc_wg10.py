# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-10 (POMDP) 의사코드
from __future__ import annotations

from pc_plain import DQN, P, R, apply_ops, mark

OBS = R("observe", 2, "Observe r_t, o_{t+1} and d_t   (o = s without velocities: partial observation)")
POMDP_DQN = apply_ops(DQN, [
    ("replace", "input", R("input", 0, "Input  : Q-network Q(o, a; θ) on partial observations o (velocities hidden)")),
    ("replace", "observe", OBS),
])
DRQN_STACK = apply_ops(mark(POMDP_DQN, set()), [
    ("replace", "input", R("input", 0, "Input  : Q-network Q(x_t, a; θ) on the stack x_t = (o_{t−k+1}, …, o_t) of the last k observations")),
])
DRQN = apply_ops(mark(POMDP_DQN, set()), [
    ("replace", "input", R("input", 0, "Input  : recurrent Q-network Q(o_t, h_{t−1}; θ) with an LSTM state h, velocities hidden")),
    ("replace", "params", R("params", 0, "Parameters : α, γ, sequence length L, batch of sequences |B|")),
    ("replace", "memory", R("memory", 0, "Initialize a sequence replay memory D (consecutive steps of whole episodes)")),
    ("replace", "reset", R("reset", 1, "Reset the environment, observe o_1, h_0 ← 0   (seed only at the first episode)")),
    ("replace", "select", R("select", 2, "With probability ε a random action, otherwise a_t ← argmax_a Q(o_t, h_{t−1}; θ);  h_t ← LSTM(o_t, h_{t−1})")),
    ("replace", "store", R("store", 2, "Store (o_t, a_t, r_t, o_{t+1}, d_t) in D")),
    ("replace", "sample", R("sample", 4, "Sample |B| sequences of length L starting at random steps;  h ← 0 at the start of every sequence")),
    ("replace", "targets", R("targets", 4, "Unroll both networks over each sequence;  y_t ← r_t + γ (1 − d_t) max_a Q(o_{t+1}, a; θ_targ)   (steps after an episode end are masked)")),
    ("replace", "grad_step", R("grad_step", 4, "Take a gradient descent step on Σ_t mask_t (y_t − Q(o_t, a_t; θ))²")),
])
STORED = apply_ops(mark(DRQN, set()), [
    ("replace", "store", R("store", 2, "Store (o_t, a_t, r_t, o_{t+1}, d_t, h_{t−1}) in D   (the recurrent state used to act is stored)")),
    ("replace", "sample", R("sample", 4, "Sample |B| sequences of length L;  h ← the stored state of the first step of each sequence")),
])
R2D2 = apply_ops(mark(STORED, set()), [
    ("replace", "params", R("params", 0, "Parameters : α, γ, sequence length L, burn-in m, n-step n, priority exponent α_p, mixing η, |B|   (single actor)")),
    ("replace", "memory", R("memory", 0, "Initialize a prioritized sequence replay memory D")),
    ("replace", "sample", R("sample", 4, "Sample sequences with P(i) ∝ p_i^α_p;  h ← stored state;  run the first m steps (burn-in) without gradient")),
    ("replace", "targets", R("targets", 4, "Double n-step targets on the remaining L steps:",
                             "y_t ← Σ_{k<n} γ^k r_{t+k} + γ^n Q(o_{t+n}, argmax_a Q(o_{t+n}, a; θ); θ_targ)   (cut at episode ends)")),
    ("insert_after", "grad_step", R("update_prio", 4, "p_i ← η max_t |δ_t| + (1 − η) mean_t |δ_t|")),
])
R2D3 = apply_ops(mark(R2D2, set()), [
    ("replace", "memory", R("memory", 0, "Initialize prioritized sequence memories D (agent) and D_demo (expert episodes, velocities hidden)")),
    ("replace", "sample", R("sample", 4, "Take each sequence from D_demo with probability ρ, otherwise from D (both prioritized);",
                            "h ← stored state (zeros for demonstrations);  burn-in m steps without gradient")),
])


def catalog():
    return {
        "POMDP DQN": (POMDP_DQN, "DQN Nature2015", "속도를 가린 관측으로 DQN (실패 기준)"),
        "DRQN Stack": (DRQN_STACK, "POMDP DQN", "최근 k개 관측을 쌓아 입력"),
        "DRQN": (DRQN, "POMDP DQN", "LSTM 순환 상태 + 순차 replay"),
        "DRQN Stored State": (STORED, "DRQN", "replay에 순환 상태 저장"),
        "R2D2": (R2D2, "DRQN Stored State", "저장 상태 + burn-in + n-step + 순차 PER (단일 actor)"),
        "R2D3": (R2D3, "R2D2", "R2D2 + 시연 replay"),
    }
