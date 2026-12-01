# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-02 (함수 근사 다리 · 모델 기반 기초) 의사코드. 형식은 pc_plain과 같다.
from __future__ import annotations

from pc_plain import P, R, QNET, apply_ops, mark
from pc_tabular import QL

# ---------------------------------------------------------------------- D14 상태 구간화 Q-Table
TABLE_Q_DISC = apply_ops(mark(QL, set()), [
    ("insert_after", "params", R("disc", 0, "Discretize: S ← index of the bin of each observation dimension (clipped to fixed bounds);",
                                 "for continuous actions use K evenly spaced action levels (A = level index)")),
    ("replace", "reset", R("reset", 1, "Observe o_1 and set S ← discretize(o_1)   (seed only at the first episode)")),
    ("replace", "execute", R("execute", 2, "Take action A, observe R, o' and d;  S' ← discretize(o')   (d = 1 only if terminal)")),
])

# ---------------------------------------------------------------------- D17 선형 함수 근사 (semi-gradient SARSA + 타일 코딩)
LINEAR_SARSA = [
    R("input", 0, "Input  : features x(s) ∈ {0, 1}^d from tile coding (n tilings, each a shifted grid); q̂(s, a, w) = w_aᵀ x(s)"),
    P("params", 0, "Parameters : step size α (divided by the number of tilings), ε schedule (decaying), discount γ, number of episodes M"),
    R("init", 0, "Initialize weights w_a ← 0 for every action a"),
    P("ep_loop", 0, "for episode = 1, M do"),
    P("reset", 1, "Initialize S (reset the environment; seed only at the first episode)"),
    P("select", 1, "Choose A from S using ε-greedy(q̂)"),
    P("t_loop", 1, "for each step of the episode (until S is terminal or truncated) do"),
    P("execute", 2, "Take action A, observe R, S' and d (d = 1 only if S' is terminal)"),
    P("next_a", 2, "Choose A' from S' using ε-greedy(q̂)"),
    R("update", 2, "w_A ← w_A + α [R + γ (1 − d) q̂(S', A', w) − q̂(S, A, w)] ∇q̂(S, A, w),   ∇q̂(S, A, w) = x(S)"),
    P("advance", 2, "S ← S',  A ← A'"),
    P("end_t", 1, "end for"),
    P("decay", 1, "Decay ε"),
    P("end_ep", 0, "end for"),
]

# ---------------------------------------------------------------------- E02 Deep SARSA
DEEP_SARSA = apply_ops(mark(QNET, set()), [
    ("replace", "select", R("select", 2, "A ← A' chosen at the previous step (at the first step: ε-greedy(Q(S, ·; θ)))")),
    ("insert_after", "observe", R("next_a", 2, "Choose A' from s_{t+1} using ε-greedy(Q(s_{t+1}, ·; θ))")),
    ("replace", "targets", R("targets", 2, "y ← r + γ (1 − d) Q(s', A'; θ)   (on-policy target: the action actually taken next)")),
])

# ---------------------------------------------------------------------- W00 MuJoCo 기초
MJ_BASICS = [
    P("input", 0, "Input  : MuJoCo environment (physics simulator), observation space, action space"),
    P("params", 0, "Parameters : number of steps N"),
    P("reset", 0, "Reset the environment and observe s_0"),
    P("t_loop", 0, "for t = 0, N − 1 do"),
    P("select", 1, "Sample a random action a_t ~ Uniform(action space)"),
    P("execute", 1, "Execute a_t; the simulator integrates the physics and returns s_{t+1}, r_t, terminated, truncated"),
    P("record", 1, "Record (s_t, a_t, r_t, s_{t+1}) and the state change Δs = s_{t+1} − s_t"),
    P("reset2", 1, "if terminated or truncated then reset the environment"),
    P("end_t", 0, "end for"),
    P("report", 0, "Report episode lengths, |Δs| per dimension, and the action–Δs correlation"),
]

# ---------------------------------------------------------------------- W01 Dynamics Model
DYN = [
    P("input", 0, "Input  : dynamics network f(s, a; θ) that predicts the state change Δs = s' − s"),
    P("params", 0, "Parameters : number of random transitions N, epochs E, minibatch size |B|, learning rate α"),
    P("collect", 0, "Collect D = {(s, a, s')} with random actions (reset when an episode ends); hold out 10% as D_test"),
    P("normalize", 0, "Compute mean and std of s, a and Δs on D_train; train on normalized values"),
    P("ep_loop", 0, "for epoch = 1, E do"),
    P("for_j", 1, "for each minibatch B ⊂ D_train do"),
    P("loss", 2, "L ← (1/|B|) Σ ‖f(s, a; θ) − Δs‖²"),
    P("grad_step", 2, "θ ← θ − α ∇_θ L"),
    P("end_j", 1, "end for"),
    P("eval", 1, "Evaluate the one-step MSE on D_test"),
    P("end_ep", 0, "end for"),
]
MULTISTEP = apply_ops(mark(DYN, set()), [
    ("insert_after", "end_ep", R("rollout", 0, "for each of K test start states do: replay a recorded random action sequence of length H")),
    ("insert_after", "rollout", R("predict", 1, "ŝ_{k+1} ← ŝ_k + f(ŝ_k, a_k; θ) (open loop, the model feeds its own predictions back)")),
    ("insert_after", "predict", R("error", 1, "e_k ← ‖ŝ_k − s_k‖² for k = 1 … H")),
    ("insert_after", "error", R("report", 0, "Report the mean error e_k for each horizon k (compounding error)")),
])

# ---------------------------------------------------------------------- W03 Model-based RL (random-shooting MPC)
MPC = [
    P("input", 0, "Input  : model f(s, a; θ) → (Δs, r̂, ĉ) predicting the state change, the reward and the termination logit"),
    P("params", 0, "Parameters : planning horizon H, number of candidate sequences N, prefill steps S, retrain interval U, γ"),
    P("prefill", 0, "Collect D with S random steps"),
    P("iter", 0, "while the step budget remains do   (one MPC episode per iteration)"),
    P("train", 1, "if at least U new steps were added: train f on D,  L = ‖Δŝ − Δs‖² + (r̂ − r)² + BCE(ĉ, d)   (normalized)"),
    P("reset", 1, "Reset the environment and observe s"),
    P("t_loop", 1, "for each step of the episode (until terminated or truncated) do"),
    P("sample", 2, "Sample N action sequences (a_1 … a_H) uniformly at random"),
    P("imagine", 2, "Roll each sequence through f from s: ŝ ← ŝ + Δŝ, score = Σ_k γ^k alive_k r̂_k,  alive_{k+1} = alive_k (1 − σ(ĉ_k))"),
    P("act", 2, "Execute the first action of the best sequence; observe r, s', d; store (s, a, r, s', d) in D"),
    P("advance", 2, "s ← s'"),
    P("end_t", 1, "end for"),
    P("end_iter", 0, "end for"),
]


def catalog():
    return {
        "Table Q-Learning (상태 구간화)": (TABLE_Q_DISC, "Q-Learning (Q-Table)", "연속 상태를 구간으로 나눠 Q-Table"),
        "Linear Function Approximation (semi-gradient SARSA / Q)": (LINEAR_SARSA, "SARSA", "타일 코딩 특징의 선형 가치, semi-gradient 갱신"),
        "Deep SARSA (Q-Network SARSA)": (DEEP_SARSA, "Q-Network", "목표를 max 대신 실제 다음 행동 Q로"),
        "MuJoCo 물리 기초": (MJ_BASICS, "-", "state + action → next state 관찰"),
        "Dynamics Model (1-step)": (DYN, "-", "(s, a) → Δs 지도 학습"),
        "Multi-step Prediction": (MULTISTEP, "Dynamics Model (1-step)", "H step open-loop rollout 누적 오차"),
        "Model-based RL (random-shooting MPC)": (MPC, "Dynamics Model (1-step) + Dyna-Q", "학습한 모델로 후보 행동열 평가, 첫 행동만 실행"),
    }
