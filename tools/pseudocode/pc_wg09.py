# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-09 (오프라인 RL) 의사코드 + Decision Transformer (WG-RL-10 L06)
"""모든 오프라인 알고리즘은 같은 뼈대를 쓴다: 학습 전에 고정 데이터셋 D를 한 번 모으고,
이후에는 D에서 minibatch만 뽑아 갱신한다(학습용 환경 상호작용 없음). 환경 실행은 평가에만 쓴다.
◀ = 기준(parent) 온라인 알고리즘 대비 바뀐 줄."""
from __future__ import annotations

from pc_plain import P, R

DATA = R("data", 0, "D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise",
         "(no environment interaction is used for learning after this line)")
G_LOOP = R("g_loop", 0, "for g = 1, G do   (gradient steps on the fixed dataset)")
SAMPLE = R("sample", 1, "Sample a random minibatch B = {(s, a, r, s', d)} from D")
EVAL = P("if_eval", 1, "every K steps: run the greedy policy in the environment (evaluation only, not stored)")
END_G = P("end_g", 0, "end for")
FINAL = P("final", 0, "Run the final policy for the evaluation episodes; the judgment uses their mean return")


def _wrap(head, body):
    return [DATA] + head + [G_LOOP, SAMPLE] + body + [EVAL, END_G, FINAL]


# ---------------------------------------------------------------------- J01 BCQ (기준 TD3)
BCQ = _wrap([
    R("input", 0, "Input  : conditional VAE G_ω(a | s), perturbation ξ_θ(s, a, Φ) ∈ [−Φ, Φ], critics Q_1, Q_2"),
    P("target", 0, "Target : ξ(s, a; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i"),
    R("params", 0, "Parameters : α, τ, γ, |B|, perturbation limit Φ, sampled actions n, soft clipped double-Q weight λ"),
], [
    R("vae_update", 1, "Update the VAE on ‖G_ω(s, a) − a‖² + ½ KL(N(μ, σ) ‖ N(0, I))"),
    R("targets", 1, "Decode n actions a'_k ~ G_ω(s'),  ã_k ← a'_k + ξ(s', a'_k; θ_targ)",
      "y ← r + γ (1 − d) max_k [λ min_i Q_i(s', ã_k; φ_targ,i) + (1 − λ) max_i Q_i(s', ã_k; φ_targ,i)]"),
    P("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2"),
    R("actor_update", 1, "Update ξ by gradient ascent on (1/|B|) Σ Q_1(s, a_G + ξ(s, a_G; θ)),  a_G ~ G_ω(s)"),
    P("soft_update", 1, "φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ"),
    R("act_rule", 1, "Policy: decode n actions from G_ω(s), perturb them, take argmax_k Q_1(s, ã_k)"),
])

# ---------------------------------------------------------------------- J02 Discrete BCQ (기준 BCQ)
DBCQ = _wrap([
    R("input", 0, "Input  : Q-network Q(s, a; θ), behavior classifier G_ω(a | s)"),
    R("target", 0, "Target : Q(s, a; θ_targ),  θ_targ ← θ   (hard update every C steps)"),
    R("params", 0, "Parameters : α, γ, |B|, threshold τ, target period C"),
], [
    R("vae_update", 1, "Update G_ω on the cross-entropy − log G_ω(a | s)   (behavior cloning of the dataset actions)"),
    R("allowed", 1, "Allowed actions A(s') = {a' : G_ω(a' | s') / max_â G_ω(â | s') > τ}"),
    R("targets", 1, "y ← r + γ (1 − d) Q(s', argmax_{a' ∈ A(s')} Q(s', a'; θ); θ_targ)"),
    R("critic_update", 1, "Update Q on the Huber loss of Q(s, a; θ) − y"),
    R("hard_update", 1, "every C steps: θ_targ ← θ"),
    R("act_rule", 1, "Policy: a = argmax_{a ∈ A(s)} Q(s, a; θ)"),
])

# ---------------------------------------------------------------------- J03 CQL (기준 SAC)
SAC_HEAD = [
    P("input", 0, "Input  : stochastic policy π(a | s; θ),  a = tanh(u),  u ~ N(μ_θ(s), σ_θ(s));  critics Q_1, Q_2"),
    P("target", 0, "Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)"),
]
SAC_TARGET = P("targets", 1, "ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]")
SAC_ACTOR = P("actor_update", 1, "Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)")
SAC_ALPHA = P("alpha_update", 1, "Update the temperature on − log α · (log π(ã | s) + H_target)")
SAC_SOFT = P("soft_update", 1, "φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)")
CQL = _wrap(SAC_HEAD + [
    R("params", 0, "Parameters : SAC parameters (α_θ, α_φ, τ, γ, |B|, learned α) + conservative weight α_CQL, sampled actions n"),
], [
    SAC_TARGET,
    R("cql_term", 1, "R_i ← log Σ_{a ∈ {uniform, π(s), π(s')}} exp(Q_i(s, a; φ_i) − log q(a)) − Q_i(s, a_D; φ_i)",
      "(n actions from each proposal q, importance-corrected; a_D = dataset action)"),
    R("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)² + α_CQL R_i,  i = 1, 2"),
    SAC_ACTOR, SAC_ALPHA, SAC_SOFT,
])

# ---------------------------------------------------------------------- J04 CRR (기준 DDPG)
CRR = _wrap([
    R("input", 0, "Input  : stochastic policy π(a | s; θ) (tanh-Gaussian), critic Q(s, a; φ)"),
    R("target", 0, "Target : Q(s, a; φ_targ),  φ_targ ← φ"),
    R("params", 0, "Parameters : α_θ, α_φ, τ, γ, |B|, sampled actions m, temperature β, weight clip w_max"),
], [
    R("targets", 1, "y ← r + γ (1 − d) (1/m) Σ_k Q(s', a'_k; φ_targ),  a'_k ~ π(· | s')"),
    P("critic_update", 1, "Update the critic by one gradient descent step on (1/|B|) Σ (Q(s, a; φ) − y)²"),
    R("advantage", 1, "A(s, a) ← Q(s, a; φ) − (1/m) Σ_k Q(s, a_k; φ),  a_k ~ π(· | s)"),
    R("actor_update", 1, "Update the actor on − (1/|B|) Σ min(exp(A(s, a) / β), w_max) log π(a | s; θ)   (a = dataset action)"),
    R("soft_update", 1, "φ_targ ← τ φ + (1 − τ) φ_targ"),
])

# ---------------------------------------------------------------------- J05 EDAC (기준 SAC)
EDAC = _wrap([
    R("input", 0, "Input  : stochastic policy π(a | s; θ),  a = tanh(u),  u ~ N(μ_θ(s), σ_θ(s));  critics Q_1 … Q_N"),
    P("target", 0, "Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)"),
    R("params", 0, "Parameters : SAC parameters + ensemble size N, diversity weight η"),
], [
    R("targets", 1, "ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_{i ≤ N} Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]"),
    R("diversity", 1, "g_i ← ∇_a Q_i(s, a; φ_i) at the dataset action;  ES ← (1/(N − 1)) Σ_{i ≠ j} cos(g_i, g_j)"),
    R("critic_update", 1, "Update all critics on (1/|B|) Σ_i (Q_i(s, a; φ_i) − y)² + η ES"),
    R("actor_update", 1, "Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_{i ≤ N} Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)"),
    SAC_ALPHA, SAC_SOFT,
])

# ---------------------------------------------------------------------- J06 MCQ (기준 SAC)
MCQ = _wrap(SAC_HEAD + [
    R("params", 0, "Parameters : SAC parameters + behavior CVAE μ_ω, in-distribution weight λ, sampled actions n"),
], [
    R("vae_update", 1, "Update the CVAE μ_ω on ‖μ_ω(s, a) − a‖² + ½ KL   (behavior model of D)"),
    SAC_TARGET,
    R("pseudo", 1, "OOD actions a_o ~ π(· | x) for x ∈ {s, s'};  pseudo target q_o ← max_{k ≤ n} min_i Q_i(x, â_k; φ_i),  â_k ~ μ_ω(x)"),
    R("critic_update", 1, "Update both critics on λ (Q_i(s, a; φ_i) − y)² + (1 − λ) (Q_i(x, a_o; φ_i) − q_o)²,  i = 1, 2"),
    SAC_ACTOR, SAC_ALPHA, SAC_SOFT,
])

# ---------------------------------------------------------------------- J07 PLAS (기준 BCQ)
PLAS = [
    DATA,
    R("input", 0, "Input  : conditional VAE (encoder E_ω, decoder D_ω), latent policy z = z_max tanh(π_θ(s)), critics Q_1, Q_2"),
    P("target", 0, "Target : π(s; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i"),
    R("params", 0, "Parameters : α, τ, γ, |B|, latent limit z_max, VAE pre-training steps V, double-Q weight λ, policy_update_freq d"),
    R("vae_pre", 0, "Train the VAE on D for V steps, then keep it fixed"),
    G_LOOP, SAMPLE,
    R("targets", 1, "a' ← D_ω(s', π(s'; θ_targ)),   y ← r + γ (1 − d) [λ min_i Q_i(s', a'; φ_targ,i) + (1 − λ) max_i Q_i(s', a'; φ_targ,i)]"),
    P("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2"),
    R("if_delay", 1, "if g mod d = 0 then"),
    R("actor_update", 2, "Update the latent policy by gradient ascent on (1/|B|) Σ Q_1(s, D_ω(s, π(s; θ)))"),
    R("soft_update", 2, "φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ"),
    R("end_delay", 1, "end if"),
    R("act_rule", 1, "Policy: a = D_ω(s, π(s; θ))   (actions stay on the support of the VAE decoder)"),
    EVAL, END_G, FINAL,
]

# ---------------------------------------------------------------------- J08 PRDC (기준 TD3)
PRDC = _wrap([
    P("input", 0, "Input  : actor μ(s; θ), critics Q_1(s, a; φ_1), Q_2(s, a; φ_2)"),
    P("target", 0, "Target : μ(s; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i"),
    R("params", 0, "Parameters : TD3 parameters (α_θ, α_φ, τ, γ, |B|, σ, c, d) + state weight β, actor weight α_Q"),
    R("keys", 0, "K ← {(β s_D, a_D)} for every dataset pair   (nearest-neighbour index)"),
], [
    P("targets", 1, "ã ← clip(μ(s'; θ_targ) + clip(ε, −c, c), a_low, a_high),   y ← r + γ (1 − d) min_i Q_i(s', ã; φ_targ,i)"),
    P("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2"),
    R("if_delay", 1, "if g mod d = 0 then"),
    R("nearest", 2, "â ← action part of argmin_{(βs_D, a_D) ∈ K} ‖(β s, μ(s; θ)) − (β s_D, a_D)‖   (nearest dataset point)"),
    R("actor_update", 2, "Update the actor on − λ (1/|B|) Σ Q_1(s, μ(s; θ)) + (1/|B|) Σ ‖μ(s; θ) − â‖²,   λ = α_Q / mean |Q_1|"),
    R("soft_update", 2, "φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ"),
    R("end_delay", 1, "end if"),
])

# ---------------------------------------------------------------------- J09 IQL (기준 SAC)
IQL = _wrap([
    R("input", 0, "Input  : value network V(s; ψ), critics Q_1, Q_2, policy π(a | s; θ) (tanh-Gaussian)"),
    P("target", 0, "Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)"),
    R("params", 0, "Parameters : α, τ, γ, |B|, expectile κ, inverse temperature β, weight clip w_max"),
], [
    R("v_update", 1, "Update V on (1/|B|) Σ |κ − 1(u < 0)| u²,   u = min_i Q_i(s, a; φ_targ,i) − V(s; ψ)   (expectile regression)"),
    R("targets", 1, "y ← r + γ (1 − d) V(s'; ψ)   (no action is sampled outside the dataset)"),
    P("critic_update", 1, "Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2"),
    R("actor_update", 1, "Update the policy on − (1/|B|) Σ min(exp(β (min_i Q_i(s, a; φ_targ,i) − V(s))), w_max) log π(a | s; θ)"),
    SAC_SOFT,
])

# ---------------------------------------------------------------------- L06 Decision Transformer (기준 없음)
DT = [
    DATA,
    P("input", 0, "Input  : causal Transformer over the token sequence (R̂_1, s_1, a_1, …, R̂_t, s_t, a_t), context length K"),
    P("params", 0, "Parameters : α, |B|, K, return scale, target return R_target"),
    P("rtg", 0, "Return-to-go R̂_t ← Σ_{t' ≥ t} r_{t'} for every step of every episode in D"),
    G_LOOP,
    P("seq_sample", 1, "Sample |B| segments of K consecutive steps (R̂, s, a, t) from D   (left-padded and masked at episode starts)"),
    P("predict", 1, "â_t ← head(Transformer(tokens)_{s_t})   (the action is predicted from the state token)"),
    P("loss", 1, "Update on cross-entropy(â_t, a_t) (discrete) or ‖â_t − a_t‖² (continuous), padded steps masked"),
    EVAL, END_G,
    P("final", 0, "Run the final policy for the evaluation episodes with R̂_1 = R_target and R̂_{t+1} = R̂_t − r_t; the judgment uses their mean return"),
]


def catalog():
    return {
        "BCQ": (BCQ, "TD3", "생성 모델(VAE)로 데이터 근처 행동만 + perturbation"),
        "Discrete BCQ": (DBCQ, "BCQ", "이산 행동: 행동 확률 임계값으로 제약"),
        "CQL": (CQL, "SAC", "데이터 밖 행동의 Q를 낮추는 보수적 정규화"),
        "CRR": (CRR, "DDPG", "advantage 가중 회귀로 정책 학습"),
        "EDAC": (EDAC, "SAC", "Q 앙상블 + 앙상블 다양화 정규화"),
        "MCQ": (MCQ, "SAC", "OOD 행동에 의사(pseudo) Q 목표 (mildly conservative)"),
        "PLAS": (PLAS, "BCQ", "VAE 잠재 행동 공간에서 정책 학습"),
        "PRDC": (PRDC, "TD3", "데이터셋 행동과의 거리 정규화(최근접 탐색)"),
        "IQL (Implicit Q-Learning)": (IQL, "SAC", "expectile 회귀로 데이터 안에서만 가치 학습"),
        "Decision Transformer": (DT, "-", "반환 조건부 sequence 모델링 (오프라인)"),
    }
