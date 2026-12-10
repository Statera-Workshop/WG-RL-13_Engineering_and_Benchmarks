# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-09 오프라인 RL (J01-J09) + Decision Transformer (WG-RL-10 L06) 템플릿
"""모든 파일이 같은 고정 데이터셋 생성기를 쓴다 (같은 시드 → 같은 데이터셋 → 알고리즘끼리 공정 비교).
관문(PROCESS.md 4장): 같은 데이터셋에서 BC 기준선과 비교, 데이터 수집 정책 대비 비율.
→ 각 파일이 의사코드 밖에서 BC 기준선을 함께 학습·평가해 summary.json에 넣는다."""

OFFLINE = '''

# ======================================================================
# 고정 데이터셋 D (의사코드 D): 무작위 정책 · 규칙 정책 · 잡음 섞은 규칙 정책의 episode를 1/3씩
# ======================================================================
_env = make_env()
DISCRETE = isinstance(_env.action_space, gym.spaces.Discrete)
_env.close()
#@if game == "hc"
# 규칙 정책 = 손으로 맞춘 개방 루프 사인파 보행 (시간 t만 사용). 측정 평균 약 1,600 (시드 10-17).
GAIT_PERIOD = 12
GAIT_PHASE = np.array([4.96, 0.14, 3.87, 1.57, 5.69, 3.08], dtype=np.float32)
GAIT_AMP = np.array([0.84, 0.88, 1.00, 0.99, 0.94, 0.85], dtype=np.float32)
#@endif
#@if game == "fl"


def optimal_policy_fl(env, gamma=0.99, theta=1e-10):
    """규칙 정책 = 모델(P)로 구한 최적 정책 (value iteration)."""
    P, nS, nA = env.unwrapped.P, env.observation_space.n, env.action_space.n
    V = np.zeros(nS)
    q = lambda s, a: sum(p * (r + gamma * (0.0 if d else V[s2])) for p, s2, r, d in P[s][a])
    while True:
        delta = 0.0
        for s in range(nS):
            v, V[s] = V[s], max(q(s, a) for a in range(nA))
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            return np.array([int(np.argmax([q(s, a) for a in range(nA)])) for s in range(nS)])
#@endif


def rule_action(env, s, t):
#@if game == "mcc"
    """MountainCarContinuous: 속도 방향으로 최대 가속 (WG-RL-08 v_gt0 규칙, 평균 약 92)."""
    return np.array([1.0 if float(s[1]) > 0 else -1.0], dtype=np.float32)
#@elif game == "mc"
    """MountainCar: 속도 방향으로 가속, 정지 상태면 골짜기 바닥 기준 (WG-RL-08 x_start 규칙, 평균 약 −113)."""
    x, v = float(s[0]), float(s[1])
    right = x < -np.pi / 6 if v == 0.0 else v > 0
    return 2 if right else 0
#@elif game == "fl"
    """FrozenLake: 최적 정책."""
    if not hasattr(rule_action, "pi"):
        rule_action.pi = optimal_policy_fl(env)
    return int(rule_action.pi[int(s)])
#@else
    """HalfCheetah: 사인파 보행."""
    return np.clip(GAIT_AMP * np.sin(2 * np.pi * t / GAIT_PERIOD + GAIT_PHASE), -1, 1).astype(np.float32)
#@endif


def behavior_action(kind, env, s, t, rng, cfg):
    """kind 0 = 무작위, 1 = 규칙, 2 = 잡음 섞은 규칙."""
    if kind == 0:
        return env.action_space.sample()
    a = rule_action(env, s, t)
    if kind == 1:
        return a
    if DISCRETE:
        return env.action_space.sample() if rng.random() < cfg["noise_eps"] else a
    return np.clip(a + cfg["noise_sigma"] * rng.standard_normal(a.shape), -1, 1).astype(np.float32)


def collect_dataset(n_episodes, seed, cfg):
    """의사코드 D. 반환: transition 배열 + episode별 (시작 위치, 길이, 반환, 종류)."""
    env = make_env()
    env.action_space.seed(seed + 30_000)
    rng = np.random.default_rng(seed + 30_000)
    obs, act, rew, nxt, done, eps = [], [], [], [], [], []
    for k in range(n_episodes):
        kind = k % 3
        s, _ = env.reset(seed=seed + 30_000 + k)
        start, ret, t = len(obs), 0.0, 0
        while True:
            a = behavior_action(kind, env, s, t, rng, cfg)
            s2, r, terminated, truncated, _ = env.step(a)
            obs.append(s)
            act.append(a)
            rew.append(float(r))
            nxt.append(s2)
            done.append(float(terminated))
            ret += float(r)
            t += 1
            s = s2
            if terminated or truncated:
                break
        eps.append((start, t, ret, kind))
    env.close()
    data = dict(obs=np.asarray(obs), act=np.asarray(act), rew=np.asarray(rew, dtype=np.float32),
                next_obs=np.asarray(nxt), done=np.asarray(done, dtype=np.float32))
    if not DISCRETE:
        data["act"] = data["act"].astype(np.float32).reshape(len(obs), -1)
    return data, eps


# ======================================================================
# 신경망 정의 (의사코드 Input). 연속 관측은 데이터셋 평균·표준편차로 정규화, 행동은 [-1, 1]
# ======================================================================
class DataEncoder(nn.Module):
    def __init__(self, space, data_obs):
        super().__init__()
        self.discrete_obs = isinstance(space, gym.spaces.Discrete)
        if self.discrete_obs:
            self.n = int(space.n)
            self.out_dim = self.n
        else:
            x = torch.as_tensor(data_obs, dtype=torch.float32)
            self.register_buffer("mean", x.mean(0))
            self.register_buffer("std", x.std(0) + 1e-3)
            self.out_dim = int(space.shape[0])

    def forward(self, x):
        if self.discrete_obs:
            return F.one_hot(x.long().view(-1), self.n).float()
        return (x.float() - self.mean) / self.std


def mlp(i, o, h, n_hidden=2):
    layers, d = [], i
    for _ in range(n_hidden):
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class QNet(nn.Module):
    """연속 행동: Q(s, a) 스칼라.  이산 행동: Q(s, ·) 벡터."""

    def __init__(self, enc, act_dim, hidden, discrete=False):
        super().__init__()
        self.enc, self.discrete = enc, discrete
        self.body = mlp(enc.out_dim + (0 if discrete else act_dim), act_dim if discrete else 1, hidden)

    def forward(self, x, a=None):
        if self.discrete:
            return self.body(self.enc(x))
        return self.body(torch.cat([self.enc(x), a], dim=-1)).squeeze(-1)
#@if method in ("cql", "crr", "edac", "mcq", "iql")


class GaussianActor(nn.Module):
    """tanh-Gaussian 정책 π(a|s;θ)."""

    def __init__(self, enc, act_dim, hidden):
        super().__init__()
        self.enc = enc
        self.body = mlp(enc.out_dim, 2 * act_dim, hidden)

    def dist(self, x):
        mu, log_std = self.body(self.enc(x)).chunk(2, dim=-1)
        return mu, log_std.clamp(-5, 2)

    def forward(self, x):
        """반환: (표본 a, log π(a|s), 평균 행동 tanh(μ))."""
        mu, log_std = self.dist(x)
        u = mu + log_std.exp() * torch.randn_like(mu)
        return torch.tanh(u), self._logp(mu, log_std, u), torch.tanh(mu)

    def log_prob(self, x, a):
        """데이터셋 행동 a의 log π(a|s) (|a| = 1 근처는 0.999로 자름)."""
        mu, log_std = self.dist(x)
        u = torch.atanh(a.clamp(-0.999, 0.999))
        return self._logp(mu, log_std, u)

    @staticmethod
    def _logp(mu, log_std, u):
        logp = (-0.5 * ((u - mu) / log_std.exp()) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        return logp - (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)      # tanh 보정
#@endif
#@if method in ("bcq", "mcq", "plas")


class VAE(nn.Module):
    """조건부 VAE G_ω(a|s): encoder (s, a) → z,  decoder (s, z) → a ∈ [-1, 1]."""

    def __init__(self, enc, act_dim, hidden, latent_dim, max_latent=None):
        super().__init__()
        self.enc, self.latent_dim, self.max_latent = enc, latent_dim, max_latent
        self.e = mlp(enc.out_dim + act_dim, 2 * latent_dim, hidden)
        self.d = mlp(enc.out_dim + latent_dim, act_dim, hidden)

    def forward(self, x, a):
        h = self.enc(x)
        mean, log_std = self.e(torch.cat([h, a], -1)).chunk(2, -1)
        log_std = log_std.clamp(-4, 15)
        z = mean + log_std.exp() * torch.randn_like(mean)
        return torch.tanh(self.d(torch.cat([h, z], -1))), mean, log_std

    def decode(self, x, z=None):
        h = self.enc(x)
        if z is None:
            z = torch.randn(h.shape[0], self.latent_dim, device=h.device).clamp(-0.5, 0.5)
        return torch.tanh(self.d(torch.cat([h, z], -1)))

    def loss(self, x, a):
        recon, mean, log_std = self(x, a)
        kl = -0.5 * (1 + 2 * log_std - mean ** 2 - (2 * log_std).exp()).sum(-1).mean()
        return F.mse_loss(recon, a) + 0.5 * kl
#@endif
#@if method == "bcq"


class Perturb(nn.Module):
    """ξ_θ(s, a, Φ): a + Φ tanh(f(s, a)), [-1, 1]로 자름."""

    def __init__(self, enc, act_dim, hidden, phi):
        super().__init__()
        self.enc, self.phi = enc, phi
        self.body = mlp(enc.out_dim + act_dim, act_dim, hidden)

    def forward(self, x, a):
        return (a + self.phi * torch.tanh(self.body(torch.cat([self.enc(x), a], -1)))).clamp(-1, 1)
#@endif
#@if method in ("plas", "prdc")


class DetActor(nn.Module):
    """결정적 출력 tanh(f(s)) × scale (PLAS: 잠재 z, PRDC: 행동)."""

    def __init__(self, enc, out_dim, hidden, scale=1.0):
        super().__init__()
        self.enc, self.scale = enc, scale
        self.body = mlp(enc.out_dim, out_dim, hidden)

    def forward(self, x):
        return self.scale * torch.tanh(self.body(self.enc(x)))
#@endif
#@if method == "dt"


class DecisionTransformer(nn.Module):
    """토큰 (R̂_t, s_t, a_t)를 차례로 넣는 GPT식 인과 Transformer. 행동은 상태 토큰의 출력에서 예측."""

    def __init__(self, enc, act_dim, d_model, n_layer, n_head, max_len, discrete):
        super().__init__()
        self.enc, self.discrete, self.act_dim, self.n_head = enc, discrete, act_dim, n_head
        self.emb_t = nn.Embedding(max_len + 1, d_model)
        self.emb_r = nn.Linear(1, d_model)
        self.emb_s = nn.Linear(enc.out_dim, d_model)
        self.emb_a = nn.Embedding(act_dim, d_model) if discrete else nn.Linear(act_dim, d_model)
        self.ln = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_head, 4 * d_model, dropout=0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layer, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, act_dim)

    def forward(self, rtg, obs, act, ts, pad):
        """rtg (B,K,1), obs (B,K,...), act (B,K[,A]), ts (B,K), pad (B,K) True = 빈 칸. 반환: (B,K,A)."""
        B, K = ts.shape
        e_t = self.emb_t(ts)
        e_s = self.emb_s(self.enc(obs.reshape(B * K, *obs.shape[2:])).view(B, K, -1)) + e_t
        e_r = self.emb_r(rtg) + e_t
        e_a = (self.emb_a(act.long()) if self.discrete else self.emb_a(act)) + e_t
        x = self.ln(torch.stack([e_r, e_s, e_a], dim=2).reshape(B, 3 * K, -1))
        L = 3 * K
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        blocked = causal[None] | pad.repeat_interleave(3, dim=1)[:, None, :]          # 빈 칸 key는 가림
        blocked = blocked & ~torch.eye(L, dtype=torch.bool, device=x.device)[None]     # 자기 자신은 허용 (NaN 방지)
        h = self.tf(x, mask=blocked.repeat_interleave(self.n_head, dim=0))
        out = self.head(h.reshape(B, K, 3, -1)[:, :, 1])
        return out if self.discrete else torch.tanh(out)
#@endif


class OfflineRecorder(Recorder):
    """summary.json에 관문 값(데이터 수집 정책·BC 기준선·정규화 점수)을 더한다."""
    extra = {}

    def close(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            super().close()
        path = os.path.join(self.out_dir, "summary.json")
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
        summary.update(self.extra)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print("[offline] " + ", ".join(f"{k}={v}" for k, v in self.extra.items()), flush=True)
        print(buf.getvalue(), end="", flush=True)


# ======================================================================
# train(): 의사코드 순서 (예산 total_steps = gradient step 수, 환경 step이 아님)
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    quick = total_steps <= 5000
    if quick:                                     # 의사코드 밖: smoke 등 짧은 실행은 데이터·평가를 줄인다
        cfg.update(data_episodes=6, eval_runs=2, eval_episodes=1, bc_steps=200, vae_steps=200, eval_interval=1000)
        print("[quick] small budget: dataset, BC baseline and evaluation are reduced", flush=True)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    device = pick_device(device)
    rec = OfflineRecorder(out_dir, name, seed)
    B, gamma, tau = cfg["batch_size"], cfg["gamma"], cfg.get("tau", 0.005)
    act_dim = int(env.action_space.n) if DISCRETE else int(env.action_space.shape[0])

    # [PC:data] fixed dataset D
    data, eps = collect_dataset(cfg["data_episodes"], seed, cfg)
    N = len(data["rew"])
    kind_ret = [float(np.mean([e[2] for e in eps if e[3] == k])) for k in range(3)]
    print(f"[data] transitions={N} episodes={len(eps)} return random={kind_ret[0]:.2f} rule={kind_ret[1]:.2f} "
          f"noisy={kind_ret[2]:.2f} mean={np.mean([e[2] for e in eps]):.2f}", flush=True)
    T = {k: to_t(v, device, torch.long if (k == "act" and DISCRETE) or (k in ("obs", "next_obs") and v.dtype.kind == "i")
                 else torch.float32) for k, v in data.items()}

    def batch(n=B):
        i = torch.as_tensor(rng.integers(0, N, size=n), device=device)
        return T["obs"][i], T["act"][i], T["rew"][i], T["next_obs"][i], T["done"][i]

    def soft(net, targ):
        with torch.no_grad():
            for p, pt in zip(net.parameters(), targ.parameters()):
                pt.mul_(1 - tau).add_(tau * p)

    def copy_of(net):
        import copy
        t = copy.deepcopy(net)
        for p in t.parameters():
            p.requires_grad_(False)
        return t

    enc = DataEncoder(env.observation_space, data["obs"]).to(device)
    H = cfg["hidden"]
#@if method == "bcq"
    # [PC:input] VAE, perturbation, twin critics
    vae = VAE(enc, act_dim, H, 2 * act_dim).to(device)
    actor = Perturb(enc, act_dim, H, cfg["phi"]).to(device)
    q1, q2 = QNet(enc, act_dim, H).to(device), QNet(enc, act_dim, H).to(device)
    # [PC:target] target networks
    actor_t, q1_t, q2_t = copy_of(actor), copy_of(q1), copy_of(q2)
    # [PC:params] parameters
    opt_v = optim.Adam(vae.parameters(), lr=cfg["lr"])
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr"])
    opt_q = optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=cfg["lr"])
    n_s, lam = cfg["n_sample"], cfg["lambda_q"]

    @torch.no_grad()
    def policy(s):
        x = to_t([s], device).repeat(n_s, 1)
        a = actor(x, vae.decode(x))
        return a[q1(x, a).argmax()].cpu().numpy()
#@elif method == "dbcq"
    # [PC:input] Q-network and behavior classifier
    q = QNet(enc, act_dim, H, discrete=True).to(device)
    imt = QNet(enc, act_dim, H, discrete=True).to(device)
    # [PC:target] target network
    q_t = copy_of(q)
    # [PC:params] parameters
    opt_q = optim.Adam(q.parameters(), lr=cfg["lr"])
    opt_i = optim.Adam(imt.parameters(), lr=cfg["lr"])

    def allowed_argmax(qv, logits):
        p = logits.softmax(-1)
        ok = p / p.max(-1, keepdim=True).values > cfg["bcq_threshold"]
        return qv.masked_fill(~ok, -1e9).argmax(-1)

    @torch.no_grad()
    def policy(s):
        x = to_t([s], device)
        return int(allowed_argmax(q(x), imt(x))[0])
#@elif method == "crr"
    # [PC:input] tanh-Gaussian policy and critic
    actor = GaussianActor(enc, act_dim, H).to(device)
    qn = QNet(enc, act_dim, H).to(device)
    # [PC:target] target critic
    q_t = copy_of(qn)
    # [PC:params] parameters
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_q = optim.Adam(qn.parameters(), lr=cfg["lr_critic"])
    m = cfg["n_sample"]

    @torch.no_grad()
    def policy(s):
        return actor(to_t([s], device))[2][0].cpu().numpy()
#@elif method in ("cql", "edac", "mcq")
#@if method == "edac"
    # [PC:input] tanh-Gaussian policy and an ensemble of N critics
    qs = nn.ModuleList([QNet(enc, act_dim, H) for _ in range(cfg["n_critics"])]).to(device)
#@else
    # [PC:input] tanh-Gaussian policy and twin critics
    qs = nn.ModuleList([QNet(enc, act_dim, H) for _ in range(2)]).to(device)
#@endif
    actor = GaussianActor(enc, act_dim, H).to(device)
    # [PC:target] target critics
    qs_t = copy_of(qs)
    # [PC:params] parameters
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_q = optim.Adam(qs.parameters(), lr=cfg["lr_critic"])
    log_alpha = torch.zeros(1, device=device, requires_grad=True)
    opt_al = optim.Adam([log_alpha], lr=cfg["lr_actor"])
    h_target = -float(act_dim)
#@if method == "mcq"
    vae = VAE(enc, act_dim, H, 2 * act_dim).to(device)
    opt_v = optim.Adam(vae.parameters(), lr=cfg["lr_critic"])
#@endif

    def q_all(nets, x, a):
        return torch.stack([qn(x, a) for qn in nets])          # (n_critics, B)

    @torch.no_grad()
    def policy(s):
        return actor(to_t([s], device))[2][0].cpu().numpy()
#@elif method == "plas"
    # [PC:input] VAE, latent policy, twin critics
    vae = VAE(enc, act_dim, H, 2 * act_dim).to(device)
    actor = DetActor(enc, 2 * act_dim, H, scale=cfg["max_latent"]).to(device)
    q1, q2 = QNet(enc, act_dim, H).to(device), QNet(enc, act_dim, H).to(device)
    # [PC:target] target networks
    actor_t, q1_t, q2_t = copy_of(actor), copy_of(q1), copy_of(q2)
    # [PC:params] parameters
    opt_v = optim.Adam(vae.parameters(), lr=cfg["lr_critic"])
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_q = optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=cfg["lr_critic"])
    lam = cfg["lambda_q"]

    @torch.no_grad()
    def policy(s):
        x = to_t([s], device)
        return vae.decode(x, actor(x))[0].cpu().numpy()
#@elif method == "prdc"
    # [PC:input] actor and twin critics
    actor = DetActor(enc, act_dim, H).to(device)
    q1, q2 = QNet(enc, act_dim, H).to(device), QNet(enc, act_dim, H).to(device)
    # [PC:target] target networks
    actor_t, q1_t, q2_t = copy_of(actor), copy_of(q1), copy_of(q2)
    # [PC:params] parameters
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    opt_q = optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=cfg["lr_critic"])
    # [PC:keys] nearest-neighbour keys
    with torch.no_grad():
        keys = torch.cat([cfg["beta"] * enc(T["obs"]), T["act"]], dim=-1)

    def nearest_action(x, a):
        query = torch.cat([cfg["beta"] * enc(x), a], dim=-1)
        best_d = torch.full((query.shape[0],), float("inf"), device=device)
        best_i = torch.zeros(query.shape[0], dtype=torch.long, device=device)
        for c in range(0, N, 16_384):            # 메모리를 아끼려고 나눠서 거리 계산
            d, i = torch.cdist(query, keys[c:c + 16_384]).min(dim=1)
            better = d < best_d
            best_d, best_i = torch.where(better, d, best_d), torch.where(better, i + c, best_i)
        return T["act"][best_i]

    @torch.no_grad()
    def policy(s):
        return actor(to_t([s], device))[0].cpu().numpy()
#@elif method == "iql"
    # [PC:input] value network, twin critics, policy
    vnet = QNet(enc, 0, H).to(device)
    qs = nn.ModuleList([QNet(enc, act_dim, H) for _ in range(2)]).to(device)
    actor = GaussianActor(enc, act_dim, H).to(device)
    # [PC:target] target critics
    qs_t = copy_of(qs)
    # [PC:params] parameters
    opt_v = optim.Adam(vnet.parameters(), lr=cfg["lr_critic"])
    opt_q = optim.Adam(qs.parameters(), lr=cfg["lr_critic"])
    opt_a = optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
    no_act = torch.zeros(B, 0, device=device)

    @torch.no_grad()
    def policy(s):
        return actor(to_t([s], device))[2][0].cpu().numpy()
#@elif method == "dt"
    # [PC:input] causal Transformer, context K
    K, scale = cfg["context"], cfg["return_scale"]
    max_len = int(env.spec.max_episode_steps)
    model = DecisionTransformer(enc, act_dim, cfg["d_model"], cfg["n_layer"], cfg["n_head"], max_len, DISCRETE).to(device)
    # [PC:params] parameters
    opt = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    r_target = cfg["target_return"]
    # [PC:rtg] returns-to-go
    rtg = np.zeros(N, dtype=np.float32)
    ts = np.zeros(N, dtype=np.int64)
    for start, length, _, _ in eps:
        r = data["rew"][start:start + length]
        rtg[start:start + length] = np.cumsum(r[::-1])[::-1]
        ts[start:start + length] = np.arange(length)
    T["rtg"], T["ts"] = to_t(rtg / scale, device), to_t(ts, device, torch.long)
    ep_start = np.concatenate([[e[0]] * e[1] for e in eps]).astype(np.int64)

    def segments(n):
        """끝 위치 j를 뽑아 [j-K+1, j] 구간. episode 시작 앞은 왼쪽 padding."""
        j = rng.integers(0, N, size=n)
        idx = j[:, None] + np.arange(-K + 1, 1)[None, :]
        pad = idx < ep_start[j][:, None]
        idx = torch.as_tensor(np.where(pad, j[:, None], idx), device=device)
        pad = torch.as_tensor(pad, device=device)
        return T["rtg"][idx].unsqueeze(-1), T["obs"][idx], T["act"][idx], T["ts"][idx], pad

    def make_dt_policy():
        """상태를 가진 정책: 최근 K step의 (R̂, s, a, t)를 들고 다닌다."""
        hist = dict(r=[], s=[], a=[], t=[])
        state = dict(R=r_target / scale, last_r=None)

        @torch.no_grad()
        def act(s, r_prev=None):
            if r_prev is not None:
                state["R"] -= r_prev / scale
            hist["r"].append(state["R"])
            hist["s"].append(s)
            hist["a"].append(0 if DISCRETE else np.zeros(act_dim, dtype=np.float32))
            hist["t"].append(min(len(hist["t"]), max_len))
            sl = slice(-K, None)
            r_ = to_t(hist["r"][sl], device).view(1, -1, 1)
            s_ = to_t(np.asarray(hist["s"][sl]), device, torch.long if enc.discrete_obs else torch.float32).unsqueeze(0)
            a_ = to_t(np.asarray(hist["a"][sl]), device, torch.long if DISCRETE else torch.float32).unsqueeze(0)
            t_ = to_t(hist["t"][sl], device, torch.long).unsqueeze(0)
            out = model(r_, s_, a_, t_, torch.zeros_like(t_, dtype=torch.bool))[0, -1]
            a = int(out.argmax()) if DISCRETE else out.cpu().numpy().astype(np.float32)
            hist["a"][-1] = a
            return a
        return act
#@endif

    def run_episodes(make_policy, n, start_seed, label=False):
        """정책 실행 (평가만, 데이터에 넣지 않음). make_policy()는 episode마다 새 정책(DT는 상태가 있음)."""
        rets, total = [], 0
        for k in range(n):
            pol = make_policy()
            s, _ = env.reset(seed=start_seed + k)
            ret, length, r = 0.0, 0, None
            while True:
                a = pol(s, r) if method_is_dt else pol(s)
                s, r, terminated, truncated, _ = env.step(a)
                ret += float(r)
                length += 1
                total += 1
                if terminated or truncated:
                    break
            rets.append(ret)
            if label:
                rec.episode(total, ret, length, is_success(terminated, r))
        return float(np.mean(rets))
#@if method == "dt"
    method_is_dt = True
    make_policy = make_dt_policy
#@else
    method_is_dt = False
    make_policy = lambda: policy
#@endif
#@if method == "plas"

    # [PC:vae_pre] VAE pre-training
    for v in range(cfg["vae_steps"]):
        s, a, _, _, _ = batch()
        loss_v = vae.loss(s, a)
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
    print(f"[vae] pre-trained {cfg['vae_steps']} steps loss={loss_v.detach().item():.4f}", flush=True)
#@endif

    t0 = time.time()
    # [PC:g_loop] gradient steps on the fixed dataset
    for g in range(1, total_steps + 1):
#@if method == "dt"
        # [PC:seq_sample] segments of K steps
        r_, s_, a_, t_, pad = segments(B)
        # [PC:predict] action prediction from state tokens
        out = model(r_, s_, a_, t_, pad)
        # [PC:loss] masked action loss
        keep = (~pad).float()
        if DISCRETE:
            loss = (F.cross_entropy(out.reshape(-1, act_dim), a_.reshape(-1), reduction="none") * keep.reshape(-1)).sum() / keep.sum()
        else:
            loss = (((out - a_) ** 2).sum(-1) * keep).sum() / keep.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
        opt.step()
        info = f"loss={loss.detach().item():.4f}"
#@else
        # [PC:sample] minibatch from D
        s, a, r, s2, d = batch()
#@endif
#@if method == "bcq"
        # [PC:vae_update] VAE update
        loss_v = vae.loss(s, a)
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
        # [PC:targets] targets from n decoded and perturbed actions
        with torch.no_grad():
            s2r = s2.repeat_interleave(n_s, dim=0)
            a2 = actor_t(s2r, vae.decode(s2r))
            t1, t2 = q1_t(s2r, a2), q2_t(s2r, a2)
            qt = (lam * torch.min(t1, t2) + (1 - lam) * torch.max(t1, t2)).view(B, n_s).max(1).values
            y = r + gamma * (1 - d) * qt
        # [PC:critic_update] critic update
        loss_q = F.mse_loss(q1(s, a), y) + F.mse_loss(q2(s, a), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:actor_update] perturbation update
        loss_a = -q1(s, actor(s, vae.decode(s).detach())).mean()
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        # [PC:soft_update] soft target update
        soft(q1, q1_t)
        soft(q2, q2_t)
        soft(actor, actor_t)
        info = f"loss_q={loss_q.detach().item():.3f} loss_vae={loss_v.detach().item():.4f}"
#@elif method == "dbcq"
        # [PC:vae_update] behavior classifier
        logits = imt(s)
        loss_i = F.cross_entropy(logits, a) + 1e-2 * logits.pow(2).mean()
        opt_i.zero_grad()
        loss_i.backward()
        opt_i.step()
        with torch.no_grad():
            # [PC:allowed] allowed actions at s'
            a2 = allowed_argmax(q(s2), imt(s2))
            # [PC:targets] target with the allowed argmax
            y = r + gamma * (1 - d) * q_t(s2).gather(1, a2[:, None]).squeeze(1)
        # [PC:critic_update] Huber loss
        loss_q = F.smooth_l1_loss(q(s).gather(1, a[:, None]).squeeze(1), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:hard_update] hard target update
        if g % cfg["target_update"] == 0:
            q_t.load_state_dict(q.state_dict())
        info = f"loss_q={loss_q.detach().item():.4f} loss_bc={loss_i.detach().item():.4f}"
#@elif method == "crr"
        # [PC:targets] mean target over m sampled actions
        with torch.no_grad():
            s2r = s2.repeat_interleave(m, dim=0)
            y = r + gamma * (1 - d) * q_t(s2r, actor(s2r)[0]).view(B, m).mean(1)
        # [PC:critic_update] critic update
        loss_q = F.mse_loss(qn(s, a), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:advantage] advantage of the dataset action
        with torch.no_grad():
            sr = s.repeat_interleave(m, dim=0)
            adv = qn(s, a) - qn(sr, actor(sr)[0]).view(B, m).mean(1)
            w = torch.clamp(torch.exp(adv / cfg["beta"]), max=cfg["w_max"])
        # [PC:actor_update] weighted regression
        loss_a = -(w * actor.log_prob(s, a)).mean()
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        # [PC:soft_update] soft target update
        soft(qn, q_t)
        info = f"loss_q={loss_q.detach().item():.3f} w_mean={w.mean().detach().item():.3f}"
#@elif method in ("cql", "edac", "mcq")
        alpha = log_alpha.exp().detach()
#@if method == "mcq"
        # [PC:vae_update] behavior CVAE
        loss_v = vae.loss(s, a)
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
#@endif
        # [PC:targets] soft target
        with torch.no_grad():
            a2, logp2, _ = actor(s2)
            y = r + gamma * (1 - d) * (q_all(qs_t, s2, a2).min(0).values - alpha * logp2)
#@if method == "cql"
        q_data = q_all(qs, s, a)
        # [PC:cql_term] conservative term
        n = cfg["n_sample"]
        sr, s2r = s.repeat_interleave(n, dim=0), s2.repeat_interleave(n, dim=0)
        with torch.no_grad():
            a_rand = torch.rand(B * n, act_dim, device=device) * 2 - 1
            a_cur, lp_cur, _ = actor(sr)
            a_nxt, lp_nxt, _ = actor(s2r)
        lp_rand = -act_dim * np.log(2.0)
        cat = torch.cat([(q_all(qs, sr, a_rand) - lp_rand).view(-1, B, n), (q_all(qs, sr, a_cur) - lp_cur).view(-1, B, n),
                         (q_all(qs, sr, a_nxt) - lp_nxt).view(-1, B, n)], dim=2)
        penalty = (torch.logsumexp(cat, dim=2) - q_data).mean(1).sum()
        # [PC:critic_update] critic update with the conservative term
        loss_q = ((q_data - y) ** 2).mean(1).sum() + cfg["alpha_cql"] * penalty
        info_extra = f" cql={penalty.detach().item():.3f}"
#@elif method == "edac"
        # [PC:diversity] gradient diversity of the ensemble
        a_rep = a.unsqueeze(0).repeat(len(qs), 1, 1).requires_grad_(True)
        q_data = torch.stack([qn(s, a_rep[i]) for i, qn in enumerate(qs)])
        grads = torch.autograd.grad(q_data.sum(), a_rep, create_graph=True)[0]           # (N, B, A)
        grads = grads / (grads.norm(dim=-1, keepdim=True) + 1e-10)
        cos = torch.einsum("nba,mba->bnm", grads, grads)
        off = 1 - torch.eye(len(qs), device=device)
        es = (cos * off).sum((1, 2)).mean() / (len(qs) - 1)
        # [PC:critic_update] ensemble update with diversity
        loss_q = ((q_data - y) ** 2).mean(1).sum() + cfg["eta"] * es
        info_extra = f" es={es.detach().item():.3f}"
#@else
        # [PC:pseudo] pseudo targets for policy (OOD) actions
        with torch.no_grad():
            n = cfg["n_sample"]
            x_ood = torch.cat([s, s2])
            a_ood = actor(x_ood)[0]
            xr = x_ood.repeat_interleave(n, dim=0)
            q_o = q_all(qs, xr, vae.decode(xr)).min(0).values.view(-1, n).max(1).values
        # [PC:critic_update] in-distribution and pseudo-target losses
        lam = cfg["lambda_in"]
        loss_q = lam * ((q_all(qs, s, a) - y) ** 2).mean(1).sum() + (1 - lam) * ((q_all(qs, x_ood, a_ood) - q_o) ** 2).mean(1).sum()
        info_extra = f" q_ood={q_o.mean().detach().item():.2f}"
#@endif
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:actor_update] actor update
        a_new, logp, _ = actor(s)
        loss_a = (alpha * logp - q_all(qs, s, a_new).min(0).values).mean()
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        # [PC:alpha_update] temperature update
        loss_al = -(log_alpha * (logp.detach() + h_target)).mean()
        opt_al.zero_grad()
        loss_al.backward()
        opt_al.step()
        # [PC:soft_update] soft target update
        soft(qs, qs_t)
        info = f"loss_q={loss_q.detach().item():.3f} alpha={alpha.detach().item():.3f}" + info_extra
#@elif method == "plas"
        # [PC:targets] targets through the VAE decoder
        with torch.no_grad():
            a2 = vae.decode(s2, actor_t(s2))
            t1, t2 = q1_t(s2, a2), q2_t(s2, a2)
            y = r + gamma * (1 - d) * (lam * torch.min(t1, t2) + (1 - lam) * torch.max(t1, t2))
        # [PC:critic_update] critic update
        loss_q = F.mse_loss(q1(s, a), y) + F.mse_loss(q2(s, a), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:if_delay] delayed policy update
        if g % cfg["policy_delay"] == 0:
            # [PC:actor_update] latent policy update
            loss_a = -q1(s, vae.decode(s, actor(s))).mean()
            opt_a.zero_grad()
            loss_a.backward()
            opt_a.step()
            # [PC:soft_update] soft target update
            soft(q1, q1_t)
            soft(q2, q2_t)
            soft(actor, actor_t)
        info = f"loss_q={loss_q.detach().item():.3f}"
#@elif method == "prdc"
        # [PC:targets] TD3 target
        with torch.no_grad():
            noise = (torch.randn_like(a) * cfg["target_noise"]).clamp(-cfg["target_noise_clip"], cfg["target_noise_clip"])
            a2 = (actor_t(s2) + noise).clamp(-1, 1)
            y = r + gamma * (1 - d) * torch.min(q1_t(s2, a2), q2_t(s2, a2))
        # [PC:critic_update] critic update
        loss_q = F.mse_loss(q1(s, a), y) + F.mse_loss(q2(s, a), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:if_delay] delayed policy update
        if g % cfg["policy_delay"] == 0:
            pi = actor(s)
            # [PC:nearest] nearest dataset action
            with torch.no_grad():
                a_nn = nearest_action(s, pi)
            # [PC:actor_update] actor update with the distance term
            qv = q1(s, pi)
            loss_a = -cfg["alpha_q"] / qv.abs().mean().detach() * qv.mean() + ((pi - a_nn) ** 2).sum(-1).mean()
            opt_a.zero_grad()
            loss_a.backward()
            opt_a.step()
            # [PC:soft_update] soft target update
            soft(q1, q1_t)
            soft(q2, q2_t)
            soft(actor, actor_t)
        info = f"loss_q={loss_q.detach().item():.3f}"
#@elif method == "iql"
        # [PC:v_update] expectile regression
        with torch.no_grad():
            q_min = torch.min(qs_t[0](s, a), qs_t[1](s, a))
        v = vnet(s, no_act[:len(s)])
        u = q_min - v
        loss_v = (torch.abs(cfg["expectile"] - (u < 0).float()) * u ** 2).mean()
        opt_v.zero_grad()
        loss_v.backward()
        opt_v.step()
        # [PC:targets] target from V(s')
        with torch.no_grad():
            y = r + gamma * (1 - d) * vnet(s2, no_act[:len(s2)])
        # [PC:critic_update] critic update
        loss_q = F.mse_loss(qs[0](s, a), y) + F.mse_loss(qs[1](s, a), y)
        opt_q.zero_grad()
        loss_q.backward()
        opt_q.step()
        # [PC:actor_update] advantage-weighted policy update
        w = torch.clamp(torch.exp(cfg["beta"] * (q_min - v.detach())), max=cfg["w_max"])
        loss_a = -(w * actor.log_prob(s, a)).mean()
        opt_a.zero_grad()
        loss_a.backward()
        opt_a.step()
        # [PC:soft_update] soft target update
        soft(qs, qs_t)
        info = f"loss_q={loss_q.detach().item():.3f} loss_v={loss_v.detach().item():.4f}"
#@endif
        if g % cfg["eval_interval"] == 0 or g == total_steps:
#@if method in ("bcq", "dbcq", "plas")
            # [PC:act_rule] policy used for evaluation
#@endif
            # [PC:if_eval] evaluation episodes (not stored)
            ev = run_episodes(make_policy, cfg["eval_episodes"], seed + 10_000)
            rec.evals.append((g, ev, 0.0))
            print(f"[g {g}] eval_return={ev:.2f} {info} ({time.time() - t0:.0f}s)", flush=True)

    # [PC:final] final evaluation (judgment)
    final = run_episodes(make_policy, cfg["eval_runs"], seed + 10_000, label=True)

    # 의사코드 밖: 관문용 BC 기준선 (같은 데이터셋 D 전체를 지도 학습, 같은 평가 시드)
    bc = mlp(enc.out_dim, act_dim, H).to(device)
    opt_b = optim.Adam(bc.parameters(), lr=1e-3)
    for _ in range(cfg["bc_steps"]):
        s, a, _, _, _ = batch()
        out = bc(enc(s))
        loss_b = F.cross_entropy(out, a) if DISCRETE else ((torch.tanh(out) - a) ** 2).sum(-1).mean()
        opt_b.zero_grad()
        loss_b.backward()
        opt_b.step()

    @torch.no_grad()
    def bc_policy(s, r_prev=None):
        out = bc(enc(to_t([s], device)))[0]
        return int(out.argmax()) if DISCRETE else torch.tanh(out).cpu().numpy()
    bc_ret = run_episodes(lambda: bc_policy, cfg["eval_runs"], seed + 10_000)
    norm = lambda x: round(100.0 * (x - kind_ret[0]) / (kind_ret[1] - kind_ret[0]), 2) if kind_ret[1] != kind_ret[0] else None
    rec.extra = dict(data_transitions=N, random_return=round(kind_ret[0], 3), rule_return=round(kind_ret[1], 3),
                     noisy_return=round(kind_ret[2], 3), data_return=round(float(np.mean([e[2] for e in eps])), 3),
                     offline_return=round(final, 3), bc_return=round(bc_ret, 3),
                     normalized=norm(final), bc_normalized=norm(bc_ret))
    env.close()
    rec.close()
'''
