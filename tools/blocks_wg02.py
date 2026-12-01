# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-02 템플릿 (선형 함수 근사, MuJoCo 기초, 동역학 모델, 무작위 슈팅 MPC). 문법은 build_single.py와 같다.

# 상태 구간화 래퍼: 고전 제어 템플릿(blocks_tabular.CTRL)에 붙는다. make_env가 감싸서 학습과 평가가 같은 이산 공간을 쓴다.
DISCRETIZE = '''
class Discretize(gym.Wrapper):
    """연속 관측 → 차원별 구간 번호를 합친 상태 번호. 연속 행동이면 K단계 행동 값으로."""

    def __init__(self, env, bins, low, high, action_levels=None):
        super().__init__(env)
        self.bins = np.asarray(bins, dtype=int)
        self.low, self.high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
        self.observation_space = gym.spaces.Discrete(int(np.prod(self.bins)))
        self.continuous = isinstance(env.action_space, gym.spaces.Box)
        if self.continuous:
            lo, hi = float(env.action_space.low[0]), float(env.action_space.high[0])
            self.levels = np.linspace(lo, hi, action_levels)
            self.action_space = gym.spaces.Discrete(action_levels)

    def encode(self, o):
        r = (np.clip(o, self.low, self.high) - self.low) / (self.high - self.low)
        idx = np.minimum((r * self.bins).astype(int), self.bins - 1)
        return int(np.ravel_multi_index(idx, self.bins))

    def reset(self, **kw):
        o, info = self.env.reset(**kw)
        return self.encode(o), info

    def step(self, a):
        act = np.array([self.levels[a]], dtype=np.float32) if self.continuous else a
        o, r, terminated, truncated, info = self.env.step(act)
        return self.encode(o), r, terminated, truncated, info


def make_env():
    return Discretize(gym.make(ENV_ID, **ENV_KWARGS), CFG["bins"], CFG["obs_low"], CFG["obs_high"], CFG.get("action_levels"))
'''

# ---------------------------------------------------------------------- D17 선형 SARSA + 타일 코딩
LINEAR = '''

# ======================================================================
# 타일 코딩 (의사코드 Input의 특징 x(s))
# ======================================================================
class TileCoder:
    """n개 타일링. 각 타일링은 (tiles+1)^dim 격자를 비대칭 간격으로 민 것(Sutton & Barto 9.5.4).
    활성 특징은 타일링마다 정확히 1개 → x(s)는 n개의 1을 가진 이진 벡터."""

    def __init__(self, low, high, tiles, n_tilings):
        self.low, self.high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
        self.tiles, self.n = np.asarray(tiles, dtype=int), n_tilings
        self.per = int(np.prod(self.tiles + 1))
        self.size = self.per * self.n
        dims = len(self.low)
        self.offsets = (np.arange(self.n)[:, None] * (2 * np.arange(dims) + 1)[None, :] / self.n) % 1.0

    def active(self, o):
        r = (np.clip(o, self.low, self.high) - self.low) / (self.high - self.low) * self.tiles
        idx = np.floor(r[None, :] + self.offsets).astype(int)
        return np.ravel_multi_index(idx.T, self.tiles + 1) + np.arange(self.n) * self.per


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
    nA = env.action_space.n

    # [PC:input] tile-coded features
    coder = TileCoder(cfg["obs_low"], cfg["obs_high"], cfg["tiles"], cfg["n_tilings"])

    def q_all(x):
        return W[:, x].sum(1)                     # q̂(s, a, w) for every a

    def eps_greedy(x, eps):
        if rng.random() < eps:
            return int(rng.integers(nA))
        q = q_all(x)
        return int(rng.choice(np.flatnonzero(q == q.max())))

    def act_greedy(o):
        return int(np.argmax(q_all(coder.active(o))))

    # [PC:params] parameters
    alpha, gamma, M = cfg["alpha"] / cfg["n_tilings"], cfg["gamma"], budget
    eps, eps_end = cfg["eps_start"], cfg["eps_end"]
    eps_step = (cfg["eps_start"] - cfg["eps_end"]) / max(1, int(cfg["eps_decay_frac"] * M))
    # [PC:init] weights
    W = np.zeros((nA, coder.size))
    total_step = 0
    # [PC:ep_loop] episodes
    for episode in range(1, M + 1):
        # [PC:reset] reset
        o, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        x = coder.active(o)
        # [PC:select] first action
        a = eps_greedy(x, eps)
        ep_return, ep_len = 0.0, 0
        # [PC:t_loop] steps
        while True:
            # [PC:execute] execute
            o2, r, terminated, truncated, _ = env.step(a)
            r, d = float(r), float(terminated)
            x2 = coder.active(o2)
            total_step += 1
            ep_return += r
            ep_len += 1
            # [PC:next_a] next action
            a2 = eps_greedy(x2, eps)
            # [PC:update] semi-gradient update (gradient = x(S): only the active tiles change)
            target = r + gamma * (1.0 - d) * W[a2, x2].sum()
            W[a, x] += alpha * (target - W[a, x].sum())
            # [PC:advance] advance
            x, a = x2, a2
            if terminated or truncated:
                break
        # [PC:decay] decay epsilon
        eps = max(eps_end, eps - eps_step)
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if episode % cfg["eval_every"] == 0:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
    env.close()
    np.save(os.path.join(out_dir, "W.npy"), W)
    rec.close()
'''

# ---------------------------------------------------------------------- W00 MuJoCo 기초
MJBASIC = '''

# ======================================================================
# train(): 의사코드 순서 (학습 없음 — 물리 시뮬레이터 관찰)
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    t0 = time.time()

    # [PC:input] environment and spaces
    print(f"[env] {ENV_ID} obs={env.observation_space.shape} action={env.action_space}", flush=True)
    # [PC:params] number of steps
    N = budget
    S, A, DS, lengths = [], [], [], []
    ep_len = 0
    # [PC:reset] reset
    s, _ = env.reset(seed=seed)
    # [PC:t_loop] steps
    for t in range(N):
        # [PC:select] random action
        a = env.action_space.sample()
        # [PC:execute] simulator step
        s2, r, terminated, truncated, _ = env.step(a)
        # [PC:record] record the transition and the state change
        S.append(s)
        A.append(a)
        DS.append(s2 - s)
        ep_len += 1
        if t < cfg["print_first"]:
            print(f"t={t:03d} a={np.round(a, 3)} s={np.round(s, 3)} -> s'={np.round(s2, 3)} r={float(r):.3f}", flush=True)
        # [PC:reset2] reset at episode end
        if terminated or truncated:
            lengths.append(ep_len)
            ep_len = 0
            s, _ = env.reset()
        else:
            s = s2
    # [PC:report] report
    A, DS = np.asarray(A, dtype=float), np.asarray(DS, dtype=float)
    corr = [float(np.corrcoef(A[:, 0], DS[:, j])[0, 1]) for j in range(DS.shape[1])]
    env.close()
    finish(out_dir, dict(name=name, seed=seed, steps=N, episodes=len(lengths),
                         mean_episode_length=round(float(np.mean(lengths)), 2) if lengths else None,
                         mean_abs_delta=[round(float(v), 5) for v in np.abs(DS).mean(0)],
                         corr_action0_delta=[round(c, 4) for c in corr], wall_sec=round(time.time() - t0, 2)))
'''

# ---------------------------------------------------------------------- W01·W02 동역학 모델
DYN = '''

# ======================================================================
# 동역학 신경망과 자료 수집 (의사코드 Input · collect)
# ======================================================================
class Dynamics(nn.Module):
    """f(s, a; θ) → Δs (정규화된 입력·출력)."""

    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, obs_dim))

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1))


def collect(env, n, seed):
    S, A, S2 = [], [], []
    s, _ = env.reset(seed=seed)
    for _ in range(n):
        a = env.action_space.sample()
        s2, _, terminated, truncated, _ = env.step(a)
        S.append(s)
        A.append(a)
        S2.append(s2)
        s = env.reset()[0] if (terminated or truncated) else s2
    return (np.asarray(x, dtype=np.float32) for x in (S, A, S2))


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]

    # [PC:input] dynamics network
    f = Dynamics(obs_dim, act_dim, cfg["hidden"]).to(device)
    # [PC:params] parameters
    N, E, B = total_steps, cfg["epochs"], cfg["batch_size"]
    opt = optim.Adam(f.parameters(), lr=cfg["lr"])
    # [PC:collect] random transitions, 10% held out
    S, A, S2 = collect(env, N, seed)
    D = S2 - S
    perm = np.random.default_rng(seed).permutation(N)
    n_test = N // 10
    test, tr = perm[:n_test], perm[n_test:]
    # [PC:normalize] normalization statistics from the training split
    s_mu, s_sd = S[tr].mean(0), S[tr].std(0) + 1e-6
    a_mu, a_sd = A[tr].mean(0), A[tr].std(0) + 1e-6
    d_mu, d_sd = D[tr].mean(0), D[tr].std(0) + 1e-6
    T = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    Sn, An, Dn = T((S - s_mu) / s_sd), T((A - a_mu) / a_sd), T((D - d_mu) / d_sd)
    log = []
    # [PC:ep_loop] epochs
    for epoch in range(1, E + 1):
        # [PC:for_j] minibatches
        for idx in np.array_split(np.random.default_rng(seed + epoch).permutation(tr), max(len(tr) // B, 1)):
            # [PC:loss] MSE on the normalized state change
            loss = ((f(Sn[idx], An[idx]) - Dn[idx]) ** 2).mean()
            # [PC:grad_step] gradient step
            opt.zero_grad()
            loss.backward()
            opt.step()
        # [PC:eval] held-out one-step error
        with torch.no_grad():
            pred = f(Sn[test], An[test]).cpu().numpy() * d_sd + d_mu
        mse = float(((pred - D[test]) ** 2).mean())
        log.append((epoch, float(loss), mse))
        print(f"[epoch {epoch:02d}] train_loss={float(loss):.5f} test_mse_raw={mse:.6f}", flush=True)
    summary = dict(name=name, seed=seed, transitions=N, epochs=E, final_test_mse=round(mse, 6),
                   baseline_mse_zero_change=round(float((D[test] ** 2).mean()), 6))
#@if method == "multi"
    # [PC:rollout] open-loop rollouts on fresh test episodes
    H, K = cfg["horizon"], cfg["rollouts"]
    err = np.zeros((K, H))
    test_env = make_env()
    for k in range(K):
        s, _ = test_env.reset(seed=seed + 10_000 + k)
        s_hat = s.astype(np.float32).copy()
        for h in range(H):
            a = test_env.action_space.sample()
            s, _, terminated, truncated, _ = test_env.step(a)
            # [PC:predict] the model feeds its own prediction back
            with torch.no_grad():
                dn = f(T((s_hat - s_mu) / s_sd)[None], T((a - a_mu) / a_sd)[None])[0].cpu().numpy()
            s_hat = s_hat + dn * d_sd + d_mu
            # [PC:error] squared error per horizon
            err[k, h] = float(((s_hat - s) ** 2).mean())
            if terminated or truncated:
                err[k, h + 1:] = np.nan
                break
    test_env.close()
    # [PC:report] mean error per horizon
    per_h = np.nanmean(err, 0)
    with open(os.path.join(out_dir, "rollout_error.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["horizon", "mse"])
        w.writerows([(h + 1, round(float(v), 6)) for h, v in enumerate(per_h)])
    summary.update(rollout_mse_h1=round(float(per_h[0]), 6), rollout_mse_hmax=round(float(per_h[-1]), 6), horizon=H)
#@endif
    env.close()
    with open(os.path.join(out_dir, "train_log.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "train_loss_norm", "test_mse_raw"])
        w.writerows(log)
    torch.save(f.state_dict(), os.path.join(out_dir, "model.pt"))
    summary["wall_sec"] = round(time.time() - t0, 1)
    finish(out_dir, summary)
'''

# ---------------------------------------------------------------------- W03 무작위 슈팅 MPC
MPC = '''

# ======================================================================
# 모델 (의사코드 Input): (s, a) → Δs, r̂, 종료 logit
# ======================================================================
class WorldModel(nn.Module):
    def __init__(self, obs_dim, act_in, hidden):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim + act_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.delta, self.reward, self.term = nn.Linear(hidden, obs_dim), nn.Linear(hidden, 1), nn.Linear(hidden, 1)

    def forward(self, s, a):
        h = self.body(torch.cat([s, a], dim=-1))
        return self.delta(h), self.reward(h).squeeze(-1), self.term(h).squeeze(-1)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    obs_dim = env.observation_space.shape[0]
#@if game == "cp"
    n_act = env.action_space.n
    act_in = n_act                                 # 이산 행동은 one-hot
    enc_a = lambda a: F.one_hot(torch.as_tensor(a, device=device).long(), n_act).float()
#@else
    act_dim = env.action_space.shape[0]
    act_in = act_dim
    low, high = env.action_space.low, env.action_space.high
    enc_a = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
#@endif
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    # [PC:input] model
    model = WorldModel(obs_dim, act_in, cfg["hidden"]).to(device)
    opt = optim.Adam(model.parameters(), lr=cfg["lr"])
    # [PC:params] parameters
    H, N, gamma = cfg["horizon"], cfg["candidates"], cfg["gamma"]
    D = {"s": [], "a": [], "r": [], "s2": [], "d": []}
    # [PC:prefill] random prefill
    s, _ = env.reset(seed=seed)
    for _ in range(cfg["prefill"]):
        a = env.action_space.sample()
        s2, r, terminated, truncated, _ = env.step(a)
        for k, v in zip(D, (s, a, float(r), s2, float(terminated))):
            D[k].append(v)
        s = env.reset()[0] if (terminated or truncated) else s2
    total_step = cfg["prefill"]
    last_train = -cfg["train_every"]
    # [PC:iter] iterations: train, then one MPC episode
    while total_step < total_steps:
        # [PC:train] fit the model on all data (normalized) when enough new steps were added
        if total_step - last_train >= cfg["train_every"]:
            last_train = total_step
            S, S2 = np.asarray(D["s"], np.float32), np.asarray(D["s2"], np.float32)
            Dl = S2 - S
            s_mu, s_sd = S.mean(0), S.std(0) + 1e-6
            d_mu, d_sd = Dl.mean(0), Dl.std(0) + 1e-6
            Sn, Dn = T((S - s_mu) / s_sd), T((Dl - d_mu) / d_sd)
            An, Rt, Dt = enc_a(np.asarray(D["a"])), T(D["r"]), T(D["d"])
            for _ in range(cfg["train_steps"]):
                idx = torch.as_tensor(rng.integers(0, len(S), cfg["batch_size"]), device=device)
                dp, rp, tp = model(Sn[idx], An[idx])
                loss = ((dp - Dn[idx]) ** 2).mean() + ((rp - Rt[idx]) ** 2).mean() + \\
                    F.binary_cross_entropy_with_logits(tp, Dt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            s_mu_t, s_sd_t, d_mu_t, d_sd_t = T(s_mu), T(s_sd), T(d_mu), T(d_sd)
        # [PC:reset] reset
        s, _ = env.reset()
        ep_return, ep_len = 0.0, 0
        # [PC:t_loop] steps
        while True:
            # [PC:sample] random candidate sequences
#@if game == "cp"
            seqs = rng.integers(0, n_act, size=(N, H))
#@else
            seqs = rng.uniform(low, high, size=(N, H, act_dim)).astype(np.float32)
#@endif
            # [PC:imagine] roll the candidates through the model
            with torch.no_grad():
                sh = T(s).repeat(N, 1)
                score, alive = torch.zeros(N, device=device), torch.ones(N, device=device)
                for k in range(H):
                    dp, rp, tp = model((sh - s_mu_t) / s_sd_t, enc_a(seqs[:, k]))
                    sh = sh + dp * d_sd_t + d_mu_t
                    score += (gamma ** k) * alive * rp
                    alive = alive * (1.0 - torch.sigmoid(tp))
            # [PC:act] execute the first action of the best sequence, store
            a = seqs[int(score.argmax())][0]
            a = int(a) if np.ndim(a) == 0 else a
            s2, r, terminated, truncated, _ = env.step(a)
            for k, v in zip(D, (s, a, float(r), s2, float(terminated))):
                D[k].append(v)
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            # [PC:advance] advance
            s = s2
            if terminated or truncated or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        print(f"[iter] step={total_step} return={ep_return:.1f} len={ep_len} model_loss={float(loss):.4f}", flush=True)
    env.close()
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()
'''
