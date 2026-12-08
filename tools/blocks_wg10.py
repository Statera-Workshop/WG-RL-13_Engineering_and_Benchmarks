# -*- coding: utf-8 -*-
# WG-RL-13: WG-RL-10 템플릿. 문법은 build_single.py와 같다.

# 공통 도구의 make_env를 대신한다 (부분 관측: 속도 가림, 선택적으로 최근 k개 관측 쌓기)
POMDP_ENV = '''class MaskVelocity(gym.ObservationWrapper):
    """관측에서 OBS_KEEP 차원만 남긴다 (속도를 가려 부분 관측 MDP로)."""

    def __init__(self, env, keep):
        super().__init__(env)
        self.keep = list(keep)
        sp = env.observation_space
        self.observation_space = gym.spaces.Box(sp.low[self.keep], sp.high[self.keep], dtype=np.float32)

    def observation(self, obs):
        return np.asarray(obs, dtype=np.float32)[self.keep]


class StackObs(gym.Wrapper):
    """최근 k개 관측을 이어 붙인다 (reset 때는 첫 관측을 k번)."""

    def __init__(self, env, k):
        super().__init__(env)
        self.k, self.frames = k, deque(maxlen=k)
        sp = env.observation_space
        self.observation_space = gym.spaces.Box(np.tile(sp.low, k), np.tile(sp.high, k), dtype=np.float32)

    def reset(self, **kw):
        o, info = self.env.reset(**kw)
        for _ in range(self.k):
            self.frames.append(o)
        return np.concatenate(self.frames), info

    def step(self, a):
        o, r, terminated, truncated, info = self.env.step(a)
        self.frames.append(o)
        return np.concatenate(self.frames), r, terminated, truncated, info


def make_env():
    env = MaskVelocity(gym.make(ENV_ID, **ENV_KWARGS), OBS_KEEP)
    return StackObs(env, STACK) if STACK > 1 else env'''

RDQN = '''

# ======================================================================
# 순환 Q-network와 순차 replay (의사코드 Input · memory)
# ======================================================================
class RecurrentQNet(nn.Module):
    """Q(o_t, h_{t−1}): 관측 → 특징 → LSTM → 행동별 Q."""

    def __init__(self, obs_space, n_actions, hidden):
        super().__init__()
        self.enc = ObsEncoder(obs_space)
        self.feature = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU())
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_actions)
        self.hidden = hidden

    def forward(self, x, hc):
        """x (B, T, obs) → Q (B, T, A), (h, c)."""
        B, T = x.shape[:2]
        f = self.feature(self.enc(x.reshape(B * T, -1))).view(B, T, -1)
        out, hc = self.lstm(f, hc)
        return self.head(out), hc

    def zeros(self, B, device):
        z = torch.zeros(1, B, self.hidden, device=device)
        return z, z.clone()


class SequenceReplay:
    """한 step씩 저장하고 길이 T의 연속 구간을 뽑는다. 저장 상태(h, c)는 그 step에서 행동을 고를 때 쓴 값."""

    def __init__(self, obs_dim, hidden, size, seed, alpha=0.0):
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.act = np.zeros(size, np.int64)
        self.rew = np.zeros(size, np.float32)
        self.term = np.zeros(size, np.float32)
        self.end = np.zeros(size, np.float32)          # episode 끝 (종료 또는 절단)
        self.h = np.zeros((size, hidden), np.float32)
        self.c = np.zeros((size, hidden), np.float32)
        self.prio = np.zeros(size, np.float64)
        self.size, self.ptr, self.n, self.alpha, self.max_prio = size, 0, 0, alpha, 1.0
        self.rng = np.random.default_rng(seed)

    def store(self, o, a, r, o2, term, end, h, c):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i] = o, a, r, o2
        self.term[i], self.end[i], self.h[i], self.c[i] = term, end, h, c
        self.prio[i] = self.max_prio
        self.ptr, self.n = (i + 1) % self.size, min(self.n + 1, self.size)

    def starts(self, T):
        """구간이 가장 최근 저장 위치를 넘지 않는 시작 위치들."""
        idx = np.arange(self.n)
        return idx[((self.ptr - idx) % self.size if self.n == self.size else self.ptr - idx) > T]

    def sample(self, B, T, prioritized):
        cand = self.starts(T)
        if prioritized:
            p = self.prio[cand] ** self.alpha
            i0 = self.rng.choice(cand, size=B, p=p / p.sum())
        else:
            i0 = self.rng.choice(cand, size=B)
        idx = (i0[:, None] + np.arange(T)[None, :]) % self.size
        return i0, idx

    def update(self, i0, p):
        self.prio[i0] = p
        self.max_prio = max(self.max_prio, float(p.max()))


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed + 5)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    n_actions, obs_dim, Hd = env.action_space.n, env.observation_space.shape[0], cfg["hidden"]

    # [PC:input] recurrent Q-network
    net = RecurrentQNet(env.observation_space, n_actions, Hd).to(device)
    # [PC:target] target network
    targ = RecurrentQNet(env.observation_space, n_actions, Hd).to(device)
    targ.load_state_dict(net.state_dict())
    # [PC:params] parameters
    optimizer = optim.Adam(net.parameters(), lr=cfg["lr"])
    gamma, B, L, warmup = cfg["gamma"], cfg["batch_size"], cfg["seq_len"], cfg["warmup"]
#@if mode in ("r2d2", "r2d3")
    m, n, eta = cfg["burn_in"], cfg["n_step"], cfg["eta"]
#@else
    m, n = 0, 1
#@endif
    T_seq = m + L + n - 1
    # [PC:memory] sequence replay memory
#@if mode in ("r2d2", "r2d3")
    memory = SequenceReplay(obs_dim, Hd, cfg["buffer_size"], seed, alpha=cfg["per_alpha"])
#@else
    memory = SequenceReplay(obs_dim, Hd, cfg["buffer_size"], seed)
#@endif
#@if mode == "r2d3"
    demo_mem = SequenceReplay(obs_dim, Hd, 100_000, seed + 1, alpha=cfg["per_alpha"])
    base = gym.make(ENV_ID, **ENV_KWARGS)          # 전문가 = 전체 상태로 움직이는 규칙 정책, 저장은 가린 관측
    for k in range(cfg["demo_episodes"]):
        s_full, _ = base.reset(seed=seed + 20_000 + k)
        while True:
            x, v = float(s_full[0]), float(s_full[1])
            a = (2 if x < -np.pi / 6 else 0) if v == 0.0 else (2 if v > 0 else 0)
            s2_full, r, terminated, truncated, _ = base.step(a)
            demo_mem.store(np.asarray(s_full, np.float32)[OBS_KEEP], a, float(r), np.asarray(s2_full, np.float32)[OBS_KEEP],
                           float(terminated), float(terminated or truncated), np.zeros(Hd), np.zeros(Hd))
            s_full = s2_full
            if terminated or truncated:
                break
    base.close()
#@endif
    # [PC:counters] counters
    total_step, update_cnt = 0, 0
    policy_update_freq = cfg["target_update"]
    # [PC:trial] episode length
    T = env.spec.max_episode_steps
    # [PC:eps] epsilon schedule
    eps_start, eps_end, eps_decay = cfg["eps_start"], cfg["eps_end"], cfg["eps_decay_steps"]
    epsilon = eps_start
    T_ = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=device)

    def greedy_episode_policy():
        hc = [net.zeros(1, device)]

        @torch.no_grad()
        def act(o):
            q, hc[0] = net(T_(o)[None, None], hc[0])
            return int(q[0, -1].argmax())
        return act

    next_eval = cfg["eval_interval"]
    # [PC:ep_loop] episode loop
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC:done_false] done flag
        done, ep_return, ep_len = False, 0.0, 0
        # [PC:reset] reset, zero recurrent state
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        hc = net.zeros(1, device)
        # [PC:t_loop] step loop
        for t in range(1, T + 1):
            # [PC:select] epsilon-greedy on Q(o_t, h_{t-1}); update the recurrent state
            h_prev, c_prev = hc[0][0, 0].cpu().numpy(), hc[1][0, 0].cpu().numpy()
            with torch.no_grad():
                q, hc = net(T_(s)[None, None], hc)
            if total_step < warmup or rng.random() < epsilon:
                a = int(rng.integers(n_actions))
            else:
                a = int(q[0, -1].argmax())
            # [PC:execute] execute
            s2, r, terminated, truncated, _ = env.step(a)
            # [PC:observe] observe
            d = float(terminated)
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            # [PC:store] store (with the recurrent state used to act)
            memory.store(s, a, float(r), s2, d, float(done), h_prev, c_prev)
            # [PC:advance] advance
            s = s2
            # [PC:if_update] time to update
            if memory.n > T_seq + B and total_step >= warmup and total_step % cfg["train_freq"] == 0:
                # [PC:for_j] one update
                for _ in range(1):
                    # [PC:sample] sample sequences
#@if mode == "r2d3"
                    from_demo = rng.random(B) < cfg["demo_ratio"]
                    nd = int(from_demo.sum())
                    parts = []
                    for mem, k in ((demo_mem, nd), (memory, B - nd)):
                        if k > 0:
                            i0, idx = mem.sample(k, T_seq, True)
                            parts.append((mem, i0, idx))
#@elif mode == "r2d2"
                    i0, idx = memory.sample(B, T_seq, True)
                    parts = [(memory, i0, idx)]
#@else
                    i0, idx = memory.sample(B, T_seq, False)
                    parts = [(memory, i0, idx)]
#@endif
                    cat = lambda f: np.concatenate([f(mem, i0, idx) for mem, i0, idx in parts])
                    x = T_(cat(lambda mem, i0, idx: np.concatenate([mem.obs[idx[:, :1]], mem.next_obs[idx]], 1)))
                    act_b = T_(cat(lambda mem, i0, idx: mem.act[idx]), torch.long)
                    rew_b, term_b, end_b = (T_(cat(lambda mem, i0, idx, k=k: getattr(mem, k)[idx])) for k in ("rew", "term", "end"))
#@if mode == "drqn"
                    hc0 = net.zeros(x.shape[0], device)                # h ← 0
#@else
                    h0 = T_(cat(lambda mem, i0, idx: mem.h[i0]))[None]  # h ← stored state
                    c0 = T_(cat(lambda mem, i0, idx: mem.c[i0]))[None]
                    hc0 = (h0, c0.contiguous())
#@endif
                    with torch.no_grad():
                        if m > 0:                                       # burn-in: 상태만 진행
                            _, hc_on = net(x[:, :m], hc0)
                            _, hc_tg = targ(x[:, :m], hc0)
                        else:
                            hc_on = hc_tg = hc0
                    # [PC:targets] unroll and build targets
                    q_on, _ = net(x[:, m:], hc_on)                      # Q(o_t) for t = m … T_seq
                    with torch.no_grad():
                        q_tg, _ = targ(x[:, m:], hc_tg)
#@if mode in ("r2d2", "r2d3")
                        a_star = q_on.detach().argmax(-1)               # Double: 선택은 online
#@else
                        a_star = q_tg.argmax(-1)
#@endif
                        q_next = q_tg.gather(-1, a_star[..., None]).squeeze(-1)[:, 1:]   # Q(o_{t+1}), t = m …
                        r_, te_, en_ = rew_b[:, m:], term_b[:, m:], end_b[:, m:]
                        y = torch.zeros(x.shape[0], L, device=device)
                        for li in range(L):
                            g, gam, live = torch.zeros_like(y[:, 0]), torch.ones_like(y[:, 0]), torch.ones_like(y[:, 0])
                            for k in range(n):
                                j = li + k
                                g += live * gam * r_[:, j]
                                g += live * (1 - te_[:, j]) * en_[:, j] * gam * gamma * q_next[:, j]   # 절단: bootstrap
                                live = live * (1 - en_[:, j])
                                gam = gam * gamma
                            y[:, li] = g + live * gam * q_next[:, li + n - 1]
                        ended_before = torch.cumsum(torch.cat([torch.zeros_like(en_[:, :1]), en_[:, :L - 1]], 1), 1)
                        mask = (ended_before == 0).float()
                    q_sa = q_on[:, :L].gather(-1, act_b[:, m:m + L, None]).squeeze(-1)
                    td = (q_sa - y) * mask
                    loss = F.smooth_l1_loss(q_sa * mask, y * mask, reduction="sum") / mask.sum().clamp(min=1.0)
                    # [PC:reset_grad] reset gradient
                    optimizer.zero_grad()
                    # [PC:grad_step] gradient step
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                    optimizer.step()
#@if mode in ("r2d2", "r2d3")
                    # [PC:update_prio] sequence priorities
                    a_td = td.detach().abs()
                    p = (eta * a_td.max(1).values + (1 - eta) * a_td.sum(1) / mask.sum(1).clamp(min=1.0)).cpu().numpy() + 1e-6
                    k0 = 0
                    for mem, i0, idx in parts:
                        mem.update(i0, p[k0:k0 + len(i0)])
                        k0 += len(i0)
#@endif
                    update_cnt += 1
                    # [PC:if_target] hard update period
                    if update_cnt % policy_update_freq == 0:
                        # [PC:target_update] hard target update
                        targ.load_state_dict(net.state_dict())
                    # [PC:update_eps] decay epsilon
                    epsilon = eps_start + min(total_step / eps_decay, 1.0) * (eps_end - eps_start)
            if done or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if total_step >= next_eval:
            rets = []
            for k in range(cfg["eval_episodes"]):             # greedy 평가 (episode마다 순환 상태를 비움)
                e_env, pol = make_env(), greedy_episode_policy()
                o, _ = e_env.reset(seed=seed + 10_000 + k)
                ret = 0.0
                while True:
                    o, r_e, te_e, tr_e, _ = e_env.step(pol(o))
                    ret += float(r_e)
                    if te_e or tr_e:
                        break
                rets.append(ret)
                e_env.close()
            rec.evals.append((total_step, float(np.mean(rets)), 0.0))
            next_eval += cfg["eval_interval"]
    env.close()
    torch.save(net.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()
'''
