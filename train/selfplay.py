"""
REINFORCE 自博弈训练 - Curriculum 版本

阶段 A（phase=a）：攻方 NN vs 守方贪心，稳定学习基础策略
阶段 B（phase=b）：攻方 NN vs 守方混合（贪心 + 旧 NN 快照），提升泛化
阶段 C（phase=c）：双方均从快照池采样，接近真实 self-play

自动切换：阶段 A 胜率超过 PHASE_A_THRESHOLD → 进入 B
         阶段 B 胜率超过 PHASE_B_THRESHOLD → 进入 C

用法:
  python -m train.selfplay --resume checkpoints/best_sl.pt
  python -m train.selfplay --resume checkpoints/selfplay_latest.pt --phase b
"""

from __future__ import annotations
import argparse
import copy
import os
import sys
import random

import numpy as np
import torch
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from game.card import Suit
from game.state import GameState, Phase
from game.rules import get_winner, LeadInfo
from ai.greedy import GreedyPlayer
from train.model import PlayNet
from train.nn_agent import NNAgent
from train.encoder import encode_state
from train.reward import TERMINAL_WEIGHT


# ── 超参数 ────────────────────────────────────────────────────────

HIDDEN      = 512
N_BLOCKS    = 4
DROPOUT     = 0.1
LR          = 3e-4
GAMMA       = 0.99
ENTROPY_W   = 0.01
CLIP_GRAD   = 1.0
TEMPERATURE = 1.0

# PPO 超参
PPO_EPOCHS  = 4       # 每批数据复用几次
CLIP_EPS    = 0.2     # ratio clip 范围
VF_COEF     = 0.5     # value loss 权重
GAE_LAMBDA  = 0.95    # GAE λ
MINI_BATCH  = 64      # PPO mini-batch 大小

GAMES_PER_ITER   = 32
EVAL_EVERY       = 50
EVAL_GAMES       = 200      # 增加评估局数，减少胜率波动
SAVE_EVERY       = 100
SNAPSHOT_EVERY   = 100      # 每隔多少轮存一份快照进池子
MAX_SNAPSHOTS    = 10       # 快照池最大数量
MAX_ITERS        = 5000

PHASE_A_THRESHOLD = 0.45    # 攻方胜率超过 45% 且连续 3 次评估 → 进入阶段 B
PHASE_A_CONSEC    = 3       # 连续几次评估都超过阈值才升级
PHASE_B_THRESHOLD = 0.55    # 超过 55% 连续 3 次 → 进入阶段 C
PHASE_B_CONSEC    = 3

CHECKPOINT_DIR = "checkpoints"


# ── 叫主+埋底 ─────────────────────────────────────────────────────

def _bid_and_bury(state: GameState):
    best_suit, best_level, best_pid = None, 0, 1
    for pid in range(4):
        for s in [Suit.SPADE, Suit.HEART, Suit.DIAMOND, Suit.CLUB]:
            cnt = sum(1 for c in state.hands[pid]
                      if c.rank == state.trump_rank and c.suit == s)
            if cnt >= 2 and best_level < 2:
                best_suit, best_level, best_pid = s, 2, pid
            elif cnt >= 1 and best_level < 1:
                best_suit, best_level, best_pid = s, 1, pid
        if best_level >= 2:
            break
    if best_level == 0:
        best_suit = Suit.HEART
    state.trump_suit = best_suit
    state.winning_bid = type('Bid', (), {
        'player': best_pid, 'suit': best_suit, 'level': max(1, best_level)
    })()
    state.finalize_bid()
    g = GreedyPlayer(state.dealer, 'defender')
    kitty = g.choose_bury(state.hands[state.dealer],
                          state.trump_rank, state.trump_suit)
    state.bury_cards(state.dealer, kitty)


def _trick_reward(trick_pts, winner_id, player_id, attacker_team):
    if trick_pts == 0:
        return 0.0
    is_atk = player_id in attacker_team
    win_atk = winner_id in attacker_team
    if is_atk:
        return (trick_pts / 200.0) if win_atk else -(trick_pts / 200.0)
    else:
        return -(trick_pts / 200.0) if win_atk else (trick_pts / 200.0)


# ── 守方工厂：根据 phase 和快照池生成守方 agent ──────────────────

def make_defender(pid: int, phase: str,
                  snapshot_pool: list,
                  device: torch.device) -> object:
    """
    phase=a: 纯贪心
    phase=b: 70% 贪心 + 30% 随机快照 NN
    phase=c: 50% 最新快照 + 50% 随机旧快照
    """
    if phase == 'a' or not snapshot_pool:
        return GreedyPlayer(pid, 'defender')

    if phase == 'b':
        if random.random() < 0.9 or not snapshot_pool:
            return GreedyPlayer(pid, 'defender')
        sd = random.choice(snapshot_pool)
        m = PlayNet(hidden=HIDDEN, n_blocks=N_BLOCKS).to(device)
        m.load_state_dict(sd)
        m.eval()
        return NNAgent(pid, 'defender', m, device, greedy=True)

    # phase=c
    if random.random() < 0.5:
        sd = snapshot_pool[-1]   # 最新快照
    else:
        sd = random.choice(snapshot_pool)
    m = PlayNet(hidden=HIDDEN, n_blocks=N_BLOCKS).to(device)
    m.load_state_dict(sd)
    m.eval()
    return NNAgent(pid, 'defender', m, device, greedy=True)


# ── 单局 ──────────────────────────────────────────────────────────

def run_one_game(atk_model, device, seed, phase, snapshot_pool, temperature=TEMPERATURE):
    """
    攻方：NNAgent（训练）
    守方：由 make_defender 决定
    返回: steps_dict, result, attacker_team, metrics
    metrics: {'trick_pts_atk': int, 'tricks_won_atk': int, 'kitty_bonus': int}
    """
    state = GameState()
    state.deal(seed=seed)
    _bid_and_bury(state)

    attacker_team = set(state.attacker_team)
    agents = {}
    for pid in range(4):
        if pid in attacker_team:
            agents[pid] = NNAgent(pid, 'attacker', atk_model, device,
                                  temperature=temperature, greedy=False)
        else:
            agents[pid] = make_defender(pid, phase, snapshot_pool, device)

    all_played = [[] for _ in range(4)]
    metrics = {'trick_pts_atk': 0, 'tricks_won_atk': 0}

    def _sv(pid, trick_plays):
        return encode_state(
            hand=state.hands[pid], all_played=all_played,
            current_trick=trick_plays, trump_rank=state.trump_rank,
            trump_suit=state.trump_suit, attacker_points=state.attacker_points,
            tricks_played=len(state.tricks),
            hand_sizes=[len(state.hands[p]) for p in range(4)],
            player_id=pid, current_player=pid,
        )

    def _do_lead(pid):
        ag = agents[pid]
        if isinstance(ag, NNAgent):
            return ag.choose_lead(state.hands[pid], state.trump_rank,
                                  state.trump_suit, [], _sv(pid, []))
        return ag.choose_lead(state.hands[pid], state.trump_rank,
                              state.trump_suit, [])

    def _do_follow(pid, lead_info, current_plays, winner):
        ag = agents[pid]
        if isinstance(ag, NNAgent):
            return ag.choose_follow(state.hands[pid], lead_info,
                                    state.trump_rank, state.trump_suit,
                                    winner, _sv(pid, current_plays))
        return ag.choose_follow(state.hands[pid], lead_info,
                                state.trump_rank, state.trump_suit, winner)

    while state.phase == Phase.PLAY:
        leader = state.current_player
        lead_cards = _do_lead(leader)
        state.start_trick(leader, lead_cards)
        current_plays = [(leader, lead_cards)]
        current_winner = leader

        for _ in range(3):
            player = state.current_player
            lead_info = LeadInfo(lead_cards, state.trump_rank, state.trump_suit)
            follow = _do_follow(player, lead_info, current_plays, current_winner)
            state.follow_trick(player, follow)
            all_played[player].extend(follow)
            current_plays.append((player, follow))
            current_winner = get_winner(current_plays, state.trump_rank, state.trump_suit)

        all_played[leader].extend(lead_cards)
        trick_pts = state.current_trick.points()
        state.finish_trick(current_winner)

        if current_winner in attacker_team:
            metrics['tricks_won_atk'] += 1
            metrics['trick_pts_atk'] += trick_pts

        for pid in attacker_team:
            ag = agents[pid]
            if isinstance(ag, NNAgent) and ag._steps:
                r = _trick_reward(trick_pts, current_winner, pid, attacker_team)
                ag._steps[-1].setdefault('trick_rewards', []).append(r)

    result = state.get_result()
    steps = {pid: agents[pid].get_trajectory() for pid in attacker_team}
    return steps, result, attacker_team, metrics


# ── Worker 进程 ───────────────────────────────────────────────────

def _worker_loop(task_q, result_q, hidden, n_blocks, dropout):
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import torch
    from train.model import PlayNet

    device = torch.device('cpu')
    model = PlayNet(hidden=hidden, n_blocks=n_blocks, dropout=dropout).to(device)
    model.eval()

    while True:
        msg = task_q.get()
        if msg is None:
            break
        state_dict, snapshot_pool_sds, seeds, phase, temperature = msg
        model.load_state_dict(state_dict)

        game_results = []
        for seed in seeds:
            try:
                import signal

                def _timeout(signum, frame):
                    raise TimeoutError()
                signal.signal(signal.SIGALRM, _timeout)
                signal.alarm(10)
                try:
                    steps, result, att, metrics = run_one_game(
                        model, device, seed, phase, snapshot_pool_sds, temperature)
                    game_results.append((steps, result, att, metrics))
                finally:
                    signal.alarm(0)
            except Exception:
                pass
        result_q.put(game_results)


# ── PPO ───────────────────────────────────────────────────────────

def compute_gae(steps, terminal_r, model, device):
    """
    计算 GAE advantage 和 return，结果写入每个 step dict。
    terminal_r: 本局终局 reward
    """
    from train.encoder import decode_action_mask
    T = len(steps)
    if T == 0:
        return

    # 估算每步的 value
    values = []
    with torch.no_grad():
        for step in steps:
            tr = step.get('trump_rank', 2)
            ts = step.get('trump_suit', None)
            sv   = torch.FloatTensor(step['state_vec']).unsqueeze(0).to(device)
            mask = torch.FloatTensor(decode_action_mask(step['hand'], tr, ts)).unsqueeze(0).to(device)
            _, v = model.forward_all(sv, mask)
            values.append(v.item())

    # 每步即时 reward（trick shaped reward + 最后一步加终局 reward）
    rewards = [sum(s.get('trick_rewards', [])) for s in steps]
    rewards[-1] += terminal_r

    # GAE 反向计算
    advantages = [0.0] * T
    last_gae = 0.0
    for t in reversed(range(T)):
        next_val = values[t + 1] if t < T - 1 else 0.0
        delta = rewards[t] + GAMMA * next_val - values[t]
        last_gae = delta + GAMMA * GAE_LAMBDA * last_gae
        advantages[t] = last_gae

    for t, step in enumerate(steps):
        step['advantage'] = advantages[t]
        step['return_']   = advantages[t] + values[t]
        step['value']     = values[t]


def ppo_step_loss(step, model, device):
    """单步 PPO loss（policy + value + entropy）。"""
    from train.nn_agent import _score_candidates
    from train.encoder import decode_action_mask

    candidates = step['candidates']
    if len(candidates) <= 1:
        return None

    tr  = step.get('trump_rank', 2)
    ts  = step.get('trump_suit', None)
    sv   = torch.FloatTensor(step['state_vec']).unsqueeze(0).to(device)
    mask = torch.FloatTensor(decode_action_mask(step['hand'], tr, ts)).unsqueeze(0).to(device)

    logits, value = model.forward_all(sv, mask)
    logits = logits.squeeze(0)
    value  = value.squeeze(0)

    scores   = _score_candidates(candidates, logits, tr, ts)
    log_probs = torch.log_softmax(scores, dim=0)
    probs     = torch.exp(log_probs)
    idx       = step['selected_idx']

    # Clipped policy loss
    old_lp = torch.tensor(step.get('old_log_prob', 0.0), dtype=torch.float32, device=device)
    ratio  = torch.exp(log_probs[idx] - old_lp)
    adv    = torch.tensor(step['advantage'], dtype=torch.float32, device=device)
    surr1  = ratio * adv
    surr2  = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * adv
    policy_loss = -torch.min(surr1, surr2)

    # Value loss（clipped）
    ret     = torch.tensor(step['return_'],  dtype=torch.float32, device=device)
    old_val = torch.tensor(step['value'],    dtype=torch.float32, device=device)
    v_clip  = old_val + torch.clamp(value - old_val, -CLIP_EPS, CLIP_EPS)
    value_loss = torch.max((value - ret).pow(2), (v_clip - ret).pow(2))

    # Entropy bonus
    entropy = -(probs * log_probs).sum()

    return policy_loss + VF_COEF * value_loss - ENTROPY_W * entropy


def ppo_update(all_steps, model, optimizer, device):
    """在收集到的所有 steps 上跑 PPO_EPOCHS 轮 mini-batch 更新。"""
    # 全局 advantage 标准化
    advs = [s['advantage'] for s in all_steps if 'advantage' in s]
    if not advs:
        return 0.0
    adv_mean = float(np.mean(advs))
    adv_std  = float(np.std(advs)) + 1e-8
    for s in all_steps:
        if 'advantage' in s:
            s['advantage'] = (s['advantage'] - adv_mean) / adv_std

    total_loss = 0.0
    model.train()
    for _ in range(PPO_EPOCHS):
        random.shuffle(all_steps)
        for mb_start in range(0, len(all_steps), MINI_BATCH):
            mb = all_steps[mb_start: mb_start + MINI_BATCH]
            mb_loss = torch.tensor(0.0)
            n_valid = 0
            for step in mb:
                loss = ppo_step_loss(step, model, device)
                if loss is not None:
                    mb_loss = mb_loss + loss
                    n_valid += 1
            if mb_loss.requires_grad and n_valid > 0:
                optimizer.zero_grad()
                (mb_loss / n_valid).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
                optimizer.step()
                total_loss += mb_loss.item() / n_valid
    return total_loss


# ── 评估 ──────────────────────────────────────────────────────────

def evaluate(model, device, n_games=EVAL_GAMES):
    """
    评估指标：
    - win_rate: 攻方胜率
    - avg_pts: 攻方平均得分
    - trick_win_rate: 攻方平均赢墩率（赢的墩数 / 总墩数）
    - pts_per_trick: 攻方平均每赢一墩得分
    """
    model.eval()
    wins = 0
    total_pts = 0
    total_tricks_won = 0
    total_tricks = 0
    total_trick_pts = 0

    for i in range(n_games):
        try:
            state = GameState()
            state.deal(seed=20000 + i)
            _bid_and_bury(state)

            agents = {}
            for pid in range(4):
                if pid in state.attacker_team:
                    agents[pid] = NNAgent(pid, 'attacker', model, device, greedy=True)
                else:
                    agents[pid] = GreedyPlayer(pid, 'defender')

            attacker_team = set(state.attacker_team)
            all_played = [[] for _ in range(4)]

            def _sv(pid, trick_plays):
                return encode_state(
                    hand=state.hands[pid], all_played=all_played,
                    current_trick=trick_plays, trump_rank=state.trump_rank,
                    trump_suit=state.trump_suit, attacker_points=state.attacker_points,
                    tricks_played=len(state.tricks),
                    hand_sizes=[len(state.hands[p]) for p in range(4)],
                    player_id=pid, current_player=pid,
                )

            n_tricks = 0
            while state.phase == Phase.PLAY:
                leader = state.current_player
                ag = agents[leader]
                if isinstance(ag, NNAgent):
                    lead_cards = ag.choose_lead(state.hands[leader], state.trump_rank,
                                                state.trump_suit, [], _sv(leader, []))
                else:
                    lead_cards = ag.choose_lead(state.hands[leader], state.trump_rank,
                                                state.trump_suit, [])
                state.start_trick(leader, lead_cards)
                current_plays = [(leader, lead_cards)]
                current_winner = leader

                for _ in range(3):
                    player = state.current_player
                    lead_info = LeadInfo(lead_cards, state.trump_rank, state.trump_suit)
                    ag2 = agents[player]
                    if isinstance(ag2, NNAgent):
                        follow = ag2.choose_follow(state.hands[player], lead_info,
                                                   state.trump_rank, state.trump_suit,
                                                   current_winner, _sv(player, current_plays))
                    else:
                        follow = ag2.choose_follow(state.hands[player], lead_info,
                                                   state.trump_rank, state.trump_suit,
                                                   current_winner)
                    state.follow_trick(player, follow)
                    all_played[player].extend(follow)
                    current_plays.append((player, follow))
                    current_winner = get_winner(current_plays, state.trump_rank, state.trump_suit)

                all_played[leader].extend(lead_cards)
                trick_pts = state.current_trick.points()
                state.finish_trick(current_winner)
                n_tricks += 1

                if current_winner in attacker_team:
                    total_tricks_won += 1
                    total_trick_pts += trick_pts

            result = state.get_result()
            total_pts += state.attacker_points
            total_tricks += n_tricks
            if result['winner'] == 'attacker':
                wins += 1
        except Exception:
            pass

    model.train()
    n = max(n_games, 1)
    return {
        'win_rate':       wins / n,
        'avg_pts':        total_pts / n,
        'trick_win_rate': total_tricks_won / max(total_tricks, 1),
        'pts_per_trick':  total_trick_pts / max(total_tricks_won, 1),
    }


# ── 主训练循环 ────────────────────────────────────────────────────

def train(args):
    import multiprocessing as mp
    mp.set_start_method('spawn', force=True)

    device = torch.device('cpu')
    n_workers = args.workers
    phase = args.phase
    print(f"设备: {device}  workers: {n_workers}  阶段: {phase}", flush=True)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    model = PlayNet(hidden=HIDDEN, n_blocks=N_BLOCKS, dropout=DROPOUT).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    start_iter = 0
    best_win_rate = 0.0
    snapshot_pool = []   # list of state_dict（CPU tensor）

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        sd = ckpt.get('model', ckpt.get('state_dict'))
        model.load_state_dict(sd, strict=False)  # value_head 从旧 ckpt 加载时随机初始化
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        start_iter = ckpt.get('iter', 0)
        best_win_rate = ckpt.get('best_win_rate', 0.0)
        # --phase 参数显式指定时优先，否则从 checkpoint 恢复
        if args.force_phase:
            phase = args.phase
            best_win_rate = 0.0   # 重置最佳，避免立刻触发升级
        else:
            phase = ckpt.get('phase', phase)
        snapshot_pool = ckpt.get('snapshot_pool', [])
        print(f"从 {args.resume} 恢复，iter={start_iter}  phase={phase}", flush=True)

    print(f"PlayNet 参数量: {model.param_count():,}", flush=True)
    print(f"每轮 {args.games} 局，共 {args.iters} 轮", flush=True)

    games_per_worker = max(1, args.games // n_workers)

    # 启动持久 worker 进程
    task_queues  = [mp.Queue() for _ in range(n_workers)]
    result_queue = mp.Queue()
    workers = []
    for i in range(n_workers):
        p = mp.Process(target=_worker_loop,
                       args=(task_queues[i], result_queue,
                             HIDDEN, N_BLOCKS, DROPOUT),
                       daemon=True)
        p.start()
        workers.append(p)
    print(f"Worker 进程已启动  快照池大小: {len(snapshot_pool)}", flush=True)

    iter_losses = []
    iter_pts = []
    iter_trick_win = []
    phase_consec = 0   # 连续达标评估次数

    try:
        for it in range(start_iter, args.iters):
            model.train()
            state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
            base_seed = it * args.games

            for w in range(n_workers):
                seeds = list(range(base_seed + w * games_per_worker,
                                   base_seed + (w + 1) * games_per_worker))
                task_queues[w].put((state_dict, snapshot_pool, seeds, phase, TEMPERATURE))

            all_results = []
            for _ in range(n_workers):
                try:
                    all_results.extend(result_queue.get(timeout=30))
                except Exception:
                    pass

            # ── GAE 计算（用当前模型做 value 估计，更新前）──
            game_pts = []
            all_steps_flat = []
            model.eval()
            for (player_steps, result, attacker_team, metrics) in all_results:
                game_pts.append(result['attacker_pts'])
                winner = result['winner']
                levels = result['levels']
                base = 1.0 if winner == 'attacker' else -1.0
                terminal_r = (base + base * levels * 0.3) * TERMINAL_WEIGHT
                for pid, steps in player_steps.items():
                    if not steps:
                        continue
                    compute_gae(steps, terminal_r, model, device)
                    all_steps_flat.extend(steps)

            # ── PPO 更新 ──
            iter_loss = ppo_update(all_steps_flat, model, optimizer, device)

            avg_pts = float(np.mean(game_pts)) if game_pts else 0.0
            iter_losses.append(iter_loss)
            iter_pts.append(avg_pts)

            if (it + 1) % 10 == 0:
                print(f"[{phase}][iter {it+1:5d}]  "
                      f"loss={np.mean(iter_losses[-10:]):.4f}  "
                      f"avg_att_pts={np.mean(iter_pts[-10:]):.1f}  "
                      f"games={len(all_results)}",
                      flush=True)

            # 存快照
            if (it + 1) % SNAPSHOT_EVERY == 0:
                snap = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                snapshot_pool.append(snap)
                if len(snapshot_pool) > MAX_SNAPSHOTS:
                    snapshot_pool.pop(0)

            # 评估
            if (it + 1) % args.eval_every == 0:
                res = evaluate(model, device)
                wr  = res['win_rate']
                ap  = res['avg_pts']
                twr = res['trick_win_rate']
                ppt = res['pts_per_trick']
                print(f"  >> [{phase}] 评估 ({EVAL_GAMES}局 vs greedy):", flush=True)
                print(f"     攻方胜率={wr:.1%}  平均分={ap:.1f}  "
                      f"赢墩率={twr:.1%}  每赢墩得分={ppt:.1f}", flush=True)

                if wr > best_win_rate:
                    best_win_rate = wr
                    path = os.path.join(CHECKPOINT_DIR, "selfplay_best.pt")
                    torch.save({'model': model.state_dict(),
                                'optimizer': optimizer.state_dict(),
                                'iter': it + 1, 'phase': phase,
                                'best_win_rate': best_win_rate,
                                'snapshot_pool': snapshot_pool}, path)
                    print(f"  >> 新最佳 → {path}  (胜率={wr:.1%})", flush=True)

                # 阶段自动升级：连续 N 次评估都达标才升
                if phase == 'a':
                    if wr >= PHASE_A_THRESHOLD:
                        phase_consec += 1
                        print(f"  .. Phase A 达标 {phase_consec}/{PHASE_A_CONSEC}（胜率={wr:.1%}）", flush=True)
                    else:
                        phase_consec = 0
                    if phase_consec >= PHASE_A_CONSEC:
                        phase = 'b'
                        phase_consec = 0
                        print(f"  !! 升级到阶段 B（连续 {PHASE_A_CONSEC} 次胜率 >= {PHASE_A_THRESHOLD:.0%}）", flush=True)
                elif phase == 'b':
                    if wr >= PHASE_B_THRESHOLD:
                        phase_consec += 1
                        print(f"  .. Phase B 达标 {phase_consec}/{PHASE_B_CONSEC}（胜率={wr:.1%}）", flush=True)
                    else:
                        phase_consec = 0
                    if phase_consec >= PHASE_B_CONSEC:
                        phase = 'c'
                        phase_consec = 0
                        print(f"  !! 升级到阶段 C（连续 {PHASE_B_CONSEC} 次胜率 >= {PHASE_B_THRESHOLD:.0%}）", flush=True)

            if (it + 1) % SAVE_EVERY == 0:
                path = os.path.join(CHECKPOINT_DIR, f"selfplay_iter{it+1}.pt")
                torch.save({'model': model.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'iter': it + 1, 'phase': phase,
                            'best_win_rate': best_win_rate,
                            'snapshot_pool': snapshot_pool}, path)
                torch.save({'model': model.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'iter': it + 1, 'phase': phase,
                            'best_win_rate': best_win_rate,
                            'snapshot_pool': snapshot_pool},
                           os.path.join(CHECKPOINT_DIR, "selfplay_latest.pt"))
                print(f"  >> 保存 → {path}", flush=True)

    finally:
        for q in task_queues:
            q.put(None)
        for p in workers:
            p.join(timeout=5)

    print("训练完成。")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', default=None)
    parser.add_argument('--phase', default='a', choices=['a', 'b', 'c'])
    parser.add_argument('--force-phase', action='store_true',
                        help='强制用 --phase 覆盖 checkpoint 里的阶段')
    parser.add_argument('--games', type=int, default=GAMES_PER_ITER)
    parser.add_argument('--iters', type=int, default=MAX_ITERS)
    parser.add_argument('--lr', type=float, default=LR)
    parser.add_argument('--workers', type=int, default=min(7, os.cpu_count() - 1))
    parser.add_argument('--eval-every', type=int, default=EVAL_EVERY)
    args = parser.parse_args()
    train(args)
