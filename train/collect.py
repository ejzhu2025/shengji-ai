"""
自博弈数据收集 v2

改进：
- trump_rank 随机化（2-A）
- 叫主随机化（随机玩家、随机花色、双王可叫无主）
- 使用 role-based 角色编码

用法:
  python -m train.collect --games 10000 --out data/greedy_10k.npz
"""

import argparse
import os
import sys
import random
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from game.card import Card, Suit
from game.state import GameState, Phase
from game.rules import get_winner, LeadInfo
from ai.greedy import GreedyPlayer, _enumerate_leads
from train.nn_agent import _enumerate_follows
from train.encoder import encode_state, encode_action, decode_action_mask, card_role_idx, STATE_DIM


def _setup_game(state: GameState, rng: random.Random):
    """随机化 trump_rank 和叫主，模拟真实游戏多样性。"""
    # 随机 trump_rank：2-A
    state.trump_rank = rng.randint(2, 14)

    # 找叫主最强者（全4家竞争）
    best_pid, best_suit, best_level = None, None, 0

    for pid in range(4):
        hand = state.hands[pid]

        # 双大王/双小王 → 可叫无主
        big  = sum(1 for c in hand if c.is_big_joker)
        small = sum(1 for c in hand if c.is_small_joker)
        if (big >= 2 or small >= 2) and rng.random() < 0.35:
            # 35% 概率叫无主
            if best_level < 3:
                best_pid, best_suit, best_level = pid, None, 3
            continue

        for s in rng.sample([Suit.SPADE, Suit.HEART, Suit.DIAMOND, Suit.CLUB], 4):
            cnt = sum(1 for c in hand if c.rank == state.trump_rank and c.suit == s)
            if cnt >= 2 and best_level < 2:
                best_pid, best_suit, best_level = pid, s, 2
            elif cnt >= 1 and best_level < 1:
                best_pid, best_suit, best_level = pid, s, 1

    # 没人叫主：随机选一个玩家叫随机花色（level=1）
    if best_level == 0:
        best_pid  = rng.randint(0, 3)
        best_suit = rng.choice([Suit.SPADE, Suit.HEART, Suit.DIAMOND, Suit.CLUB])
        best_level = 1

    state.trump_suit = best_suit
    state.winning_bid = type('Bid', (), {
        'player': best_pid, 'suit': best_suit, 'level': best_level
    })()
    state.finalize_bid()


MAX_CANDS = 48   # 每步最多保留候选数
MAX_ROLES = 8    # 每个候选最多几个不同 role_idx（对子/拖拉机不超过8）


def _encode_candidates(candidates: list, chosen: list, tr: int, ts):
    """
    把候选列表编码为纯数字数组，避免存 Card 对象。

    返回:
      cand_arr  : (MAX_CANDS, MAX_ROLES) int8，role_idx，-1=padding
      n_cands   : int，有效候选数
      label_idx : int，贪心选的候选索引
    """
    cand_arr = np.full((MAX_CANDS, MAX_ROLES), -1, dtype=np.int8)
    chosen_key = tuple(sorted(card_role_idx(c, tr, ts) for c in chosen))
    label_idx = 0

    for i, cand in enumerate(candidates[:MAX_CANDS]):
        idxs = sorted({card_role_idx(c, tr, ts) for c in cand})
        for j, idx in enumerate(idxs[:MAX_ROLES]):
            cand_arr[i, j] = idx
        key = tuple(idxs)
        if key == chosen_key:
            label_idx = i

    return cand_arr, min(len(candidates), MAX_CANDS), label_idx


def run_one_game(seed: int) -> list[dict]:
    """
    跑一局，返回所有出牌决策点。
    每个决策点：
      state      : np.ndarray STATE_DIM
      action     : np.ndarray 54  (role-based binary, 旧格式兼容)
      mask       : np.ndarray 54
      candidates : list[list[Card]]  所有合法候选
      label_idx  : int  贪心选的候选索引（交叉熵 label）
      player     : int
      phase_tag  : str  'lead' | 'follow'
    """
    rng = random.Random(seed)
    state = GameState()
    state.deal(seed=seed)
    _setup_game(state, rng)

    players = {p: GreedyPlayer(p, 'defender' if p in state.defender_team else 'attacker')
               for p in range(4)}

    dealer = state.dealer
    kitty = players[dealer].choose_bury(
        state.hands[dealer], state.trump_rank, state.trump_suit)
    state.bury_cards(dealer, kitty)

    all_played = [[] for _ in range(4)]
    samples = []

    tr = state.trump_rank
    ts = state.trump_suit

    def _build_state(player_id, current_trick_plays):
        return encode_state(
            hand=state.hands[player_id],
            all_played=all_played,
            current_trick=current_trick_plays,
            trump_rank=tr,
            trump_suit=ts,
            attacker_points=state.attacker_points,
            tricks_played=len(state.tricks),
            hand_sizes=[len(state.hands[p]) for p in range(4)],
            player_id=player_id,
            current_player=player_id,
            is_attacker=(player_id in state.attacker_team),
        )

    while state.phase == Phase.PLAY:
        leader = state.current_player
        hand   = state.hands[leader]
        lead_candidates = _enumerate_leads(hand, tr, ts) or [hand[:1]]
        lead_cards = players[leader].choose_lead(hand, tr, ts, [])

        sv                        = _build_state(leader, [])
        av                        = encode_action(lead_cards, tr, ts)
        mask                      = decode_action_mask(hand, tr, ts)
        cand_arr, n_cands, label  = _encode_candidates(lead_candidates, lead_cards, tr, ts)
        samples.append({'state': sv, 'action': av, 'mask': mask,
                        'cand_arr': cand_arr, 'n_cands': n_cands, 'label_idx': label,
                        'player': leader, 'phase_tag': 'lead'})

        state.start_trick(leader, lead_cards)
        current_plays  = [(leader, lead_cards)]
        current_winner = leader

        for _ in range(3):
            player    = state.current_player
            hand      = state.hands[player]
            lead_info = LeadInfo(lead_cards, tr, ts)
            follow_candidates = _enumerate_follows(hand, lead_info, tr, ts)
            follow    = players[player].choose_follow(hand, lead_info, tr, ts, current_winner)

            sv                        = _build_state(player, current_plays)
            av                        = encode_action(follow, tr, ts)
            mask                      = decode_action_mask(hand, tr, ts)
            cand_arr, n_cands, label  = _encode_candidates(follow_candidates, follow, tr, ts)
            samples.append({'state': sv, 'action': av, 'mask': mask,
                            'cand_arr': cand_arr, 'n_cands': n_cands, 'label_idx': label,
                            'player': player, 'phase_tag': 'follow'})

            state.follow_trick(player, follow)
            all_played[player].extend(follow)
            current_plays.append((player, follow))
            current_winner = get_winner(current_plays, tr, ts)

        all_played[leader].extend(lead_cards)
        winner = get_winner(current_plays, tr, ts)
        state.finish_trick(winner)

    return samples


def collect(n_games: int, out_path: str, seed_offset: int = 0):
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else '.', exist_ok=True)

    all_states, all_actions, all_masks, all_phases = [], [], [], []
    all_labels, all_cand_arrs, all_n_cands = [], [], []
    errors = 0

    for i in tqdm(range(n_games), desc="生成对局"):
        try:
            samples = run_one_game(seed=seed_offset + i)
            for s in samples:
                all_states.append(s['state'])
                all_actions.append(s['action'])
                all_masks.append(s['mask'])
                all_phases.append(0 if s['phase_tag'] == 'lead' else 1)
                all_labels.append(s['label_idx'])
                all_cand_arrs.append(s['cand_arr'])
                all_n_cands.append(s['n_cands'])
        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"  局{i} 出错: {e}")

    states     = np.array(all_states,     dtype=np.float32)
    actions    = np.array(all_actions,    dtype=np.float32)
    masks      = np.array(all_masks,      dtype=np.float32)
    phases     = np.array(all_phases,     dtype=np.int8)
    labels     = np.array(all_labels,     dtype=np.int8)
    cand_arrs  = np.array(all_cand_arrs,  dtype=np.int8)    # (N, MAX_CANDS, MAX_ROLES)
    n_cands    = np.array(all_n_cands,    dtype=np.int8)    # (N,)

    np.savez_compressed(out_path, states=states, actions=actions,
                        masks=masks, phases=phases,
                        labels=labels, cand_arrs=cand_arrs, n_cands=n_cands)
    print(f"\n保存 {len(states)} 条样本 → {out_path}")
    print(f"  state shape: {states.shape}")
    print(f"  错误局数: {errors}/{n_games}")
    print(f"  领出: {(phases==0).sum()}  跟牌: {(phases==1).sum()}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--games',  type=int, default=5000)
    parser.add_argument('--out',    default='data/greedy_5k.npz')
    parser.add_argument('--seed',   type=int, default=0)
    args = parser.parse_args()
    collect(args.games, args.out, args.seed)
