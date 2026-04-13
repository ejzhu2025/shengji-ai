"""
神经网络智能体

用 PlayNet 模型做出牌决策：
- 枚举所有合法牌型
- 用模型对每种牌型评分（取该牌型中各role_idx的logit均值）
- Softmax 采样（训练时）/ 贪心选最高分（推理时）
- 记录 (state_vec, candidates, selected_idx) 供事后反向传播
"""

from __future__ import annotations
import torch
import numpy as np
from collections import Counter
from typing import Optional, TYPE_CHECKING

from game.card import Card, Suit
from game.rules import (get_required_follow, effective_suit,
                        _find_tractors_in_group, LeadInfo)
from train.encoder import (encode_state, decode_action_mask,
                            card_role_idx, STATE_DIM)
from ai.greedy import _enumerate_leads

if TYPE_CHECKING:
    from train.model import PlayNet


def _score_candidates(candidates: list[list[Card]],
                      logits: torch.Tensor,
                      trump_rank: int,
                      trump_suit) -> torch.Tensor:
    """
    对每个候选牌型评分：取该牌型中所有 role_idx logit 的均值
    candidates: 候选牌型列表
    logits: (54,) float tensor
    返回: (N,) float tensor
    """
    scores = []
    for combo in candidates:
        idxs = list({card_role_idx(c, trump_rank, trump_suit) for c in combo})
        scores.append(logits[idxs].mean())
    return torch.stack(scores)


def _enumerate_follows(hand: list[Card], lead: LeadInfo,
                       trump_rank: int, trump_suit: Suit) -> list[list[Card]]:
    """
    枚举所有合法跟牌组合：必打牌固定，自由牌枚举所有可能组合
    """
    required = get_required_follow(hand, lead, trump_rank, trump_suit)
    free_n = lead.n - len(required)

    if free_n <= 0:
        return [required[:lead.n]]

    req_cnt = Counter(required)
    hand_cnt = Counter(hand)
    for c, n in req_cnt.items():
        hand_cnt[c] -= n
    free_pool = [c for c, n in hand_cnt.items() for _ in range(max(0, n))]

    if not free_pool:
        return [required]

    # 按 role_idx 去重，每种只保留一张代表
    unique_cards = list({card_role_idx(c, trump_rank, trump_suit): c
                         for c in free_pool}.values())

    # free_n 大时：只枚举"每个自由槽独立选一张"的候选（快速，覆盖主要策略差异）
    if free_n > 3 or len(unique_cards) ** free_n > 512:
        seen = set()
        results = []
        pool_cnt = Counter(free_pool)
        for c in unique_cards:
            key = (card_role_idx(c, trump_rank, trump_suit),)
            if key not in seen:
                seen.add(key)
                # 优先填 c，不超过实际数量，剩余从 pool 补齐
                tmp = Counter(pool_cnt)
                combo = []
                take = min(free_n, tmp[c])
                combo.extend([c] * take)
                tmp[c] -= take
                for oc, on in tmp.items():
                    if len(combo) >= free_n:
                        break
                    t = min(free_n - len(combo), on)
                    combo.extend([oc] * t)
                results.append(required + combo)
        return results if results else [required + free_pool[:free_n]]

    # free_n <= 3：完整枚举
    seen = set()
    results = []
    MAX_CANDIDATES = 64

    def _pick(pool_cnt, chosen, need):
        if len(results) >= MAX_CANDIDATES:
            return
        if need == 0:
            key = tuple(sorted(card_role_idx(c, trump_rank, trump_suit) for c in chosen))
            if key not in seen:
                seen.add(key)
                results.append(required + chosen)
            return
        for c in list(pool_cnt.keys()):
            if pool_cnt[c] <= 0:
                continue
            pool_cnt[c] -= 1
            _pick(pool_cnt, chosen + [c], need - 1)
            pool_cnt[c] += 1

    pool_cnt = Counter(free_pool)
    _pick(pool_cnt, [], free_n)
    return results if results else [required + free_pool[:free_n]]


class NNAgent:
    """
    用于自博弈的神经网络智能体
    """

    def __init__(self, player_id: int, team: str,
                 model: "PlayNet", device: torch.device,
                 temperature: float = 1.0, greedy: bool = False):
        self.player_id = player_id
        self.team = team
        self.model = model
        self.device = device
        self.temperature = temperature
        self.greedy = greedy

        self._steps: list[dict] = []
        self._trump_rank: int = 2
        self._trump_suit = None

    @property
    def partner_id(self) -> int:
        return (self.player_id + 2) % 4

    def _select(self, candidates: list[list[Card]],
                state_vec: np.ndarray,
                hand: list[Card],
                trump_rank: int,
                trump_suit) -> list[Card]:
        """核心选牌逻辑：模型评分 → 采样/贪心"""
        if len(candidates) == 1:
            self._steps.append({
                'state_vec': state_vec,
                'hand': list(hand),
                'candidates': candidates,
                'selected_idx': 0,
                'trump_rank': trump_rank,
                'trump_suit': trump_suit,
            })
            return candidates[0]

        state_t = torch.FloatTensor(state_vec).unsqueeze(0).to(self.device)
        mask_t  = torch.FloatTensor(
            decode_action_mask(hand, trump_rank, trump_suit)
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(state_t, mask_t).squeeze(0)

        scores = _score_candidates(candidates, logits, trump_rank, trump_suit)
        scores_t = scores / self.temperature
        log_probs = torch.log_softmax(scores_t, dim=0)

        if self.greedy:
            idx = scores.argmax().item()
        else:
            probs = torch.exp(log_probs)
            idx = torch.multinomial(probs, 1).item()

        self._steps.append({
            'state_vec': state_vec,
            'hand': list(hand),
            'candidates': candidates,
            'selected_idx': idx,
            'old_log_prob': log_probs[idx].item(),
            'trump_rank': trump_rank,
            'trump_suit': trump_suit,
        })
        return candidates[idx]

    def choose_lead(self, hand: list[Card], trump_rank: int,
                    trump_suit: Suit, history: list,
                    state_vec: np.ndarray = None) -> list[Card]:
        self._trump_rank = trump_rank
        self._trump_suit = trump_suit
        candidates = _enumerate_leads(hand, trump_rank, trump_suit)
        if not candidates:
            return [hand[0]]
        sv = state_vec if state_vec is not None else np.zeros(STATE_DIM, np.float32)
        return self._select(candidates, sv, hand, trump_rank, trump_suit)

    def choose_follow(self, hand: list[Card], lead: LeadInfo,
                      trump_rank: int, trump_suit: Suit,
                      current_winner: int,
                      state_vec: np.ndarray = None) -> list[Card]:
        self._trump_rank = trump_rank
        self._trump_suit = trump_suit
        candidates = _enumerate_follows(hand, lead, trump_rank, trump_suit)
        sv = state_vec if state_vec is not None else np.zeros(STATE_DIM, np.float32)
        return self._select(candidates, sv, hand, trump_rank, trump_suit)

    def choose_bury(self, hand: list[Card], trump_rank: int,
                    trump_suit: Suit, n: int = 8) -> list[Card]:
        from ai.greedy import GreedyPlayer
        tmp = GreedyPlayer(self.player_id, self.team)
        return tmp.choose_bury(hand, trump_rank, trump_suit, n)

    def reset(self):
        self._steps.clear()

    def get_trajectory(self) -> list[dict]:
        return list(self._steps)
