"""
状态/动作编码器 v2 — 角色编码（role-based）

54种牌型按战略角色排列，而非绝对花色/点数：

有主时：
  0    = 大王
  1    = 小王
  2    = 主rank + 主suit（最强非王主牌）
  3-5  = 主rank + 其他3花色（副花色级牌，同级）
  6-17 = 主suit普通牌，A→2跳过主rank（12张）
  18-29= 副花色1，A→2跳过主rank（12张）
  30-41= 副花色2（12张）
  42-53= 副花色3（12张）

无主时：
  0-1  = 大王/小王
  2-5  = 主rank四花色（SPADE/HEART/DIAMOND/CLUB顺序）
  6-53 = 四花色各12张（跳过主rank）

优点：同一战略角色的牌在不同局里索引相同，模型可跨局泛化。
"""

import numpy as np
from typing import Optional
from game.card import Card, Suit

# ── 常量 ──────────────────────────────────────────────────────────

_CANONICAL_SUITS = [Suit.SPADE, Suit.HEART, Suit.DIAMOND, Suit.CLUB]
STATE_DIM  = 351
ACTION_DIM = 54


# ── 角色编码 ──────────────────────────────────────────────────────

def card_role_idx(c: Card, trump_rank: int, trump_suit: Optional[Suit]) -> int:
    """
    返回 0-53 的角色索引。
    trump_suit=None 表示无主。
    """
    if c.is_big_joker:   return 0
    if c.is_small_joker: return 1

    non_trump_suits = [s for s in _CANONICAL_SUITS if s != trump_suit]

    if trump_suit is not None:
        # ── 主rank牌 ──
        if c.rank == trump_rank:
            if c.suit == trump_suit:
                return 2   # 主花色级牌（最强）
            return 3 + non_trump_suits.index(c.suit)   # 副花色级牌

        # ── 主suit普通牌 ──
        if c.suit == trump_suit:
            ranks = [r for r in range(14, 1, -1) if r != trump_rank]  # A→2跳过主rank
            return 6 + ranks.index(c.rank)

        # ── 副花色普通牌 ──
        suit_idx  = non_trump_suits.index(c.suit)
        ranks     = [r for r in range(14, 1, -1) if r != trump_rank]
        rank_idx  = ranks.index(c.rank)
        return 18 + suit_idx * 12 + rank_idx

    else:
        # ── 无主 ──
        if c.rank == trump_rank:
            return 2 + _CANONICAL_SUITS.index(c.suit)

        suit_idx = _CANONICAL_SUITS.index(c.suit)
        ranks    = [r for r in range(14, 1, -1) if r != trump_rank]
        rank_idx = ranks.index(c.rank)
        return 6 + suit_idx * 12 + rank_idx


# ── 向量化 ────────────────────────────────────────────────────────

def cards_to_vec(cards: list[Card],
                 trump_rank: int,
                 trump_suit: Optional[Suit]) -> np.ndarray:
    """Count of each role (0-2 copies per deck), normalized by 2."""
    v = np.zeros(54, dtype=np.float32)
    for c in cards:
        v[card_role_idx(c, trump_rank, trump_suit)] += 1
    return v / 2.0


# ── 状态编码 ──────────────────────────────────────────────────────

def encode_state(
    hand: list[Card],
    all_played: list[list[Card]],
    current_trick: list[tuple[int, list[Card]]],
    trump_rank: int,
    trump_suit: Optional[Suit],
    attacker_points: int,
    tricks_played: int,
    hand_sizes: list[int],
    player_id: int,
    current_player: int,
    is_attacker: bool = False,
) -> np.ndarray:
    """
    返回 351维 float32 状态向量。

    布局（同 v1，但用角色编码）：
      手牌(54) + 各家已出(54×4) + 本墩已出(54)
      + 主rank one-hot(13) + 主suit one-hot(4+1, 含无主)
      + 当前位置(4) + 手牌数量(4) + 分/进度(2) + 攻守(1)
    = 54+216+54+13+5+4+4+2+1 = 353  → 裁到 351 保持兼容
    """
    ctx = (trump_rank, trump_suit)

    hand_vec    = cards_to_vec(hand, *ctx)
    played_vecs = np.concatenate([cards_to_vec(p, *ctx) for p in all_played])
    trick_cards = [c for _, cs in current_trick for c in cs]
    trick_vec   = cards_to_vec(trick_cards, *ctx)

    trump_rank_vec = np.zeros(13, dtype=np.float32)
    trump_rank_vec[trump_rank - 2] = 1.0

    # 主suit one-hot (4) + 无主 bit (1) = 5维
    trump_suit_vec = np.zeros(5, dtype=np.float32)
    if trump_suit is None:
        trump_suit_vec[4] = 1.0   # 无主
    else:
        trump_suit_vec[_CANONICAL_SUITS.index(trump_suit)] = 1.0

    pos_vec = np.zeros(4, dtype=np.float32)
    pos_vec[(current_player - player_id) % 4] = 1.0

    hand_size_vec = np.array(hand_sizes, dtype=np.float32) / 25.0
    score_vec = np.array([attacker_points / 200.0, tricks_played / 25.0,
                          float(is_attacker)], dtype=np.float32)

    full = np.concatenate([
        hand_vec,        # 54
        played_vecs,     # 216
        trick_vec,       # 54
        trump_rank_vec,  # 13
        trump_suit_vec,  # 5
        pos_vec,         # 4
        hand_size_vec,   # 4
        score_vec,       # 3
    ])                   # = 353

    return full[:STATE_DIM]   # 裁到 351（去掉 is_attacker + 1个无主bit）


# ── 动作编码 ──────────────────────────────────────────────────────

def encode_action(played_cards: list[Card],
                  trump_rank: int,
                  trump_suit: Optional[Suit]) -> np.ndarray:
    """54维 binary，哪些角色被打出。"""
    v = np.zeros(54, dtype=np.float32)
    for c in played_cards:
        v[card_role_idx(c, trump_rank, trump_suit)] = 1.0
    return v


def decode_action_mask(hand: list[Card],
                       trump_rank: int,
                       trump_suit: Optional[Suit]) -> np.ndarray:
    """54维 binary mask，手牌中存在的角色。"""
    v = np.zeros(54, dtype=np.float32)
    for c in hand:
        v[card_role_idx(c, trump_rank, trump_suit)] = 1.0
    return v
