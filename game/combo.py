"""
出牌组合识别：单张、对子、拖拉机、甩牌

升级出牌规则：
- 单张 (single)
- 对子 (pair): 两张相同的牌
- 拖拉机 (tractor): 连续对子，至少2对，同类别内连续
- 甩牌 (throw): 领出时同时打多种组合（单+对+拖等）

拖拉机连续性判断统一使用 rules._find_tractors_in_group。
"""

from collections import Counter
from dataclasses import dataclass
from typing import Optional
from .card import Card, Suit
from .rules import _find_tractors_in_group


@dataclass
class Combo:
    """一手牌的组合类型"""
    cards: list[Card]
    combo_type: str      # 'single', 'pair', 'tractor', 'throw', 'invalid'
    suit: Optional[Suit] # 有效花色（None表示主牌）
    is_trump: bool

    def __len__(self):
        return len(self.cards)

    def __str__(self):
        return f"{self.combo_type}({', '.join(str(c) for c in self.cards)})"


def _get_effective_suit(card: Card, trump_rank: int, trump_suit: Suit) -> Optional[Suit]:
    """返回牌的有效花色（主牌返回None）"""
    if card.is_trump(trump_rank, trump_suit):
        return None
    return card.suit


def identify_combo(cards: list[Card], trump_rank: int, trump_suit: Suit) -> Combo:
    """识别一手牌的出牌类型"""
    n = len(cards)
    if n == 0:
        return Combo(cards, 'invalid', None, False)

    suits = set(_get_effective_suit(c, trump_rank, trump_suit) for c in cards)
    is_trump = None in suits
    all_same_group = len(suits) == 1

    if n == 1:
        eff_suit = _get_effective_suit(cards[0], trump_rank, trump_suit)
        return Combo(cards, 'single', eff_suit, is_trump)

    if not all_same_group:
        return Combo(cards, 'throw', None, False)

    counter = Counter(cards)

    if n == 2:
        if list(counter.values()) == [2]:
            eff_suit = _get_effective_suit(cards[0], trump_rank, trump_suit)
            return Combo(cards, 'pair', eff_suit, is_trump)
        return Combo(cards, 'invalid', None, is_trump)

    # 拖拉机：所有牌必须成对，且全部牌构成一个连续拖拉机
    if all(v == 2 for v in counter.values()):
        tractors = _find_tractors_in_group(cards, trump_rank, trump_suit, is_trump)
        if any(len(t) == n for t in tractors):
            eff_suit = None if is_trump else _get_effective_suit(cards[0], trump_rank, trump_suit)
            return Combo(cards, 'tractor', eff_suit, is_trump)

    # 甩牌（同花色内多种组合混合，领出时合法）
    eff_suit = _get_effective_suit(cards[0], trump_rank, trump_suit) if all_same_group else None
    return Combo(cards, 'throw', eff_suit, is_trump)
