"""
升级（80分）牌类定义

两副牌共108张：
- 普通牌：52张 × 2 = 104张
- 大王 × 2，小王 × 2
"""

from enum import Enum
from dataclasses import dataclass
from typing import Optional


class Suit(Enum):
    SPADE = "♠"
    HEART = "♥"
    DIAMOND = "♦"
    CLUB = "♣"
    JOKER = "🃏"


RANK_NAMES = {
    2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7",
    8: "8", 9: "9", 10: "10", 11: "J", 12: "Q", 13: "K", 14: "A",
    20: "小王", 30: "大王",
}

# 计分牌
POINT_CARDS = {5: 5, 10: 10, 13: 10}  # rank -> points (K=13)


@dataclass(frozen=True)
class Card:
    suit: Suit
    rank: int  # 2-14 普通牌；20=小王，30=大王

    def __str__(self):
        if self.suit == Suit.JOKER:
            return RANK_NAMES[self.rank]
        return f"{RANK_NAMES[self.rank]}{self.suit.value}"

    def __repr__(self):
        return str(self)

    @property
    def is_joker(self) -> bool:
        return self.suit == Suit.JOKER

    @property
    def is_big_joker(self) -> bool:
        return self.suit == Suit.JOKER and self.rank == 30

    @property
    def is_small_joker(self) -> bool:
        return self.suit == Suit.JOKER and self.rank == 20

    @property
    def points(self) -> int:
        return POINT_CARDS.get(self.rank, 0)

    def is_trump(self, trump_rank: int, trump_suit: Suit) -> bool:
        """是否是主牌"""
        if self.is_joker:
            return True
        if self.rank == trump_rank:
            return True
        if self.suit == trump_suit:
            return True
        return False

    def suit_order(self) -> int:
        """非主牌按rank排序"""
        return self.rank


# 小王、大王常量
SMALL_JOKER = Card(Suit.JOKER, 20)
BIG_JOKER = Card(Suit.JOKER, 30)


def make_deck() -> list[Card]:
    """生成两副牌（108张）"""
    deck = []
    for _ in range(2):
        for suit in [Suit.SPADE, Suit.HEART, Suit.DIAMOND, Suit.CLUB]:
            for rank in range(2, 15):  # 2-14(A)
                deck.append(Card(suit, rank))
        deck.append(SMALL_JOKER)
        deck.append(BIG_JOKER)
    return deck
