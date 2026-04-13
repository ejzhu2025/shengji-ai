"""
贪心策略AI（升级规则）

领出：枚举所有合法牌型（单张、对子、拖拉机、甩牌），按策略评分选最优
跟牌：按 rules.get_required_follow 确定必打牌，剩余按策略垫牌
"""

from collections import Counter
from typing import Optional, TYPE_CHECKING
from game.card import Card, Suit
from game.rules import (card_trump_power, get_required_follow,
                         effective_suit, _find_tractors_in_group, LeadInfo)

if TYPE_CHECKING:
    from ai.inference import CardTracker


def _enumerate_leads(hand: list[Card], trump_rank: int,
                     trump_suit: Suit) -> list[list[Card]]:
    """
    枚举手牌中所有合法领出组合：
    - 单张、对子、拖拉机（所有长度）
    - 甩牌（同有效花色内的混合结构）
    """
    results = []

    # 按有效花色分组
    groups: dict[Optional[Suit], list[Card]] = {}
    for c in hand:
        es = effective_suit(c, trump_rank, trump_suit)
        groups.setdefault(es, []).append(c)

    for es, cards in groups.items():
        is_trump = (es is None)
        counter = Counter(cards)

        # ── 单张 ──
        for c in counter:
            results.append([c])

        # ── 对子 ──
        pairs_available = [c for c, n in counter.items() if n >= 2]
        for c in pairs_available:
            results.append([c, c])

        # ── 拖拉机（各种长度和起始位置）──
        tractors = _find_tractors_in_group(cards, trump_rank, trump_suit, is_trump)
        for t in tractors:
            n_total = len(t) // 2
            for n in range(2, n_total + 1):
                for start in range(n_total - n + 1):
                    results.append(t[start * 2:(start + n) * 2])

        # ── 甩牌：拖拉机 + 其余同花色牌 ──
        for t in tractors:
            t_cnt = Counter(t)
            remaining = counter.copy()
            for c, n in t_cnt.items():
                remaining[c] -= n
                if remaining[c] <= 0:
                    del remaining[c]

            # 拖拉机 + 单张
            for c in remaining:
                results.append(list(t) + [c])

            # 拖拉机 + 对子
            for c, n in remaining.items():
                if n >= 2:
                    results.append(list(t) + [c, c])

            # 拖拉机 + 对子 + 单张
            for c_pair, n_pair in remaining.items():
                if n_pair < 2:
                    continue
                rem2 = remaining.copy()
                rem2[c_pair] -= 2
                if rem2[c_pair] <= 0:
                    del rem2[c_pair]
                for c_single in rem2:
                    results.append(list(t) + [c_pair, c_pair, c_single])

        # ── 甩牌：对子 + 单张 ──
        for c_pair in pairs_available:
            rem = counter.copy()
            rem[c_pair] -= 2
            if rem[c_pair] <= 0:
                del rem[c_pair]
            for c_single in rem:
                results.append([c_pair, c_pair, c_single])

        # ── 甩牌：多对子 ──
        for i, cp1 in enumerate(pairs_available):
            for cp2 in pairs_available[i + 1:]:
                results.append([cp1, cp1, cp2, cp2])

    return results


def _lead_score(combo: list[Card], trump_rank: int, trump_suit: Suit,
                is_defender: bool) -> float:
    """
    领出评分（越高越优先选择）

    策略：
    - 守方：优先出强主牌（消耗攻方主牌），其次出高副牌测试
    - 攻方：优先出能赢的非主高牌收分，避免浪费强主
    - 通用：牌型越长越好，可测试对手手牌
    """
    n = len(combo)
    is_trump_combo = any(c.is_trump(trump_rank, trump_suit) for c in combo)

    if is_trump_combo:
        max_power = max(card_trump_power(c, trump_rank, trump_suit) for c in combo)
        min_power = min(card_trump_power(c, trump_rank, trump_suit) for c in combo)
        avg_power = sum(card_trump_power(c, trump_rank, trump_suit) for c in combo) / n

        if is_defender:
            # 守方：主牌越强越好领，用来消耗攻方
            return avg_power * 0.5 + max_power * 0.3 + n * 500
        else:
            # 攻方：主牌留着截主，不要轻易领出（除非是最强的）
            if max_power >= 9000:  # 王牌
                return avg_power * 0.3 + n * 200
            return avg_power * 0.1 + n * 100  # 低主牌不优先领
    else:
        max_rank = max(c.rank for c in combo)
        pts = sum(c.points for c in combo)

        if is_defender:
            # 守方：副花色领出，优先试出攻方的高牌
            return max_rank * 10 + n * 300 - pts * 5
        else:
            # 攻方：副花色领高牌收分
            return max_rank * 15 + n * 400 + pts * 10


class GreedyPlayer:
    def __init__(self, player_id: int, team: str):
        self.player_id = player_id
        self.team = team  # 'attacker' or 'defender'
        self.tracker: Optional["CardTracker"] = None

    def set_tracker(self, tracker: "CardTracker"):
        self.tracker = tracker

    @property
    def is_defender(self) -> bool:
        return self.team == 'defender'

    @property
    def partner_id(self) -> int:
        return (self.player_id + 2) % 4

    def choose_bid(self, hand: list[Card], trump_rank: int) -> tuple[Optional[Suit], int]:
        """返回 (suit, level): level=0不叫, 1=单张, 2=对子"""
        best_suit = None
        best_level = 0

        for suit in [Suit.SPADE, Suit.HEART, Suit.DIAMOND, Suit.CLUB]:
            same_rank = [c for c in hand if c.rank == trump_rank and c.suit == suit]
            if len(same_rank) >= 2 and best_level < 2:
                best_suit = suit; best_level = 2
            elif len(same_rank) >= 1 and best_level < 1:
                best_suit = suit; best_level = 1

        big = sum(1 for c in hand if c.is_big_joker)
        small = sum(1 for c in hand if c.is_small_joker)
        if big >= 2 or small >= 2:
            best_suit = None; best_level = 3

        return best_suit, best_level

    def choose_bury(self, hand: list[Card], trump_rank: int,
                    trump_suit: Suit, n: int = 8) -> list[Card]:
        """选择埋底：优先埋非主小牌"""
        non_trump = [c for c in hand if not c.is_trump(trump_rank, trump_suit)]
        non_trump_no_pts = sorted([c for c in non_trump if c.points == 0],
                                  key=lambda c: c.rank)
        candidates = non_trump_no_pts[:n]

        if len(candidates) < n:
            rest = sorted([c for c in non_trump if c not in candidates],
                          key=lambda c: c.rank)
            candidates += rest[:n - len(candidates)]

        if len(candidates) < n:
            trump_sorted = sorted(
                [c for c in hand
                 if c.is_trump(trump_rank, trump_suit) and c not in candidates],
                key=lambda c: card_trump_power(c, trump_rank, trump_suit)
            )
            candidates += trump_sorted[:n - len(candidates)]

        return candidates[:n]

    def choose_lead(self, hand: list[Card], trump_rank: int,
                    trump_suit: Suit, history: list) -> list[Card]:
        """
        领出：枚举所有合法牌型，按策略评分选最优
        """
        if self.tracker:
            return self._inference_lead(hand, trump_rank, trump_suit)

        return self._basic_lead(hand, trump_rank, trump_suit)

    def _basic_lead(self, hand: list[Card], trump_rank: int,
                    trump_suit: Suit) -> list[Card]:
        candidates = _enumerate_leads(hand, trump_rank, trump_suit)
        if not candidates:
            return [hand[0]]

        best = max(candidates,
                   key=lambda c: _lead_score(c, trump_rank, trump_suit, self.is_defender))
        return best

    def _inference_lead(self, hand: list[Card], trump_rank: int,
                        trump_suit: Suit) -> list[Card]:
        """结合推理选择领出：优先找对手空门花色"""
        opponents = [(self.player_id + 1) % 4, (self.player_id + 3) % 4]

        # 找对手已断色的副花色，选最高牌领出
        if not self.is_defender:
            for suit in [Suit.SPADE, Suit.HEART, Suit.DIAMOND, Suit.CLUB]:
                if suit == trump_suit:
                    continue
                all_void = all(suit in self.tracker.void_suits.get(p, set())
                               for p in opponents)
                suit_cards = [c for c in hand
                              if not c.is_trump(trump_rank, trump_suit)
                              and c.suit == suit]
                if suit_cards and not all_void:
                    # 找该花色最佳牌型
                    suit_leads = [c for c in _enumerate_leads(hand, trump_rank, trump_suit)
                                  if all(not cc.is_trump(trump_rank, trump_suit)
                                         and cc.suit == suit for cc in c)]
                    if suit_leads:
                        return max(suit_leads,
                                   key=lambda c: _lead_score(c, trump_rank, trump_suit, False))

        return self._basic_lead(hand, trump_rank, trump_suit)

    def choose_follow(self, hand: list[Card], lead: LeadInfo,
                      trump_rank: int, trump_suit: Suit,
                      current_winner: int) -> list[Card]:
        """严格跟牌：必打牌 + 策略垫牌"""
        n = lead.n
        ts = trump_suit
        partner_winning = (current_winner == self.partner_id)

        required = get_required_follow(hand, lead, trump_rank, ts)
        forced_set = list(required)

        free_n = n - len(forced_set)
        if free_n <= 0:
            return forced_set[:n]

        # 从剩余手牌中选自由牌
        forced_counter = Counter(forced_set)
        hand_counter = Counter(hand)
        for c, cnt in forced_counter.items():
            hand_counter[c] -= cnt

        free_pool = [c for c, cnt in hand_counter.items() for _ in range(max(0, cnt))]
        if not free_pool:
            return forced_set[:n]

        if partner_winning:
            free_pool.sort(key=lambda c: -c.points)   # 队友赢：扔分
        else:
            free_pool.sort(key=lambda c: (c.points, c.rank))  # 对手赢：扔垃圾

        return (forced_set + free_pool)[:n]
