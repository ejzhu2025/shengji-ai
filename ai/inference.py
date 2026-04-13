"""
AI推理模型：根据场上出牌情况推断对手手牌概率

追踪信息：
1. 已出的牌 → 剩余牌的分布
2. 跟牌时没跟某花色 → 该玩家该花色已空
3. 出牌行为 → 推断手牌组合（对子、拖拉机概率）
"""

from collections import defaultdict, Counter
from itertools import combinations
from typing import Optional
from game.card import Card, Suit, make_deck, SMALL_JOKER, BIG_JOKER
from game.combo import _get_effective_suit


class CardTracker:
    """追踪场上信息，推断各玩家手牌概率"""

    def __init__(self, trump_rank: int, trump_suit: Suit, player_id: int, num_players: int = 4):
        self.trump_rank = trump_rank
        self.trump_suit = trump_suit
        self.player_id = player_id
        self.num_players = num_players

        # 所有牌（两副108张）
        self.all_cards = make_deck()

        # 已知信息
        self.played_cards: list[Card] = []          # 所有已出的牌
        self.known_hand: dict[int, list[Card]] = defaultdict(list)  # 自己手牌（已知）

        # 各玩家已知空缺花色（跟牌时没跟）
        # void_suits[player] = {suit: True}
        self.void_suits: dict[int, set] = defaultdict(set)

        # 各玩家出过的牌（用于行为分析）
        self.player_played: dict[int, list[Card]] = defaultdict(list)

        # 各玩家展示过的组合（暗示手牌结构）
        self.player_combos: dict[int, list[str]] = defaultdict(list)  # 'pair', 'tractor'

    def record_play(self, player: int, cards: list[Card],
                    lead_suit: Optional[Suit], lead_is_trump: bool, is_leader: bool):
        """记录一次出牌"""
        self.played_cards.extend(cards)
        self.player_played[player].extend(cards)

        # 推断空缺花色
        if not is_leader:
            # 跟牌：看是否跟上
            has_matching = any(self._is_matching(c, lead_suit, lead_is_trump) for c in cards)
            if not has_matching:
                if lead_is_trump:
                    self.void_suits[player].add('trump')
                else:
                    self.void_suits[player].add(lead_suit)

        # 记录展示的组合
        if len(cards) == 2 and len(set(cards)) == 1:
            self.player_combos[player].append('pair')
        elif len(cards) >= 4 and all(
            cards.count(c) == 2 for c in set(cards)
        ):
            self.player_combos[player].append('tractor')

    def _is_matching(self, card: Card, lead_suit: Optional[Suit], lead_is_trump: bool) -> bool:
        if lead_is_trump:
            return card.is_trump(self.trump_rank, self.trump_suit)
        return _get_effective_suit(card, self.trump_rank, self.trump_suit) == lead_suit

    @property
    def remaining_cards(self) -> list[Card]:
        """推算还未出过的牌"""
        played_counter = Counter(self.played_cards)
        remaining = []
        for card in self.all_cards:
            if played_counter[card] > 0:
                played_counter[card] -= 1
            else:
                remaining.append(card)
        return remaining

    def remaining_by_suit(self, suit: Optional[Suit]) -> list[Card]:
        """某花色剩余的牌"""
        remaining = self.remaining_cards
        if suit is None:  # 主牌
            return [c for c in remaining if c.is_trump(self.trump_rank, self.trump_suit)]
        return [c for c in remaining
                if not c.is_trump(self.trump_rank, self.trump_suit) and c.suit == suit]

    def remaining_of_rank(self, rank: int) -> list[Card]:
        """某点数剩余的牌"""
        return [c for c in self.remaining_cards if c.rank == rank]

    def pair_probability(self, rank: int, target_player: int,
                         hand_size: int) -> float:
        """
        估算target_player持有rank对子的概率
        基于：
        - 该rank剩余张数
        - 玩家手牌大小
        - 玩家已知空缺（如果该suit已空则为0）
        """
        remaining = self.remaining_of_rank(rank)
        n_remaining = len(remaining)

        if n_remaining < 2:
            return 0.0

        # 总剩余牌数（不含自己手牌和已知信息）
        total_remaining = len(self.remaining_cards)

        if total_remaining < hand_size:
            hand_size = total_remaining

        if hand_size < 2 or total_remaining < 2:
            return 0.0

        # P(玩家有两张rank) ≈ C(n_remaining,2) / C(total_remaining,2) * (hand_size*(hand_size-1)/2)
        # 超几何分布近似
        from math import comb
        if total_remaining < n_remaining:
            return 0.0

        # P = C(n_remaining,2) * C(total-n_remaining, hand-2) / C(total, hand)
        num = comb(n_remaining, 2) * comb(total_remaining - n_remaining, hand_size - 2)
        den = comb(total_remaining, hand_size)

        if den == 0:
            return 0.0

        return num / den

    def tractor_probability(self, rank_low: int, suit: Optional[Suit],
                            target_player: int, hand_size: int) -> float:
        """
        估算玩家持有rank_low-rank_low+1拖拉机的概率
        （连续两对）
        """
        # 两对的独立概率近似相乘（上界估计）
        p1 = self.pair_probability(rank_low, target_player, hand_size)
        p2 = self.pair_probability(rank_low + 1, target_player, hand_size)
        return p1 * p2 * 4  # 粗略：联合概率略高于独立积

    def top_pair_estimates(self, target_player: int, hand_size: int,
                           top_n: int = 5) -> list[tuple[str, float]]:
        """
        返回概率最高的N个对子推断
        格式：[("10对", 0.23), ("K对", 0.18), ...]
        """
        rank_names = {
            2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7",
            8: "8", 9: "9", 10: "10", 11: "J", 12: "Q", 13: "K", 14: "A",
            20: "小王", 30: "大王",
        }

        results = []

        # 普通rank对子
        for rank in range(2, 15):
            prob = self.pair_probability(rank, target_player, hand_size)
            if prob > 0.01:
                name = f"{rank_names[rank]}对"
                results.append((name, prob))

        # 大小王对
        joker_remaining = [c for c in self.remaining_cards if c.is_joker]
        small_joker_count = sum(1 for c in joker_remaining if c.is_small_joker)
        big_joker_count = sum(1 for c in joker_remaining if c.is_big_joker)
        total_remaining = len(self.remaining_cards)

        if small_joker_count == 2 and hand_size >= 2:
            from math import comb
            prob = comb(2, 2) * comb(total_remaining - 2, hand_size - 2) / comb(total_remaining, hand_size)
            results.append(("小王对", prob))

        if big_joker_count == 2 and hand_size >= 2:
            from math import comb
            prob = comb(2, 2) * comb(total_remaining - 2, hand_size - 2) / comb(total_remaining, hand_size)
            results.append(("大王对", prob))

        results.sort(key=lambda x: -x[1])
        return results[:top_n]

    def player_summary(self, target_player: int, hand_size: int) -> dict:
        """输出对某玩家的推断摘要"""
        void = self.void_suits.get(target_player, set())
        combos = self.player_combos.get(target_player, [])
        pairs_played = combos.count('pair')
        tractors_played = combos.count('tractor')

        top_pairs = self.top_pair_estimates(target_player, hand_size)

        return {
            "player": target_player,
            "hand_size": hand_size,
            "void_suits": [str(s) for s in void],
            "pairs_shown": pairs_played,
            "tractors_shown": tractors_played,
            "top_pair_estimates": top_pairs,
            "remaining_trump": len(self.remaining_by_suit(None)),
        }
