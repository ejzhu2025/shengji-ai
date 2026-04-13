"""
游戏状态管理

阶段：
1. DEAL      - 发牌
2. BID       - 抢庄（叫主）
3. BURY      - 埋底（庄家埋8张）
4. PLAY      - 打牌（多轮trick）
5. SCORE     - 计分
6. DONE      - 结束
"""

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from .card import Card, Suit, make_deck, POINT_CARDS


class Phase(Enum):
    DEAL = "deal"
    BID = "bid"
    BURY = "bury"
    PLAY = "play"
    SCORE = "score"
    DONE = "done"


@dataclass
class Bid:
    player: int
    suit: Optional[Suit]  # None = 无主
    level: int  # 1=单张, 2=对子, 3=双对（稀少）


@dataclass
class Trick:
    leader: int
    plays: list[tuple[int, list[Card]]] = field(default_factory=list)  # (player, cards)

    def winner(self, trump_rank: int, trump_suit: Optional[Suit]) -> int:
        """计算本轮赢家（需要rules模块，这里返回领出者占位）"""
        return self.leader

    def points(self) -> int:
        total = 0
        for _, cards in self.plays:
            for c in cards:
                total += c.points
        return total


class GameState:
    """完整游戏状态"""

    NUM_PLAYERS = 4
    KITTY_SIZE = 8  # 底牌数量

    def __init__(self):
        self.reset()

    def reset(self):
        # 基础设置
        self.phase = Phase.DEAL
        self.current_player = 0  # 当前行动玩家
        self.dealer = 0          # 庄家

        # 主牌设置
        self.trump_rank: int = 2          # 当前level（从2开始）
        self.trump_suit: Optional[Suit] = None  # 叫出的花色

        # 手牌
        self.hands: list[list[Card]] = [[] for _ in range(self.NUM_PLAYERS)]
        self.kitty: list[Card] = []       # 底牌

        # 叫主
        self.bids: list[Bid] = []
        self.winning_bid: Optional[Bid] = None

        # 打牌
        self.tricks: list[Trick] = []
        self.current_trick: Optional[Trick] = None

        # 得分（攻方收集的分数）
        self.attacker_points: int = 0
        self.kitty_multiplier: int = 1    # 最后一轮底牌倍数

        # 队伍：0,2 vs 1,3（庄家队为守方）
        self.defender_team: set[int] = {self.dealer, (self.dealer + 2) % 4}

    @property
    def attacker_team(self) -> set[int]:
        return set(range(4)) - self.defender_team

    def deal(self, seed: Optional[int] = None):
        """洗牌发牌"""
        deck = make_deck()
        if seed is not None:
            random.seed(seed)
        random.shuffle(deck)

        # 每人25张，底牌8张
        per_player = (108 - self.KITTY_SIZE) // self.NUM_PLAYERS  # 25张
        for i in range(self.NUM_PLAYERS):
            self.hands[i] = deck[i * per_player:(i + 1) * per_player]
        self.kitty = deck[self.NUM_PLAYERS * per_player:]

        self.phase = Phase.BID
        self.current_player = (self.dealer + 1) % self.NUM_PLAYERS

    def make_bid(self, player: int, suit: Optional[Suit], level: int) -> bool:
        """玩家叫主"""
        assert self.phase == Phase.BID
        assert player == self.current_player

        bid = Bid(player, suit, level)
        self.bids.append(bid)

        # 新bid必须强于现有bid
        if self.winning_bid is None or level > self.winning_bid.level:
            self.winning_bid = bid
            self.trump_suit = suit

        return True

    def pass_bid(self, player: int):
        """Pass（不叫主）"""
        assert self.phase == Phase.BID
        self.current_player = (self.current_player + 1) % self.NUM_PLAYERS

    def finalize_bid(self):
        """叫主结束，进入埋底阶段"""
        if self.winning_bid:
            self.dealer = self.winning_bid.player
            self.defender_team = {self.dealer, (self.dealer + 2) % 4}
        # 庄家拿底牌
        self.hands[self.dealer].extend(self.kitty)
        self.kitty = []
        self.phase = Phase.BURY
        self.current_player = self.dealer

    def bury_cards(self, player: int, cards: list[Card]) -> bool:
        """庄家埋底"""
        assert self.phase == Phase.BURY
        assert player == self.dealer
        assert len(cards) == self.KITTY_SIZE

        for c in cards:
            self.hands[player].remove(c)
        self.kitty = cards
        self.phase = Phase.PLAY
        self.current_player = self.dealer  # 庄家先出牌
        return True

    def start_trick(self, player: int, cards: list[Card]):
        """领出一轮"""
        assert self.phase == Phase.PLAY
        self.current_trick = Trick(leader=player)
        self.current_trick.plays.append((player, cards))
        for c in cards:
            self.hands[player].remove(c)
        self.current_player = (player + 1) % self.NUM_PLAYERS

    def follow_trick(self, player: int, cards: list[Card]):
        """跟牌"""
        assert self.phase == Phase.PLAY
        assert self.current_trick is not None
        self.current_trick.plays.append((player, cards))
        for c in cards:
            self.hands[player].remove(c)
        self.current_player = (player + 1) % self.NUM_PLAYERS

    def finish_trick(self, winner: int):
        """结束一轮，结算"""
        trick = self.current_trick
        pts = trick.points()

        if winner in self.attacker_team:
            self.attacker_points += pts

        self.tricks.append(trick)
        self.current_trick = None
        self.current_player = winner

        # 检查是否打完
        if all(len(h) == 0 for h in self.hands):
            self._finish_game(winner)

    def _finish_game(self, last_winner: int):
        """处理底牌加分：最后一墩赢家所在队伍拿底牌分"""
        if last_winner in self.attacker_team:
            kitty_pts = sum(c.points for c in self.kitty)
            self.attacker_points += kitty_pts * self.kitty_multiplier
        self.phase = Phase.SCORE

    def get_result(self) -> dict:
        """
        计算升级结果（Pagat Tractor规则，总分200）
        攻方（闲家）需要至少80分才能上庄

        对手得分 → 结果
        0        → 庄家 +3级
        5-35     → 庄家 +2级
        40-75    → 庄家 +1级
        80-115   → 对手上庄，无升级
        120-155  → 对手上庄 +1级
        160-195  → 对手上庄 +2级
        200+     → 对手上庄 +3级
        """
        assert self.phase == Phase.SCORE
        pts = self.attacker_points  # 攻方（闲家）得分
        if pts == 0:
            return {"winner": "defender", "levels": 3, "attacker_pts": pts}
        elif pts < 40:
            return {"winner": "defender", "levels": 2, "attacker_pts": pts}
        elif pts < 80:
            return {"winner": "defender", "levels": 1, "attacker_pts": pts}
        elif pts < 120:
            return {"winner": "attacker", "levels": 0, "attacker_pts": pts}
        elif pts < 160:
            return {"winner": "attacker", "levels": 1, "attacker_pts": pts}
        elif pts < 200:
            return {"winner": "attacker", "levels": 2, "attacker_pts": pts}
        else:
            extra = (pts - 200) // 40
            return {"winner": "attacker", "levels": 3 + extra, "attacker_pts": pts}

    def __repr__(self):
        lines = [
            f"Phase: {self.phase.value}",
            f"Trump: rank={self.trump_rank}, suit={self.trump_suit}",
            f"Dealer: {self.dealer}, Current: {self.current_player}",
            f"Attacker points: {self.attacker_points}",
        ]
        for i, hand in enumerate(self.hands):
            lines.append(f"  P{i}: {sorted(hand, key=lambda c: str(c))}")
        return "\n".join(lines)
