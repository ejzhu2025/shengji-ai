"""
升级（Tractor）规则引擎 v2 — 基于 rbtying/shengji 分析修正

关键修正：
1. Trump序列正确处理trump_rank跳过（3♥-5♥当4是trump时相邻）
2. 副花色trump rank卡可相互连接形成拖拉机（2♥-2♦ 当trump_rank=2时）
3. 跟牌严格：领对子必须跟对子，领拖拉机必须跟拖拉机
"""

from collections import Counter
from typing import Optional
from .card import Card, Suit

# 花色排序（用于副花色trump rank之间的顺序）
_SUIT_IDX = {Suit.CLUB: 0, Suit.DIAMOND: 1, Suit.HEART: 2, Suit.SPADE: 3}


# ── Trump分类与强度 ───────────────────────────────────────────

def card_trump_power(card: Card, trump_rank: int, trump_suit: Suit) -> int:
    """
    主牌强度（0=非主牌）
    大王(10000) > 小王(9000) > 主rank+主suit(8000)
    > 主rank+副suit(7000，同级相等) > 主suit普通牌(rank)

    注意：副花色trump rank牌彼此同级（都是7000），先出者大（不更新winner）。
    无主时所有trump rank牌同级。
    """
    if card.is_big_joker:   return 10000
    if card.is_small_joker: return 9000
    if card.rank == trump_rank and card.suit == trump_suit:
        return 8000
    if card.rank == trump_rank:
        return 7000  # 所有副花色trump_rank（含无主时全部trump_rank）同级
    if card.suit == trump_suit:
        return card.rank
    return 0

_card_trump_power = card_trump_power  # 兼容旧名


def effective_suit(card: Card, trump_rank: int, trump_suit: Suit) -> Optional[Suit]:
    """有效花色（主牌=None）"""
    return None if card.is_trump(trump_rank, trump_suit) else card.suit


# ── Trump序列索引（用于拖拉机连续性判断）────────────────────────

def _trump_seq_idx(card: Card, trump_rank: int, trump_suit: Suit) -> int:
    """
    主牌在trump序列中的位置（连续=差值1=可组拖拉机）

    序列（低→高）：
      主suit普通牌: 2..14(跳过trump_rank，连续压缩)
      → 副suit trump rank: 各占一格（按suit顺序）
      → 主suit trump rank: 198
      → 小王: 199
      → 大王: 200
    """
    if card.is_big_joker:   return 198
    if card.is_small_joker: return 197
    if card.rank == trump_rank and card.suit == trump_suit:
        return 196  # 主suit trump_rank 紧邻副suit(195)，两者可连拖拉机
    if card.rank == trump_rank:
        return 195  # 所有副suit trump_rank同级，统一idx，彼此不相邻，无法连拖拉机
    if card.suit == trump_suit:
        # 主suit普通牌：压缩trump_rank空位，+181使最大值=194，紧邻副花色trump_rank(195)
        r = card.rank
        if r > trump_rank:
            r -= 1
        return r + 181  # 最大=194（A→13+181），最小=183（2→2+181）
    return -1


def _nontrump_seq_idx(rank: int, trump_rank: int) -> int:
    """
    非主牌在本花色内的序列索引（跳过trump_rank后压缩）
    例：trump_rank=4时，3→3，5→4，6→5...
    """
    if rank > trump_rank:
        return rank - 1
    return rank


# ── 拖拉机检测 ───────────────────────────────────────────────

def _find_tractors_in_group(cards: list[Card], trump_rank: int,
                             trump_suit: Suit, is_trump: bool) -> list[list[Card]]:
    """
    在同花色（或全主牌）中找所有拖拉机（≥2连续对子）
    返回每个拖拉机的card列表（已展开，长度=对子数*2）
    """
    counter = Counter(cards)
    # 只考虑有对子的牌
    pairs = {c: cnt for c, cnt in counter.items() if cnt >= 2}
    if len(pairs) < 2:
        return []

    # 按序列索引排序
    if is_trump:
        sorted_pairs = sorted(pairs.keys(),
                              key=lambda c: _trump_seq_idx(c, trump_rank, trump_suit))
    else:
        sorted_pairs = sorted(pairs.keys(),
                              key=lambda c: _nontrump_seq_idx(c.rank, trump_rank))

    tractors = []
    i = 0
    while i < len(sorted_pairs):
        j = i + 1
        while j < len(sorted_pairs):
            prev = sorted_pairs[j-1]
            curr = sorted_pairs[j]
            if is_trump:
                prev_idx = _trump_seq_idx(prev, trump_rank, trump_suit)
                curr_idx = _trump_seq_idx(curr, trump_rank, trump_suit)
                consec = (curr_idx == prev_idx + 1)
            else:
                prev_idx = _nontrump_seq_idx(prev.rank, trump_rank)
                curr_idx = _nontrump_seq_idx(curr.rank, trump_rank)
                consec = (curr_idx == prev_idx + 1)
            if consec:
                j += 1
            else:
                break
        if j - i >= 2:
            trac = []
            for k in range(i, j):
                trac += [sorted_pairs[k]] * 2
            tractors.append(trac)
        i = j
    return tractors


# ── 领出结构分析 ─────────────────────────────────────────────

class LeadInfo:
    """描述一次领出（供跟牌验证用）"""

    def __init__(self, cards: list[Card], trump_rank: int, trump_suit: Suit):
        self.cards = cards
        self.n = len(cards)
        ts = trump_suit
        self.is_trump = any(c.is_trump(trump_rank, ts) for c in cards)
        if self.is_trump:
            self.suit = None
        else:
            suits = {c.suit for c in cards}
            self.suit = suits.pop() if len(suits) == 1 else None
        self.struct = _analyze_struct(cards, trump_rank, trump_suit, self.is_trump)


def _analyze_struct(cards: list[Card], trump_rank: int,
                    trump_suit: Suit, is_trump: bool) -> dict:
    """分析出牌的结构（几个拖拉机+几个对子+几个单张）"""
    tractors = _find_tractors_in_group(cards, trump_rank, trump_suit, is_trump)
    trac_flat = [c for t in tractors for c in t]
    trac_counter = Counter(trac_flat)

    counter = Counter(cards)
    remaining = []
    for c, cnt in counter.items():
        used = trac_counter.get(c, 0)
        remaining.extend([c] * max(0, cnt - used))

    rem_counter = Counter(remaining)
    pairs, singles = [], []
    for c, cnt in rem_counter.items():
        q, r = divmod(cnt, 2)
        pairs.extend([[c, c]] * q)
        if r:
            singles.append(c)

    return {
        "tractors": tractors,
        "pairs": pairs,
        "singles": singles,
        "tractor_count": len(tractors),
        "pair_count": len(pairs),
        "single_count": len(singles),
    }


# ── 跟牌必须打的牌 ───────────────────────────────────────────

def get_required_follow(hand: list[Card], lead: LeadInfo,
                        trump_rank: int, trump_suit: Suit) -> list[Card]:
    """
    返回必须打的牌（Pagat严格规则）
    如果同花色牌不够则全打，剩余张数自由选
    """
    ts = trump_suit
    if lead.is_trump:
        same = [c for c in hand if c.is_trump(trump_rank, ts)]
    else:
        same = [c for c in hand
                if not c.is_trump(trump_rank, ts) and c.suit == lead.suit]

    if not same:
        return []

    if len(same) >= lead.n:
        return _match_struct(same, lead.struct, trump_rank, ts, lead.is_trump)
    else:
        return same  # 全打


def _match_struct(avail: list[Card], struct: dict,
                  trump_rank: int, trump_suit: Suit, is_trump: bool) -> list[Card]:
    """
    从avail中按拖拉机→对子→单张优先级选牌
    """
    result = []
    remaining = list(avail)

    # 1. 先匹配拖拉机（从长到短）
    avail_tracs = _find_tractors_in_group(remaining, trump_rank, trump_suit, is_trump)
    avail_tracs.sort(key=len, reverse=True)

    for lead_trac in struct["tractors"]:
        need_len = len(lead_trac)
        matched = None
        for at in avail_tracs:
            if len(at) >= need_len:
                matched = at[:need_len]
                break
        if matched:
            result.extend(matched)
            for c in matched:
                if c in remaining:
                    remaining.remove(c)
            avail_tracs = _find_tractors_in_group(remaining, trump_rank, trump_suit, is_trump)
            avail_tracs.sort(key=len, reverse=True)
        else:
            # 无足够长的拖拉机 → 退而求其次：尽量出对子（拖拉机含多个对子）
            n_pairs_needed = need_len // 2
            rc = Counter(remaining)
            for _ in range(n_pairs_needed):
                found = next((c for c, cnt in rc.items() if cnt >= 2), None)
                if found:
                    result.extend([found, found])
                    rc[found] -= 2
                    if rc[found] == 0: del rc[found]
            remaining = [c for c, cnt in rc.items() for _ in range(cnt)]
            avail_tracs = _find_tractors_in_group(remaining, trump_rank, trump_suit, is_trump)
            avail_tracs.sort(key=len, reverse=True)

    # 2. 匹配对子
    rem_counter = Counter(remaining)
    for _ in struct["pairs"]:
        found = next((c for c, cnt in rem_counter.items() if cnt >= 2), None)
        if found:
            result.extend([found, found])
            rem_counter[found] -= 2
            if rem_counter[found] == 0:
                del rem_counter[found]

    # 3. 匹配单张
    for _ in struct["singles"]:
        found = next(iter(rem_counter), None)
        if found:
            result.append(found)
            rem_counter[found] -= 1
            if rem_counter[found] == 0:
                del rem_counter[found]

    return result


# ── 跟牌验证 ─────────────────────────────────────────────────

def validate_follow(cards: list[Card], hand: list[Card],
                    lead: LeadInfo,
                    trump_rank: int, trump_suit: Suit) -> tuple[bool, str]:
    ts = trump_suit

    if len(cards) != lead.n:
        return False, f"必须出{lead.n}张，选了{len(cards)}张"

    hand_counter = Counter(hand)
    for c, cnt in Counter(cards).items():
        if hand_counter[c] < cnt:
            return False, f"手牌中没有足够的 {c}"

    if lead.is_trump:
        same_in_hand = [c for c in hand if c.is_trump(trump_rank, ts)]
        same_played  = [c for c in cards if c.is_trump(trump_rank, ts)]
    else:
        same_in_hand = [c for c in hand
                        if not c.is_trump(trump_rank, ts) and c.suit == lead.suit]
        same_played  = [c for c in cards
                        if not c.is_trump(trump_rank, ts) and c.suit == lead.suit]

    n_have = len(same_in_hand)

    if n_have == 0:
        return True, "ok"  # 没有同花色/主牌，自由出

    if n_have >= lead.n:
        if len(same_played) < lead.n:
            suit_name = "主牌" if lead.is_trump else f"{lead.suit.value}花色"
            return False, f"手牌还有{suit_name}，必须全用{suit_name}跟牌（注意：所有{trump_rank}点牌都是主牌）"
        # 结构检查：拖拉机→对子优先，单张可自由选
        required = _match_struct(same_in_hand, lead.struct, trump_rank, ts, lead.is_trump)
        req_struct = _analyze_struct(required, trump_rank, ts, lead.is_trump)
        played_struct = _analyze_struct(same_played, trump_rank, ts, lead.is_trump)

        req_trac_pairs = sum(len(t) // 2 for t in req_struct["tractors"])
        played_trac_pairs = sum(len(t) // 2 for t in played_struct["tractors"])
        if played_trac_pairs < req_trac_pairs:
            return False, "必须优先出拖拉机（连续对子）"

        req_pairs = len(req_struct["pairs"])
        played_pairs = len(played_struct["pairs"])
        if played_pairs < req_pairs:
            return False, "必须优先出对子"

        return True, "ok"
    else:
        if len(same_played) < n_have:
            suit_name = "主牌" if lead.is_trump else f"{lead.suit.value}花色"
            return False, f"还有{n_have}张{suit_name}牌必须全部打出"
        return True, "ok"


# ── 结构感知的出牌强度 ────────────────────────────────────────

def _structural_beat_power(play_cards: list[Card], lead_struct: dict,
                            is_play_trump: bool,
                            trump_rank: int, trump_suit) -> int:
    """
    计算 play_cards 在给定领出结构下的"有效打牌力"。
    若结构不匹配（散牌无法打败对子/拖拉机），返回 0。

    规则：
    - 领出拖拉机 → 必须有同等长度的拖拉机才能打败
    - 领出对子   → 必须有对子才能打败（散牌不行）
    - 领出单张   → 任意单张均可比较
    """
    tr, ts = trump_rank, trump_suit
    play_struct = _analyze_struct(play_cards, tr, ts, is_play_trump)

    def trump_pow(c): return card_trump_power(c, tr, ts)

    # ── 领出含拖拉机 ──────────────────────────────────────────
    if lead_struct['tractor_count'] > 0:
        needed = max(len(t) for t in lead_struct['tractors'])
        n_pairs = needed // 2
        matching = [t for t in play_struct['tractors'] if len(t) >= needed]
        if not matching:
            return 0
        # 取最高的 n_pairs 对参与比较（三拖跟两拖领出时，只用最强两对）
        # 拖拉机已按低→高排序，取最后 n_pairs 对即为最强段
        def _trac_power(t):
            best = t[len(t) - n_pairs * 2:]
            if is_play_trump:
                return min(trump_pow(best[i]) for i in range(0, len(best), 2))
            return min(best[i].rank for i in range(0, len(best), 2))
        return max(_trac_power(t) for t in matching)

    # ── 领出含对子（无拖拉机）────────────────────────────────
    if lead_struct['pair_count'] > 0:
        pair_cards = [p[0] for p in play_struct['pairs']]
        for trac in play_struct['tractors']:
            pair_cards.extend(trac[::2])
        if not pair_cards:
            return 0  # 无对子 → 不能打败对子领出
        if is_play_trump:
            return max(trump_pow(c) for c in pair_cards)
        return max(c.rank for c in pair_cards)

    # ── 领出单张 ──────────────────────────────────────────────
    if play_cards:
        if is_play_trump:
            return max(trump_pow(c) for c in play_cards)
        return max(c.rank for c in play_cards)
    return 0


# ── 赢家判断 ─────────────────────────────────────────────────

def get_winner(trick_plays: list[tuple[int, list[Card]]],
               trump_rank: int, trump_suit: Optional[Suit]) -> int:
    if not trick_plays:
        raise ValueError("空trick")

    ts = trump_suit
    leader, lead_cards = trick_plays[0]
    is_lead_trump = any(c.is_trump(trump_rank, ts) for c in lead_cards)
    lead_suit = lead_cards[0].suit if not is_lead_trump and lead_cards else None
    lead_struct = _analyze_struct(lead_cards, trump_rank, ts, is_lead_trump)

    winner = leader
    winning_is_trump = is_lead_trump
    # 领出者自身的结构强度作为基准
    winning_power = _structural_beat_power(lead_cards, lead_struct, is_lead_trump, trump_rank, ts)

    for player, cards in trick_plays[1:]:
        is_trump = any(c.is_trump(trump_rank, ts) for c in cards)
        p_suit = cards[0].suit if not is_trump and cards else None

        if is_lead_trump:
            # 主牌领出：跟主才有资格，且需结构匹配
            if not is_trump: continue
            power = _structural_beat_power(cards, lead_struct, True, trump_rank, ts)
            if power > winning_power:
                winning_power = power; winner = player
        else:
            if is_trump:
                # 截主：结构要求与同花色相同（拖拉机只能被拖拉机打，对子只能被对子打）
                power = _structural_beat_power(cards, lead_struct, True, trump_rank, ts)
                if winning_is_trump:
                    if power > winning_power:
                        winning_power = power; winner = player
                elif power > 0:  # 截主有效（结构匹配）才能夺走
                    winning_power = power; winning_is_trump = True; winner = player
            elif p_suit == lead_suit and not winning_is_trump:
                # 同花色跟牌：需结构匹配
                power = _structural_beat_power(cards, lead_struct, False, trump_rank, ts)
                if power > winning_power:
                    winning_power = power; winner = player

    return winner


def _combo_power(cards: list[Card], use_trump: bool,
                 trump_rank: int, trump_suit) -> int:
    """保留作兼容，内部已改用 _structural_beat_power"""
    if not cards: return 0
    if use_trump:
        return max(card_trump_power(c, trump_rank, trump_suit) for c in cards)
    return max(c.rank for c in cards)


def validate_lead(cards: list[Card], trump_rank: int,
                  trump_suit: Optional[Suit]) -> tuple[bool, str]:
    """
    验证领出合法性
    甩牌必须全是主牌或全是同一副花色，不能混合不同有效花色
    """
    if not cards:
        return False, "必须至少出1张牌"
    suits = {effective_suit(c, trump_rank, trump_suit) for c in cards}
    if len(suits) > 1:
        return False, "甩牌必须全是主牌或全是同一花色，不能混合不同花色"
    return True, "ok"


def get_legal_plays(hand, lead, trump_rank, trump_suit):
    if lead is None: return [hand]
    return [get_required_follow(hand, lead, trump_rank, trump_suit or Suit.SPADE)]


def trump_suit_label(trump_rank: int, trump_suit: Optional[Suit]) -> str:
    """生成主牌说明字符串，用于错误提示"""
    suit_name = {Suit.SPADE:"♠黑桃", Suit.HEART:"♥红心",
                 Suit.DIAMOND:"♦方块", Suit.CLUB:"♣梅花"}.get(trump_suit, "")
    return f"主牌包括：所有{trump_rank}点牌、{suit_name}牌、大王、小王"
