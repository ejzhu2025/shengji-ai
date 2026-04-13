"""
升级（Tractor）Web 服务器 v3
真实发牌动画：每轮发4张，发牌过程中可叫主争抢
"""
import sys, random
sys.path.insert(0, '/Users/ej/shengji')

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional

from game.card import Card, Suit, make_deck
from game.state import GameState, Phase
from game.rules import (LeadInfo, get_winner, validate_follow, validate_lead,
                         get_required_follow, card_trump_power)
from game.combo import identify_combo
from ai.greedy import GreedyPlayer
from ai.inference import CardTracker

app = FastAPI()

# ── 全局状态 ─────────────────────────────────────────────────
game: Optional[GameState] = None
tracker: Optional[CardTracker] = None
game_log: list[str] = []

# 发牌
_deck: list[Card] = []          # 剩余未发的牌
_deal_round: int = 0            # 当前发牌轮次 (0-24)
_last_dealt: list[dict] = []    # 本轮刚发的牌 [{player, card}]

# 叫牌
bids: list[dict] = []
winning_bid: Optional[dict] = None

# 打牌
current_trick: list[tuple[int, list[Card]]] = []
current_winner_id: int = 0
current_lead: Optional[LeadInfo] = None
current_lead_is_throw: bool = False  # 本轮领出是否为甩牌

HUMAN_SEAT = 0
ai_agents: dict[int, GreedyPlayer] = {}
SUIT_MAP = {"S": Suit.SPADE, "H": Suit.HEART, "D": Suit.DIAMOND, "C": Suit.CLUB}
SUIT_SYM = {Suit.SPADE: "♠", Suit.HEART: "♥", Suit.DIAMOND: "♦", Suit.CLUB: "♣"}
PNAMES = {0: "南", 1: "西", 2: "北", 3: "东"}

# ── 工具 ─────────────────────────────────────────────────────

def suit_label(suit: Optional[Suit]) -> str:
    if suit is None: return "无主"
    name = {Suit.SPADE: "黑桃", Suit.HEART: "红心",
            Suit.DIAMOND: "方块", Suit.CLUB: "梅花"}[suit]
    return SUIT_SYM[suit] + name

def log(msg: str):
    game_log.append(msg)
    if len(game_log) > 80: game_log.pop(0)

def card_dict(c: Card) -> dict:
    sm = {Suit.SPADE:"S", Suit.HEART:"H", Suit.DIAMOND:"D",
          Suit.CLUB:"C", Suit.JOKER:"J"}
    rn = {2:"2",3:"3",4:"4",5:"5",6:"6",7:"7",8:"8",9:"9",
          10:"10",11:"J",12:"Q",13:"K",14:"A",20:"小王",30:"大王"}
    # 无主时 trump_suit=None，is_trump 仍正确识别大小王和trump_rank牌
    is_trump = (c.is_trump(game.trump_rank, game.trump_suit)
                if game else False)
    return {
        "suit": sm[c.suit], "rank": c.rank, "label": str(c),
        "rank_name": rn[c.rank], "is_trump": is_trump,
        "is_joker": c.is_joker,
        "points": c.points, "id": f"{sm[c.suit]}{c.rank}",
        # 说明为何是主牌（帮助用户理解）
        "trump_reason": (
            "大王" if c.is_big_joker else
            "小王" if c.is_small_joker else
            f"主级({c.rank})" if (game and c.rank == game.trump_rank) else
            "主花色" if (game and game.trump_suit and c.suit == game.trump_suit) else ""
        ) if is_trump else "",
    }

def sort_hand(hand: list[Card]) -> list[Card]:
    if not game:
        return sorted(hand, key=lambda c: (c.suit.value, c.rank))
    ts, tr = game.trump_suit, game.trump_rank
    def key(c):
        if c.is_trump(tr, ts):
            return (1, card_trump_power(c, tr, ts))
        return (0, c.suit.value + str(c.rank).zfill(2))
    return sorted(hand, key=key)

def state_dict() -> dict:
    if game is None:
        return {"phase": "none"}
    ts, tr = game.trump_suit, game.trump_rank

    # AI 手牌不需要唯一 ID，人类手牌需要区分两张相同的牌
    hands = {str(p): [card_dict(c) for c in sort_hand(game.hands[p])]
             for p in range(1, 4)}
    _sm = {Suit.SPADE:"S", Suit.HEART:"H", Suit.DIAMOND:"D",
           Suit.CLUB:"C", Suit.JOKER:"J"}
    _cnt: dict = {}
    _human_hand = []
    for c in sort_hand(game.hands[HUMAN_SEAT]):
        base = f"{_sm[c.suit]}{c.rank}"
        _cnt[base] = _cnt.get(base, 0) + 1
        d = card_dict(c)
        d['id'] = f"{base}_{_cnt[base]}"   # e.g. S7_1, S7_2
        _human_hand.append(d)
    hands['0'] = _human_hand

    trick = [{"player": p, "name": PNAMES[p],
              "cards": [card_dict(c) for c in cs]}
             for p, cs in current_trick]

    # 推断信息
    inference = []
    if tracker and game.phase == Phase.PLAY:
        for p in [1, 3]:
            hs = len(game.hands[p])
            if hs > 0:
                s = tracker.player_summary(p, hs)
                inference.append({
                    "player": p, "name": PNAMES[p],
                    "top_pairs": s["top_pair_estimates"][:4],
                    "void_suits": s["void_suits"],
                    "remaining_trump": s["remaining_trump"],
                })

    # 人类手牌中有哪些主rank牌（可叫主）
    biddable = []
    if game.phase == Phase.DEAL:
        for c in game.hands[HUMAN_SEAT]:
            if c.rank == tr and not c.is_joker:
                biddable.append(card_dict(c))
            if c.is_joker:
                biddable.append(card_dict(c))

    return {
        "phase": game.phase.value,
        "trump_rank": tr,
        "trump_suit": ts.value if ts else None,
        "trump_suit_label": suit_label(ts),
        "dealer": game.dealer,
        "current_player": game.current_player,
        "is_human_turn": (game.current_player == HUMAN_SEAT
                          and game.phase not in (Phase.DEAL, Phase.BID)),
        "hands": hands,
        "hand_sizes": {str(p): len(game.hands[p]) for p in range(4)},
        "trick": trick,
        "trick_count": len(game.tricks),
        "current_winner": current_winner_id,
        "attacker_points": game.attacker_points,
        "attacker_team": list(game.attacker_team),
        "defender_team": list(game.defender_team),
        "bids": bids,
        "winning_bid": winning_bid,
        "deal_round": _deal_round,
        "deal_total": 25,
        "last_dealt": _last_dealt,
        "last_bid": bids[-1] if bids else None,   # 最新叫牌（动画用）
        "biddable": biddable,
        "log": game_log[-12:],
        "inference": inference,
        "kitty": [card_dict(c) for c in game.kitty] if game.kitty else [],
        "result": game.get_result() if game.phase == Phase.SCORE else None,
        "pnames": PNAMES,
    }


# ── 叫牌 ─────────────────────────────────────────────────────

def bid_strength(suit: Optional[Suit], level: int) -> int:
    if level == 0: return 0
    if suit is None: return 100  # 无主最强
    return level

def can_overbid(suit: Optional[Suit], level: int) -> bool:
    if winning_bid is None: return level >= 1
    return bid_strength(suit, level) > bid_strength(
        winning_bid["suit_obj"], winning_bid["level"])

def _apply_bid(player: int, suit: Optional[Suit], level: int):
    global winning_bid
    if level == 0:
        log(f"{PNAMES[player]} 不叫")
        return False
    label = f"{suit_label(suit)} {'单张' if level==1 else '对子'}"
    entry = {"player": player, "name": PNAMES[player],
             "suit": suit.value if suit else None,
             "suit_obj": suit, "level": level, "label": label}
    bids.append(entry)
    winning_bid = entry
    game.trump_suit = suit
    log(f"{PNAMES[player]} 叫主: {label}")
    return True

def ai_try_bid(player: int) -> bool:
    """AI在发牌过程中尝试叫主"""
    hand = game.hands[player]
    tr = game.trump_rank
    best_suit, best_level = None, 0

    for suit in [Suit.SPADE, Suit.HEART, Suit.DIAMOND, Suit.CLUB]:
        same = [c for c in hand if c.rank == tr and c.suit == suit]
        if len(same) >= 2 and can_overbid(suit, 2) and best_level < 2:
            best_suit, best_level = suit, 2
        elif len(same) >= 1 and can_overbid(suit, 1) and best_level < 1:
            best_suit, best_level = suit, 1

    # 无主：双王
    big = sum(1 for c in hand if c.is_big_joker)
    small = sum(1 for c in hand if c.is_small_joker)
    if (big >= 2 or small >= 2) and can_overbid(None, 100):
        best_suit, best_level = None, 3

    if best_level > 0:
        return _apply_bid(player, best_suit, best_level)
    return False


def finalize_bidding():
    """发牌结束后确定庄家"""
    if winning_bid:
        dealer = winning_bid["player"]
        game.dealer = dealer
        game.trump_suit = winning_bid["suit_obj"]
    else:
        # 无人叫主：默认发牌者坐庄，♥主
        game.dealer = 0
        game.trump_suit = Suit.HEART
        log("无人叫主，默认P0坐庄 ♥主")

    game.defender_team = {game.dealer, (game.dealer + 2) % 4}
    log(f"发牌结束 → {PNAMES[game.dealer]}坐庄，主牌: {suit_label(game.trump_suit)}")

    # 庄家拿底牌
    game.hands[game.dealer].extend(game.kitty)
    game.kitty = []
    game.phase = Phase.BURY
    game.current_player = game.dealer


# ── 打牌 ─────────────────────────────────────────────────────

def _do_lead(player: int, cards: list[Card]):
    global current_trick, current_winner_id, current_lead, current_lead_is_throw
    game.start_trick(player, cards)
    current_lead = LeadInfo(cards, game.trump_rank, game.trump_suit)
    current_lead_is_throw = (identify_combo(cards, game.trump_rank, game.trump_suit).combo_type == 'throw')
    current_trick = [(player, cards)]
    current_winner_id = player
    if tracker:
        tracker.record_play(player, cards, current_lead.suit,
                            current_lead.is_trump, is_leader=True)
    pts = sum(c.points for c in cards)
    log(f"{PNAMES[player]} 领出: {' '.join(str(c) for c in cards)}" +
        (f"（+{pts}分）" if pts else ""))

def _do_follow(player: int, cards: list[Card]):
    global current_trick, current_winner_id
    game.follow_trick(player, cards)
    current_trick.append((player, cards))
    if tracker and current_lead:
        tracker.record_play(player, cards, current_lead.suit,
                            current_lead.is_trump, is_leader=False)
    current_winner_id = get_winner(current_trick, game.trump_rank, game.trump_suit)
    pts = sum(c.points for c in cards)
    log(f"{PNAMES[player]} 跟牌: {' '.join(str(c) for c in cards)}" +
        (f"（+{pts}分）" if pts else ""))

def _kitty_multiplier_from_trick(trick_plays: list, winner: int,
                                  trump_rank: int, trump_suit) -> int:
    """
    计算底牌倍数：由最后一墩赢家打出的最大牌形决定
    倍数 = 2 ^ (牌形张数)
      单张(1张) → 2^1 = 2
      对子(2张) → 2^2 = 4
      两拖(4张) → 2^4 = 16
      三拖(6张) → 2^6 = 64
      四拖(8张) → 2^8 = 256
    """
    winner_cards = next(cards for pid, cards in trick_plays if pid == winner)
    combo = identify_combo(winner_cards, trump_rank, trump_suit)
    return 2 ** len(winner_cards)


def _finish_trick():
    global current_trick, current_winner_id, current_lead, current_lead_is_throw
    leader = current_trick[0][0]
    winner = get_winner(current_trick, game.trump_rank, game.trump_suit)
    pts = sum(c.points for _, cs in current_trick for c in cs)
    team = "攻方" if winner in game.attacker_team else "守方"
    log(f"→ {PNAMES[winner]}({team})赢本轮" + (f"，{pts}分" if pts else ""))

    # 甩牌被切：切牌方额外得10分
    if current_lead_is_throw and winner != leader:
        if winner in game.attacker_team:
            game.attacker_points += 10
        else:
            game.attacker_points -= 10
        log(f"甩牌被切！{PNAMES[winner]}({team})额外得10分")

    # 最后一墩：此时手牌已全部打出（start/follow_trick 时已移除），计算底牌倍数
    is_last = all(len(h) == 0 for h in game.hands)
    if is_last:
        multiplier = _kitty_multiplier_from_trick(
            current_trick, winner, game.trump_rank, game.trump_suit)
        game.kitty_multiplier = multiplier
        log(f"最后一墩！底牌×{multiplier}倍")

    game.finish_trick(winner)
    current_trick = []
    current_winner_id = 0
    current_lead = None
    current_lead_is_throw = False

def ai_step() -> bool:
    p = game.current_player
    if p == HUMAN_SEAT and game.phase in (Phase.BURY, Phase.PLAY):
        return False

    if game.phase == Phase.BURY:
        kitty = ai_agents[p].choose_bury(game.hands[p], game.trump_rank, game.trump_suit)
        game.bury_cards(p, kitty)
        log(f"{PNAMES[p]} 埋底8张")
        for a in ai_agents.values(): a.set_tracker(tracker)
        return True

    if game.phase == Phase.PLAY:
        if game.current_trick is None:
            cards = ai_agents[p].choose_lead(
                game.hands[p], game.trump_rank, game.trump_suit, [])
            _do_lead(p, cards)
        else:
            if not current_lead: return False
            cards = ai_agents[p].choose_follow(
                game.hands[p], current_lead, game.trump_rank, game.trump_suit,
                current_winner_id)
            _do_follow(p, cards)
            if len(current_trick) == 4:
                _finish_trick()
        return True

    return False


# ── API ─────────────────────────────────────────────────────

@app.get("/state")
def get_state():
    return state_dict()


class NewGameReq(BaseModel):
    seed: Optional[int] = None
    human_seat: int = 0
    notrump: bool = False   # 强制无主局（给双王叫主）


@app.post("/new_game")
def new_game(req: NewGameReq):
    global game, tracker, bids, winning_bid, current_trick, current_winner_id
    global current_lead, _deck, _deal_round, _last_dealt, HUMAN_SEAT, ai_agents

    HUMAN_SEAT = req.human_seat
    seed = req.seed or random.randint(0, 99999)
    game_log.clear()
    bids = []
    winning_bid = None
    current_trick = []
    current_winner_id = 0
    current_lead = None
    _last_dealt = []
    _deal_round = 0

    game = GameState()
    # 手动发牌（不用 game.deal，我们自己控制节奏）
    random.seed(seed)
    deck = make_deck()
    if req.notrump:
        # 重新洗牌直到某人拿到一对大王或一对小王（条件：bj>=2 or sj>=2）
        from game.card import BIG_JOKER, SMALL_JOKER
        per = 25
        for attempt in range(500):
            random.shuffle(deck)
            for p in range(4):
                hand_check = deck[p*per:(p+1)*per]
                bj = sum(1 for c in hand_check if c == BIG_JOKER)
                sj = sum(1 for c in hand_check if c == SMALL_JOKER)
                if bj >= 2 or sj >= 2:
                    log(f"无主局：P{p} 有{bj}大王+{sj}小王，可叫无主（第{attempt+1}次）")
                    break
            else:
                continue
            break
    else:
        random.shuffle(deck)
    game.hands = [[] for _ in range(4)]
    # 底牌是最后8张
    game.kitty = deck[-8:]
    _deck = deck[:-8]   # 100张，每人25张
    game.phase = Phase.DEAL

    tracker = CardTracker(game.trump_rank, Suit.HEART, HUMAN_SEAT)

    ai_agents = {}
    for i in range(4):
        team = 'attacker' if i % 2 == 0 else 'defender'
        ai_agents[i] = GreedyPlayer(i, team)
        ai_agents[i].set_tracker(tracker)

    log(f"新游戏 seed={seed} | 级别 {game.trump_rank} | 开始发牌...")
    return state_dict()


@app.post("/deal_round")
def deal_round_endpoint():
    """发一轮牌（4张，每人1张）+ AI自动叫主检查"""
    global _deal_round, _last_dealt

    if game is None or game.phase != Phase.DEAL:
        raise HTTPException(400, "不在发牌阶段")
    if _deal_round >= 25:
        raise HTTPException(400, "发牌已完成")

    # 发4张（每人1张）
    start = _deal_round * 4
    round_cards = _deck[start:start + 4]
    _last_dealt = []
    for i, card in enumerate(round_cards):
        player = i % 4
        game.hands[player].append(card)
        _last_dealt.append({"player": player, "card": card_dict(card)})

    _deal_round += 1

    # AI叫主检查（每轮发完后，非人类玩家可能叫主）
    for p in range(4):
        if p != HUMAN_SEAT:
            ai_try_bid(p)

    # 发完所有牌
    if _deal_round >= 25:
        finalize_bidding()
        # 如果AI需要埋底
        if game.phase == Phase.BURY and game.current_player != HUMAN_SEAT:
            for _ in range(5):
                if not ai_step(): break

    return state_dict()


class BidReq(BaseModel):
    suit: Optional[str] = None
    level: int = 1  # 1=单张, 2=对子, 3=无主


@app.post("/bid")
def human_bid(req: BidReq):
    """人类在发牌阶段叫主"""
    if game is None or game.phase not in (Phase.DEAL, Phase.BID):
        raise HTTPException(400, "不在叫主阶段")

    suit = SUIT_MAP.get(req.suit) if req.suit else None
    if not can_overbid(suit, req.level):
        raise HTTPException(400, "叫牌强度不足")

    _apply_bid(HUMAN_SEAT, suit, req.level)
    return state_dict()


class BuryReq(BaseModel):
    card_ids: list[str]


@app.post("/bury")
def human_bury(req: BuryReq):
    if game is None or game.phase != Phase.BURY:
        raise HTTPException(400, "不在埋底阶段")
    if game.current_player != HUMAN_SEAT:
        raise HTTPException(400, "不是你埋底")

    hand = game.hands[HUMAN_SEAT]
    cards = _find_cards(hand, req.card_ids)
    if len(cards) != 8:
        raise HTTPException(400, f"需要8张，选了{len(cards)}张")

    game.bury_cards(HUMAN_SEAT, cards)
    log("你已埋底")
    for a in ai_agents.values(): a.set_tracker(tracker)

    for _ in range(20):
        if not ai_step(): break
    return state_dict()


class PlayReq(BaseModel):
    card_ids: list[str]


@app.post("/play")
def human_play(req: PlayReq):
    if game is None or game.phase != Phase.PLAY:
        raise HTTPException(400, "不在打牌阶段")
    if game.current_player != HUMAN_SEAT:
        raise HTTPException(400, "还没轮到你")

    hand = game.hands[HUMAN_SEAT]
    cards = _find_cards(hand, req.card_ids)
    if not cards:
        raise HTTPException(400, "未找到对应的牌")

    if game.current_trick is None:
        ok, reason = validate_lead(cards, game.trump_rank, game.trump_suit)
        if not ok:
            raise HTTPException(400, reason)
        _do_lead(HUMAN_SEAT, cards)
    else:
        if not current_lead:
            raise HTTPException(400, "没有领出牌")
        ok, reason = validate_follow(cards, hand, current_lead,
                                      game.trump_rank, game.trump_suit)
        if not ok:
            raise HTTPException(400, reason)
        _do_follow(HUMAN_SEAT, cards)
        if len(current_trick) == 4:
            _finish_trick()

    for _ in range(20):
        if not ai_step(): break
    return state_dict()


@app.post("/step")
def step():
    if game is None: raise HTTPException(400, "游戏未开始")
    ai_step()
    return state_dict()


def _find_cards(hand: list[Card], ids: list[str]) -> list[Card]:
    sm = {"S": Suit.SPADE, "H": Suit.HEART, "D": Suit.DIAMOND,
          "C": Suit.CLUB, "J": Suit.JOKER}
    remaining = list(hand)
    result = []
    for cid in ids:
        base = cid.rsplit('_', 1)[0]   # 去掉 _1/_2 后缀
        suit = sm[base[0]]
        rank = int(base[1:])
        target = Card(suit, rank)
        if target in remaining:
            result.append(target)
            remaining.remove(target)
    return result


# ── HTML ─────────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<title>升级 · Tractor</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#1a6b38;color:#fff;font-family:'PingFang SC','Helvetica Neue',sans-serif;
     height:100vh;overflow:hidden;user-select:none}

/* ── 桌面布局 ── */
.table{
  display:grid;
  grid-template-areas:
    "hud   hud   hud  "
    "west  north east "
    "west  mid   east "
    "south south south"
    "log   log   log  ";
  grid-template-rows: 38px auto 1fr auto 64px;
  grid-template-columns: 160px 1fr 160px;
  height:100vh;gap:4px;padding:6px;
}

/* HUD */
.hud{grid-area:hud;background:rgba(0,0,0,.5);border-radius:8px;
     display:flex;align-items:center;gap:10px;padding:0 12px;font-size:13px}
.badge{background:rgba(255,255,255,.15);padding:2px 10px;border-radius:10px;font-size:12px;white-space:nowrap}
.badge.red{background:#922b21}
.badge.blue{background:#1a5276}
.badge.gold{background:#7d6608}

/* 玩家区 */
.pslot{display:flex;flex-direction:column;align-items:center;gap:4px}
.pslot.west{grid-area:west;justify-content:center}
.pslot.east{grid-area:east;justify-content:center}
.pslot.north{grid-area:north;flex-direction:row;flex-wrap:wrap;justify-content:center;gap:2px}

/* 名牌 */
.pname{font-size:11px;padding:2px 10px;border-radius:10px;
       background:rgba(0,0,0,.35);text-align:center;white-space:nowrap;
       position:relative;transition:background .3s,box-shadow .3s}
.pname.active{background:#d35400;box-shadow:0 0 0 2px #f39c12, 0 0 10px #f39c1288}
.pname.dealer{box-shadow:0 0 0 2px #f1c40f}
.pname.active.dealer{box-shadow:0 0 0 2px #f1c40f, 0 0 12px #f1c40f99}
.pname.bid-glow{animation:bidGlow 2s ease-out}

/* 庄家标记 */
.dealer-crown{display:inline-block;margin-left:4px;font-size:10px;color:#f1c40f}

/* 出牌顺序指示 */
.turn-indicator{
  display:inline-block;width:8px;height:8px;border-radius:50%;
  background:#f39c12;margin-left:4px;
  animation:pulse 1s ease-in-out infinite;
}
@keyframes pulse{
  0%,100%{box-shadow:0 0 0 0 rgba(243,156,18,.7);transform:scale(1)}
  50%{box-shadow:0 0 0 6px rgba(243,156,18,0);transform:scale(1.2)}
}
.waiting-text{font-size:9px;color:#aaa;margin-top:2px;text-align:center}

/* 背面牌 */
.back{background:linear-gradient(135deg,#154360,#2471a3);
      border-radius:4px;border:1px solid rgba(255,255,255,.2);flex-shrink:0}
.back.h{width:30px;height:44px}
.back.v{width:44px;height:30px}
.back.s{width:20px;height:30px}
.back.deal-flash{animation:dealFlash .5s ease-out}
@keyframes dealFlash{
  0%{box-shadow:0 0 0 0 rgba(255,255,255,0);opacity:0.5;transform:scale(0.7)}
  40%{box-shadow:0 0 0 8px rgba(255,255,255,.5);opacity:1;transform:scale(1.1)}
  100%{box-shadow:0 0 0 0 rgba(255,255,255,0);transform:scale(1)}
}

/* 中央区 */
.mid-area{grid-area:mid;display:flex;align-items:center;justify-content:center;gap:12px;flex-wrap:wrap}

/* 出牌槽 */
.trick-slot{text-align:center}
.trick-slot .sname{font-size:10px;opacity:.65;margin-bottom:3px}
.trick-cards{display:flex;gap:3px}

/* 进度条 */
.deal-progress{width:180px;height:6px;background:rgba(255,255,255,.15);border-radius:3px;overflow:hidden}
.deal-progress-fill{height:100%;background:#27ae60;border-radius:3px;transition:width .3s}

/* 叫牌面板 */
.bid-panel{background:rgba(0,0,0,.55);border-radius:10px;padding:10px 14px;min-width:220px}
.bid-panel h3{font-size:13px;margin-bottom:8px;text-align:center;opacity:.9}
.bid-row{display:flex;gap:6px;justify-content:center;margin:4px 0;flex-wrap:wrap}
.bid-btn{padding:5px 10px;border:2px solid rgba(255,255,255,.15);border-radius:6px;
         background:rgba(255,255,255,.08);color:#fff;cursor:pointer;font-size:13px;
         transition:.15s;font-family:inherit}
.bid-btn:hover:not(:disabled){background:rgba(255,255,255,.22);border-color:rgba(255,255,255,.4)}
.bid-btn:disabled{opacity:.35;cursor:default}
.bid-btn.s,.bid-btn.c{color:#c8d6e5}
.bid-btn.h,.bid-btn.d{color:#ff8a80}
.bid-btn.notrump{color:#ffe082;border-color:#f9a82560}
.bid-btn.pass{color:#aaa}
.bid-history{margin-top:6px;display:flex;flex-wrap:wrap;gap:4px;justify-content:center}
.bid-tag{font-size:10px;background:rgba(255,255,255,.1);padding:2px 6px;border-radius:8px}
.bid-tag.win{background:#27ae60}

/* 叫主公告横幅 */
.bid-announce{
  position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);
  background:linear-gradient(135deg,rgba(20,90,50,.97),rgba(10,50,30,.97));
  border:2px solid #f1c40f;border-radius:16px;
  padding:18px 36px;text-align:center;
  z-index:300;pointer-events:none;
  animation:bidAnnounce 2.2s ease-out forwards;
}
.bid-announce .ba-title{font-size:22px;font-weight:bold;color:#f1c40f;margin-bottom:4px}
.bid-announce .ba-sub{font-size:14px;color:#eee;opacity:.9}
@keyframes bidAnnounce{
  0%{opacity:0;transform:translate(-50%,-50%) scale(0.7)}
  15%{opacity:1;transform:translate(-50%,-50%) scale(1.05)}
  25%{transform:translate(-50%,-50%) scale(1)}
  75%{opacity:1;transform:translate(-50%,-50%) scale(1)}
  100%{opacity:0;transform:translate(-50%,-50%) scale(0.9)}
}
@keyframes bidGlow{
  0%{box-shadow:0 0 0 0 rgba(241,196,15,0)}
  20%{box-shadow:0 0 0 6px rgba(241,196,15,.8),0 0 20px rgba(241,196,15,.5)}
  60%{box-shadow:0 0 0 4px rgba(241,196,15,.4)}
  100%{box-shadow:0 0 0 0 rgba(241,196,15,0)}
}

/* 赢墩公告 */
.win-announce{
  position:fixed;top:40%;left:50%;transform:translate(-50%,-50%);
  z-index:250;pointer-events:none;text-align:center;
  animation:winFlash 1.8s ease-out forwards;
}
.win-announce .wa-text{
  font-size:36px;font-weight:900;
  color:#f1c40f;text-shadow:0 0 20px #f39c12,0 0 40px #e67e22;
}
.win-announce .wa-sub{font-size:16px;color:#fff;opacity:.9}
@keyframes winFlash{
  0%{opacity:0;transform:translate(-50%,-50%) scale(0.5)}
  15%{opacity:1;transform:translate(-50%,-50%) scale(1.2)}
  30%{transform:translate(-50%,-50%) scale(1)}
  70%{opacity:1;transform:translate(-50%,-50%) scale(1)}
  100%{opacity:0;transform:translate(-50%,-50%) translateY(-30px)}
}

/* 局末fanfare */
.game-end-announce{
  position:fixed;top:35%;left:50%;transform:translate(-50%,-50%);
  z-index:260;pointer-events:none;text-align:center;
  animation:gameEnd 2.5s ease-out forwards;
}
.game-end-announce .ge-text{
  font-size:48px;font-weight:900;letter-spacing:4px;
  color:#f1c40f;text-shadow:0 0 30px #f39c12,0 0 60px #e67e22;
}
@keyframes gameEnd{
  0%{opacity:0;transform:translate(-50%,-50%) scale(0.3)}
  20%{opacity:1;transform:translate(-50%,-50%) scale(1.1)}
  35%{transform:translate(-50%,-50%) scale(1)}
  80%{opacity:1}
  100%{opacity:0}
}

/* 出牌飞入动画 */
@keyframes flyFromNorth{
  from{transform:translateY(-60px) scale(0.7);opacity:0}
  to{transform:translateY(0) scale(1);opacity:1}
}
@keyframes flyFromSouth{
  from{transform:translateY(60px) scale(0.7);opacity:0}
  to{transform:translateY(0) scale(1);opacity:1}
}
@keyframes flyFromEast{
  from{transform:translateX(60px) scale(0.7);opacity:0}
  to{transform:translateX(0) scale(1);opacity:1}
}
@keyframes flyFromWest{
  from{transform:translateX(-60px) scale(0.7);opacity:0}
  to{transform:translateX(0) scale(1);opacity:1}
}
.fly-n{animation:flyFromNorth .3s ease-out}
.fly-s{animation:flyFromSouth .3s ease-out}
.fly-e{animation:flyFromEast .3s ease-out}
.fly-w{animation:flyFromWest .3s ease-out}

/* 发牌飞行动画 */
@keyframes flyToPlayer{
  from{transform:scale(.5) translate(var(--fx),var(--fy));opacity:0}
  to{transform:scale(1) translate(0,0);opacity:1}
}
.card.flying{animation:flyToPlayer .4s ease-out}

/* 南方（你的手牌区） */
.south{grid-area:south;display:flex;flex-direction:column;align-items:center;gap:5px;padding:2px 0}
.hand-row{display:flex;gap:5px;flex-wrap:wrap;justify-content:center;max-width:900px}
.action-row{display:flex;gap:8px;align-items:center}
.hint{background:rgba(241,196,15,.2);border:1px solid #f1c40f80;border-radius:6px;
      padding:3px 12px;font-size:12px}

/* ── 卡牌 ── */
.card{
  width:52px;height:76px;
  background:#fff;
  border-radius:5px;
  display:flex;flex-direction:column;align-items:center;justify-content:center;
  cursor:pointer;position:relative;
  border:2px solid transparent;
  box-shadow:1px 2px 5px rgba(0,0,0,.35);
  transition:transform .12s,border-color .12s,box-shadow .12s;
  flex-shrink:0;
}
.card:hover{transform:translateY(-6px);box-shadow:0 6px 14px rgba(0,0,0,.4)}
.card.selected{border-color:#f1c40f;transform:translateY(-12px);box-shadow:0 0 12px #f1c40f88}
.card .c-suit{font-size:20px;line-height:1;color:#1a1a1a}
.card .c-rank{font-size:13px;font-weight:700;line-height:1.3;color:#1a1a1a}
.card.red .c-suit,.card.red .c-rank{color:#c0392b}
.card.trump{
  background:linear-gradient(160deg,#fffde7,#fff9c4);
  border-color:#f39c12;
}
.card.trump .c-suit{color:#111}
.card.trump.red .c-suit,.card.trump.red .c-rank{color:#c0392b}
.card.trump::after{
  content:"主";position:absolute;top:1px;right:3px;
  font-size:9px;color:#e67e22;font-weight:900;
  background:rgba(255,200,0,.25);border-radius:3px;padding:0 2px;
}
.card.joker{background:linear-gradient(160deg,#fff8e1,#ffe082);border-color:#f57f17}
.card.joker .c-suit,.card.joker .c-rank{color:#6d4c41;font-weight:900}
.card.pts::before{content:attr(data-pts)"分";position:absolute;bottom:2px;right:2px;
                  font-size:8px;color:#27ae60;font-weight:bold}
.card.sm{width:40px;height:58px}
.card.sm .c-suit{font-size:15px}
.card.sm .c-rank{font-size:11px}
.card.disabled{opacity:.45;cursor:not-allowed;transform:none!important}

/* 对手明牌（mini） */
.opp-hand{display:flex;flex-wrap:wrap;gap:2px;justify-content:center;
          max-height:220px;overflow-y:auto;padding:2px}
.card.mini{width:28px;height:40px;border-radius:3px;cursor:default}
.card.mini .c-suit{font-size:11px}
.card.mini .c-rank{font-size:8px}
.card.mini:hover{transform:none}
.card.mini.trump::after{font-size:6px;top:0;right:1px;padding:0 1px}

/* 出牌顺序标记 */
.order-badge{
  font-size:9px;color:#aaa;text-align:center;margin-bottom:2px;letter-spacing:.5px
}
.order-badge.leader{color:#f39c12;font-weight:bold}

/* 赢家光晕 */
@keyframes winnerPulse{
  0%,100%{box-shadow:0 0 6px 2px rgba(241,196,15,.5);border-color:#f1c40f}
  50%{box-shadow:0 0 16px 6px rgba(241,196,15,.9);border-color:#f1c40f}
}
.winner-slot .trick-cards .card{animation:winnerPulse 1.1s ease-in-out infinite}

/* 按钮 */
.btn{padding:7px 18px;border:none;border-radius:6px;cursor:pointer;
     font-size:13px;font-weight:bold;font-family:inherit;transition:.12s}
.btn:hover{filter:brightness(1.1)}
.btn.primary{background:#e67e22;color:#fff}
.btn.ghost{background:rgba(255,255,255,.15);color:#fff}
.btn.danger{background:#922b21;color:#fff}
.btn.sm{padding:4px 10px;font-size:12px}

/* 日志 */
.log{grid-area:log;background:rgba(0,0,0,.45);border-radius:8px;
     overflow-x:auto;white-space:nowrap;font-size:11px;
     display:flex;align-items:center;gap:8px;padding:0 10px}
.log span{opacity:.8;flex-shrink:0}
.log span.new{color:#f1c40f}

/* 结果 */
.overlay{position:fixed;inset:0;background:rgba(0,0,0,.8);
         display:none;align-items:center;justify-content:center;z-index:200}
.result-box{background:#145a32;border-radius:16px;padding:32px;text-align:center;min-width:260px}
.result-box h2{font-size:28px;margin-bottom:10px}
.result-box p{margin:6px 0;font-size:15px}

/* 推断面板 */
.inf{background:rgba(0,0,0,.4);border-radius:8px;padding:6px 8px;font-size:10px;width:130px}
.inf h4{font-size:10px;margin-bottom:3px;opacity:.8}
.inf-row{display:flex;justify-content:space-between}
.prob{height:3px;background:#27ae60;border-radius:2px;margin-bottom:2px}

/* 出牌区：标注出牌玩家 */
.trick-slot .play-label{
  font-size:10px;color:#f39c12;font-weight:bold;margin-bottom:2px;
}
.trick-slot.winner-slot .sname{color:#f1c40f;font-weight:bold}
</style>
</head>
<body>

<div id="overlay" class="overlay">
  <div class="result-box">
    <h2 id="res-title"></h2>
    <p id="res-detail"></p><br>
    <button class="btn primary" onclick="newGame()">再来一局</button>
  </div>
</div>

<div class="table">

  <!-- HUD -->
  <div class="hud">
    <b>升级</b>
    <span class="badge gold" id="b-trump">主牌: 发牌中…</span>
    <span class="badge" id="b-rank">级别: 2</span>
    <span class="badge red" id="b-def">守方: -</span>
    <span class="badge blue" id="b-att">攻方: -</span>
    <span id="b-pts" style="margin-left:auto">攻方: 0/200</span>
    <span class="badge" id="b-phase">发牌</span>
    <button class="btn ghost sm" id="btn-auto" onclick="toggleAuto()">自动</button>
    <button class="btn primary sm" onclick="newGame()">新游戏</button>
    <button class="btn ghost sm" onclick="newGame(true)" title="强制某家有双王叫无主">无主局</button>
  </div>

  <!-- 北(P2) -->
  <div class="pslot north" id="slot-2">
    <div class="pname" id="pn-2">北 · AI乙</div>
    <div id="backs-2" style="display:flex;flex-wrap:wrap;gap:2px;justify-content:center;max-width:300px"></div>
  </div>

  <!-- 西(P1) -->
  <div class="pslot west">
    <div class="pname" id="pn-1">西 · AI甲</div>
    <div id="wait-1" class="waiting-text" style="display:none">等待中...</div>
    <div class="inf" id="inf-1"><h4>推断</h4></div>
    <div id="backs-1" style="display:flex;flex-direction:column;gap:2px;align-items:center"></div>
  </div>

  <!-- 中央 -->
  <div class="mid-area" id="mid"></div>

  <!-- 东(P3) -->
  <div class="pslot east">
    <div class="pname" id="pn-3">东 · AI丙</div>
    <div id="wait-3" class="waiting-text" style="display:none">等待中...</div>
    <div class="inf" id="inf-3"><h4>推断</h4></div>
    <div id="backs-3" style="display:flex;flex-direction:column;gap:2px;align-items:center"></div>
  </div>

  <!-- 南(P0 你) -->
  <div class="south">
    <div class="pname" id="pn-0" style="margin-bottom:2px">南 · 你</div>
    <div id="bury-hint" class="hint" style="display:none">选8张埋底，点"确认埋底"</div>
    <div class="hand-row" id="my-hand"></div>
    <div class="action-row" id="action-row">
      <button class="btn primary" id="btn-play" onclick="humanPlay()" style="display:none">出牌</button>
      <button class="btn danger" id="btn-bury" onclick="humanBury()" style="display:none">确认埋底 (8张)</button>
      <button class="btn ghost" id="btn-clear" onclick="clearSel()" style="display:none">取消选择</button>
    </div>
  </div>

  <!-- 日志 -->
  <div class="log" id="log"></div>

</div>

<script>
const SUIT_SYM = {S:'♠',H:'♥',D:'♦',C:'♣',J:''};
const RED_SUIT = new Set(['H','D']);
const DIR_NAMES = ['南','西','北','东'];
let state = null;
let selected = new Set();
let autoInterval = null;
let autoRunning = false;
let lastBidKey = null;   // track last displayed bid to avoid repeat announce
let lastTrickKey = null; // track trick completion
let prevTrickLen = 0;    // track how many trick plays already animated

// ── Web Audio ─────────────────────────────────────────────────
let audioCtx = null;
function getAudio(){
  if(!audioCtx) audioCtx = new (window.AudioContext||window.webkitAudioContext)();
  return audioCtx;
}
function playTone(freq, start, dur, vol=0.18, type='sine'){
  try{
    const ctx = getAudio();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, ctx.currentTime + start);
    gain.gain.setValueAtTime(0, ctx.currentTime + start);
    gain.gain.linearRampToValueAtTime(vol, ctx.currentTime + start + 0.01);
    gain.gain.linearRampToValueAtTime(0, ctx.currentTime + start + dur);
    osc.connect(gain); gain.connect(ctx.destination);
    osc.start(ctx.currentTime + start);
    osc.stop(ctx.currentTime + start + dur + 0.02);
  }catch(e){}
}
function snd(type){
  try{
    if(type==='deal'){
      playTone(800, 0, 0.08, 0.12, 'square');
    } else if(type==='bid'){
      playTone(523, 0,    0.15, 0.20);
      playTone(659, 0.15, 0.15, 0.20);
      playTone(784, 0.30, 0.20, 0.22);
    } else if(type==='play'){
      playTone(440, 0, 0.10, 0.12, 'triangle');
    } else if(type==='win'){
      playTone(523, 0,    0.15, 0.22);
      playTone(659, 0.15, 0.15, 0.22);
      playTone(784, 0.30, 0.15, 0.22);
      playTone(1047,0.45, 0.25, 0.25);
    } else if(type==='joker'){
      playTone(1000,0,    0.20, 0.22);
      playTone(800, 0.20, 0.20, 0.22);
      playTone(600, 0.40, 0.25, 0.22);
    } else if(type==='fanfare'){
      playTone(523, 0,    0.12, 0.25);
      playTone(659, 0.12, 0.12, 0.25);
      playTone(784, 0.24, 0.12, 0.25);
      playTone(1047,0.36, 0.20, 0.28);
      playTone(784, 0.56, 0.10, 0.20);
      playTone(1047,0.66, 0.35, 0.30);
    }
  }catch(e){}
}

// ── 浮动公告 ─────────────────────────────────────────────────
function showBidAnnounce(name, label, suit){
  // 移除旧横幅
  document.querySelectorAll('.bid-announce').forEach(e=>e.remove());
  const d = document.createElement('div');
  d.className = 'bid-announce';
  const suitSym = suit ? (SUIT_SYM[suit]||'') : '';
  d.innerHTML = `<div class="ba-title">${name} 叫主 ${suitSym}${label}</div>
    <div class="ba-sub">新的主牌确定！</div>`;
  document.body.appendChild(d);
  setTimeout(()=>d.remove(), 2400);
  snd('bid');
}

function showWinAnnounce(name){
  document.querySelectorAll('.win-announce').forEach(e=>e.remove());
  const d = document.createElement('div');
  d.className = 'win-announce';
  d.innerHTML = `<div class="wa-text">${name} 赢!</div>
    <div class="wa-sub">赢得此墩</div>`;
  document.body.appendChild(d);
  setTimeout(()=>d.remove(), 2000);
  snd('win');
}

function showGameEndAnnounce(text){
  document.querySelectorAll('.game-end-announce').forEach(e=>e.remove());
  const d = document.createElement('div');
  d.className = 'game-end-announce';
  d.innerHTML = `<div class="ge-text">${text}</div>`;
  document.body.appendChild(d);
  setTimeout(()=>d.remove(), 2800);
  snd('fanfare');
}

// ── 新游戏 ──────────────────────────────────────────────────
async function newGame(notrump=false) {
  stopAuto();
  selected.clear();
  lastBidKey = null;
  lastTrickKey = null;
  prevTrickLen = 0;
  document.getElementById('overlay').style.display='none';
  const r = await api('/new_game','POST',{human_seat:0, notrump});
  state = r;
  render(state);
  startAutoDeal();
}

// ── 发牌 ────────────────────────────────────────────────────
let dealInterval = null;

function startAutoDeal() {
  stopAutoDeal();
  dealInterval = setInterval(async ()=>{
    if (!state || state.phase !== 'deal') { stopAutoDeal(); return; }
    const r = await api('/deal_round','POST');
    if (!r) { stopAutoDeal(); return; }
    const prev = state;
    state = r;
    renderDealEffect(prev, state);
    render(state);
    if (state.phase !== 'deal') stopAutoDeal();
  }, 500);
}

function stopAutoDeal() {
  clearInterval(dealInterval);
  dealInterval = null;
}

// 发牌时高亮刚发到的牌
function renderDealEffect(prev, cur){
  if(!cur.last_dealt) return;
  snd('deal');
  for(const item of cur.last_dealt){
    const p = item.player;
    // 高亮对应玩家背面牌区最后一张
    if(p===0){
      // 南方：手牌区最后一张
      setTimeout(()=>{
        const cards = document.querySelectorAll('#my-hand .card');
        if(cards.length) cards[cards.length-1].classList.add('flying');
      }, 50);
    } else {
      const el = document.getElementById('backs-'+p);
      if(el){
        setTimeout(()=>{
          const backs = el.querySelectorAll('.back');
          const last = backs[backs.length-1];
          if(last){
            last.classList.add('deal-flash');
            setTimeout(()=>last.classList.remove('deal-flash'), 600);
          }
        }, 50);
      }
    }
  }

  // 检查新叫主
  if(cur.last_bid){
    const bidKey = `${cur.last_bid.player}-${cur.last_bid.level}-${cur.last_bid.suit}`;
    if(bidKey !== lastBidKey){
      lastBidKey = bidKey;
      const lb = cur.last_bid;
      const pname = (cur.pnames||{})[lb.player] || DIR_NAMES[lb.player];
      showBidAnnounce(pname, lb.label, lb.suit);
      // 高亮叫主玩家名牌
      const pnEl = document.getElementById('pn-'+lb.player);
      if(pnEl){
        pnEl.classList.remove('bid-glow');
        void pnEl.offsetWidth;
        pnEl.classList.add('bid-glow');
        setTimeout(()=>pnEl.classList.remove('bid-glow'), 2200);
      }
    }
  }
}

// ── 叫牌 ────────────────────────────────────────────────────
async function humanBid(suit, level) {
  const body = {level};
  if (suit) body.suit = suit;
  const r = await api('/bid','POST',body);
  if (r) { state=r; render(state); }
}

// ── 自动打牌 ────────────────────────────────────────────────
function toggleAuto() {
  if (autoRunning) { stopAuto(); return; }
  autoRunning = true;
  document.getElementById('btn-auto').textContent='停止';
  autoInterval = setInterval(async ()=>{
    if (!state||state.phase==='score'||state.phase==='none'){stopAuto();return}
    if (state.is_human_turn){stopAuto();return}
    const r = await api('/step','POST');
    if (r){
      const prev = state;
      state = r;
      checkTrickComplete(prev, state);
      render(state);
    }
  }, 350);
}
function stopAuto(){
  autoRunning=false;
  clearInterval(autoInterval);
  document.getElementById('btn-auto').textContent='自动';
}

// 检查墩结束，播放音效+公告
function checkTrickComplete(prev, cur){
  if(!prev||!cur) return;
  // 如果前一帧 trick 有4人出牌且 current_winner 存在，本帧 trick 变空或重置 => 墩结束
  const prevTrick = prev.trick || [];
  const curTrick = cur.trick || [];
  if(prevTrick.length===4 && curTrick.length<4 && prev.current_winner!=null){
    const winner = prev.current_winner;
    const wname = (prev.pnames||{})[winner] || DIR_NAMES[winner];
    const trickKey = `${cur.tricks_played||0}`;
    if(trickKey !== lastTrickKey){
      lastTrickKey = trickKey;
      showWinAnnounce(wname);
    }
  }
  // 游戏结束
  if(cur.phase==='score'&&prev.phase!=='score'){
    setTimeout(()=>{
      const r = cur.result;
      if(r) showGameEndAnnounce(r.winner==='attacker'?'攻方胜！':'守方胜！');
    }, 500);
  }
}

// ── 埋底 / 出牌 ────────────────────────────────────────────
async function humanBury(){
  const ids=[...selected];
  if(ids.length!==8){alert('请选8张埋底');return}
  const r=await api('/bury','POST',{card_ids:ids});
  if(r){state=r;selected.clear();render(state);}
}
async function humanPlay(){
  const ids=[...selected];
  if(!ids.length){alert('请先选牌');return}
  // check joker
  const hasJoker = (state.hands['0']||[]).filter(c=>ids.includes(c.id)&&c.is_joker).length>0;
  const r=await api('/play','POST',{card_ids:ids});
  if(r){
    const prev = state;
    state=r;selected.clear();
    if(hasJoker) snd('joker'); else snd('play');
    checkTrickComplete(prev, state);
    render(state);
  }
}
function clearSel(){
  selected.clear();
  document.querySelectorAll('.card.selected').forEach(el=>el.classList.remove('selected'));
}

// ── 渲染 ────────────────────────────────────────────────────
function render(s){
  if(!s||s.phase==='none') return;

  // HUD
  const ts = s.trump_suit_label || '未定';
  document.getElementById('b-trump').textContent = '主牌: '+ts;
  document.getElementById('b-rank').textContent = '级别: '+s.trump_rank;
  document.getElementById('b-pts').textContent = `攻方: ${s.attacker_points}/200`;
  document.getElementById('b-phase').textContent = phaseLabel(s.phase);
  if(s.defender_team&&s.defender_team.length){
    document.getElementById('b-def').textContent='守方: '+s.defender_team.map(p=>DIR_NAMES[p]).join(',');
    document.getElementById('b-att').textContent='攻方: '+s.attacker_team.map(p=>DIR_NAMES[p]).join(',');
  }

  // 玩家名（高亮 + 庄家标记 + 等待指示）
  ['0','1','2','3'].forEach(p=>{
    const el=document.getElementById('pn-'+p); if(!el)return;
    const pi=+p;
    const active=s.current_player===pi&&(s.phase==='play'||s.phase==='bury');
    const isDealer=s.dealer===pi;
    let cls='pname';
    if(active) cls+=' active';
    if(isDealer) cls+=' dealer';
    // dealer crown text appended inline
    const pnamesMap = s.pnames||{};
    const baseNames = ['南·你','西·AI甲','北·AI乙','东·AI丙'];
    const displayName = pnamesMap[pi] || baseNames[pi];
    const dealerTag = isDealer ? ' <span class="dealer-crown">[庄]</span>' : '';
    const turnDot = active && pi!==0 ? ' <span class="turn-indicator"></span>' : '';
    el.className=cls;
    el.innerHTML = displayName + dealerTag + turnDot;

    // 等待文字 (AI玩家轮到出牌)
    const waitEl = document.getElementById('wait-'+p);
    if(waitEl){
      waitEl.style.display = (active && pi!==0 && s.phase==='play') ? 'block' : 'none';
    }
  });

  // 中央区域
  const mid=document.getElementById('mid');
  mid.innerHTML='';

  if(s.phase==='deal'){
    const pct=Math.round(s.deal_round/s.deal_total*100);
    const prog=document.createElement('div');
    prog.style.textAlign='center';
    prog.innerHTML=`<div style="font-size:12px;margin-bottom:4px">发牌 ${s.deal_round}/${s.deal_total}轮</div>
      <div class="deal-progress"><div class="deal-progress-fill" style="width:${pct}%"></div></div>`;
    mid.appendChild(prog);
    mid.appendChild(buildBidPanel(s));
  } else if(s.phase==='bid'){
    mid.appendChild(buildBidPanel(s));
  } else {
    // 出牌区（带顺序动画）
    const curTrick = s.trick || [];
    if(curTrick.length === 0 || curTrick.length < prevTrickLen) prevTrickLen = 0;
    const animateFrom = prevTrickLen;
    prevTrickLen = curTrick.length;

    const trickDiv=document.createElement('div');
    trickDiv.style.cssText='display:flex;align-items:center;justify-content:center;gap:16px;flex-wrap:wrap;width:100%';
    const flyClasses = ['fly-s','fly-w','fly-n','fly-e']; // 南西北东飞入方向
    const allFour = curTrick.length === 4;
    for(let i=0;i<curTrick.length;i++){
      const tp = curTrick[i];
      const isWinner = allFour && tp.player === s.current_winner;
      const slot=document.createElement('div');
      slot.className='trick-slot'+(isWinner?' winner-slot':'');

      // 出牌顺序标签
      const orderDiv=document.createElement('div');
      orderDiv.className='order-badge'+(i===0?' leader':'');
      orderDiv.textContent = i===0?'先出':i===curTrick.length-1&&allFour?'末出':`第${i+1}出`;
      slot.appendChild(orderDiv);

      const sn=document.createElement('div'); sn.className='sname';
      sn.innerHTML=`<span style="color:${isWinner?'#f1c40f':'inherit'}">${DIR_NAMES[tp.player]}${isWinner?' ★':''}</span>`;
      slot.appendChild(sn);
      const row=document.createElement('div'); row.className='trick-cards';
      for(const c of tp.cards){
        const card = makeCard(c,false,true);
        if(i >= animateFrom) card.classList.add(flyClasses[tp.player]);
        row.appendChild(card);
      }
      slot.appendChild(row); trickDiv.appendChild(slot);
    }
    mid.appendChild(trickDiv);

    // 推断信息
    for(const p of [1,3]){
      const inf=(s.inference||[]).find(i=>i.player===p);
      const el=document.getElementById('inf-'+p); if(!el)continue;
      el.innerHTML='<h4>推断</h4>';
      if(inf){
        el.innerHTML+=`<div style="opacity:.55;margin-bottom:2px">主牌余${inf.remaining_trump}张</div>`;
        for(const [nm,pr] of (inf.top_pairs||[])){
          const pct=Math.round(pr*100);
          el.innerHTML+=`<div class="inf-row"><span>${nm}</span><span>${pct}%</span></div>
            <div class="prob" style="width:${Math.min(pct*2,100)}%"></div>`;
        }
        if(inf.void_suits.length) el.innerHTML+=`<div style="opacity:.45;margin-top:2px">缺: ${inf.void_suits.join(' ')}</div>`;
      }
    }
  }

  // 对手明牌
  renderOpponentHand(1, s.hands['1']);
  renderOpponentHand(2, s.hands['2']);
  renderOpponentHand(3, s.hands['3']);

  // 你的手牌
  const myHand=document.getElementById('my-hand');
  myHand.innerHTML='';
  const isBury=s.phase==='bury'&&s.is_human_turn;
  const isPlay=s.phase==='play'&&s.is_human_turn;
  const clickable=isBury||isPlay;
  document.getElementById('bury-hint').style.display=isBury?'block':'none';

  for(const c of (s.hands['0']||[])){
    myHand.appendChild(makeCard(c,clickable));
  }

  // 操作按钮
  document.getElementById('btn-play').style.display=isPlay?'':'none';
  document.getElementById('btn-bury').style.display=isBury?'':'none';
  document.getElementById('btn-clear').style.display=clickable?'':'none';

  // 日志
  const logEl=document.getElementById('log');
  logEl.innerHTML=(s.log||[]).map((l,i)=>`<span class="${i===s.log.length-1?'new':''}">${l}</span>`).join('');
  logEl.scrollLeft=logEl.scrollWidth;

  // 结果
  if(s.phase==='score'&&s.result){
    const r=s.result;
    document.getElementById('res-title').textContent=r.winner==='attacker'?'攻方胜！':'守方胜！';
    document.getElementById('res-detail').textContent=
      `攻方得${r.attacker_pts}分  |  ${r.winner==='attacker'?'攻方':'守方'}升${r.levels}级`;
    document.getElementById('overlay').style.display='flex';
  }
}

function buildBidPanel(s){
  const wb=s.winning_bid;
  const div=document.createElement('div');
  div.className='bid-panel';
  div.innerHTML=`<h3>${s.phase==='deal'?'发牌中 · 随时叫主':'叫牌阶段'}</h3>
  <div class="bid-row">
    <button class="bid-btn s" onclick="humanBid('S',1)">♠单</button>
    <button class="bid-btn s" onclick="humanBid('S',2)">♠对</button>
    <button class="bid-btn h" onclick="humanBid('H',1)">♥单</button>
    <button class="bid-btn h" onclick="humanBid('H',2)">♥对</button>
  </div>
  <div class="bid-row">
    <button class="bid-btn d" onclick="humanBid('D',1)">♦单</button>
    <button class="bid-btn d" onclick="humanBid('D',2)">♦对</button>
    <button class="bid-btn c" onclick="humanBid('C',1)">♣单</button>
    <button class="bid-btn c" onclick="humanBid('C',2)">♣对</button>
  </div>
  <div class="bid-row">
    <button class="bid-btn notrump" onclick="humanBid(null,3)">无主 (2大王+2小王)</button>
    <button class="bid-btn pass" onclick="humanBid(null,0)">不叫</button>
  </div>
  <div class="bid-history">`;

  for(const b of (s.bids||[])){
    div.innerHTML+=`<span class="bid-tag ${b.player===(s.winning_bid?.player)?'win':''}">${DIR_NAMES[b.player]}: ${b.label}</span>`;
  }
  if(wb) div.innerHTML+=`<div style="margin-top:4px;font-size:11px;color:#ffe082">当前最高: ${wb.label}</div>`;
  div.innerHTML+='</div>';
  return div;
}

function renderOpponentHand(p, cards){
  const el=document.getElementById('backs-'+p); if(!el)return;
  el.className='opp-hand';
  // Only re-render if card count changed
  if(el.querySelectorAll('.card').length === (cards||[]).length) return;
  el.innerHTML='';
  for(const c of (cards||[])){
    el.appendChild(makeCard(c, false, false, true));
  }
}

// ── 卡牌元素 ─────────────────────────────────────────────────
function makeCard(c, clickable=false, small=false, mini=false){
  const el=document.createElement('div');
  el.className='card'+(mini?' mini':small?' sm':'');

  if(c.is_joker){
    el.classList.add('joker','trump');
  } else {
    if(RED_SUIT.has(c.suit)) el.classList.add('red');
    if(c.is_trump) el.classList.add('trump');
  }
  if(c.points>0){ el.classList.add('pts'); el.dataset.pts=c.points; }
  el.dataset.id=c.id;

  if(c.is_trump && c.trump_reason){
    el.title=`主牌：${c.trump_reason}`;
  }

  el.innerHTML=`<div class="c-suit" style="font-size:${c.is_joker?'13px':'20px'}">${c.is_joker?c.rank_name:SUIT_SYM[c.suit]||''}</div><div class="c-rank">${c.is_joker?'':c.rank_name}</div>`;

  if(clickable){
    el.onclick=()=>{
      if(selected.has(c.id)) selected.delete(c.id);
      else selected.add(c.id);
      el.classList.toggle('selected',selected.has(c.id));
    };
    if(selected.has(c.id)) el.classList.add('selected');
  }
  return el;
}

function phaseLabel(p){
  return{deal:'发牌',bid:'叫牌',bury:'埋底',play:'打牌',score:'结算',done:'结束'}[p]||p;
}

async function api(path, method='GET', body=null){
  try{
    const opts={method,headers:{'Content-Type':'application/json'}};
    if(body) opts.body=JSON.stringify(body);
    const r=await fetch(path,opts);
    if(!r.ok){ const e=await r.json(); alert(e.detail||'错误'); return null; }
    return await r.json();
  }catch(e){ console.error(e); return null; }
}

// 启动
window.onload = () => newGame();
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8765, reload=False)
