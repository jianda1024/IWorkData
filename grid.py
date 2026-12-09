from __future__ import annotations

from enum import Enum
from typing import NamedTuple

import pandas as pd


# region ======  公共基础层  ======
class Mode(Enum):
    QTY = 'ByQTY'  # 按数量交易
    AMT = 'ByAMT'  # 按金额交易
    HOLD = 'Hold'  # 不交易


class State(Enum):
    INIT = "Init"  # 初始状态
    DONE = "Done"  # 结束状态
    BULL_TREND = "Bull_Trend"  # 多头趋势
    BULL_DECAY = "Bull_Decay"  # 多头衰竭
    BEAR_TREND = "Bear_Trend"  # 空头趋势
    BEAR_DECAY = "Bear_Decay"  # 空头衰竭
    RANGE_WAVE = "Range_Wave"  # 区间震荡


# endregion
# region ======  数据模型层  ======
class ModBar:
    __slots__ = ('datetime', 'raw',
                 'sma', 'macd', 'atr',
                 'avl', 'obv', 'kma'
                 )

    def __init__(self, bar):
        self.raw = ModRaw(bar)
        self.sma: dict[int, float] = {}
        self.kma: ModKMA | None = None
        self.avl: ModAVL | None = None
        self.atr: ModATR | None = None
        self.obv: ModOBV | None = None
        self.macd: ModMACD | None = None


class ModRaw:
    __slots__ = ('datetime', 'volume', 'money', 'price', 'open', 'high', 'low', 'close')

    def __init__(self, bar):
        self.datetime = bar.datetime
        self.volume = round(float(bar.volume), 3)  # 交易量
        self.money = round(float(bar._base.money), 3)  # 交易金额
        self.price = round(float(bar.price), 3)  # 最新价
        self.close = round(float(bar.close), 3)  # 收盘价
        self.open = round(float(bar.open), 3)  # 开盘价
        self.high = round(float(bar.high), 3)  # 最高价
        self.low = round(float(bar.low), 3)  # 最低价

    def agg(self, bar):
        self.datetime = bar.datetime
        self.volume = round(self.volume + float(bar.volume), 3)
        self.money = round(self.money + float(bar._base.money), 3)
        self.close = round(float(bar.close), 3)
        self.high = round(max(self.high, float(bar.high)), 3)
        self.low = round(min(self.low, float(bar.low), 3))


class ModPos:
    __slots__ = ('symbol', 'total_amount', 'avail_amount', 'curr_price', 'cost_price')

    def __init__(self, pos):
        self.symbol = pos.sid  # 股票代码
        self.total_amount = pos.amount  # 总持仓数量
        self.avail_amount = pos.enable_amount  # 可用持仓数量
        self.curr_price = pos.last_sale_price  # 最新价格
        self.cost_price = pos.cost_basis  # 成本价格

    def update(self, pos):
        self.total_amount = pos.amount
        self.avail_amount = pos.enable_amount
        self.curr_price = pos.last_sale_price
        self.cost_price = pos.cost_basis

    @property
    def total_value(self):
        return round(self.total_amount * self.curr_price, 3)  # 总市值

    @property
    def avail_value(self):
        return round(self.avail_amount * self.curr_price, 3)  # 可用市值

    @property
    def principal(self):
        return round(self.total_amount * self.cost_price, 3)  # 本金


class ModAct:
    __slots__ = ('code', 'mode', 'value', 'remark', 'limit_price', 'is_clr_first', 'is_mkt_order', 'next_status')

    def __init__(self, code: str, mode=Mode.HOLD, value=0.0):
        self.code = code  # 股票代码
        self.mode = mode  # 交易模式：QTY、ATM
        self.value = value  # 交易的股数或金额
        self.remark: str = ""  # 描述说明
        self.limit_price: float | None = None  # 保护限价
        self.is_clr_first: bool = False  # 是否先撤销挂单
        self.is_mkt_order: bool = False  # 是否市价单
        self.next_status: State | None = None  # 下一个状态

    def log(self, remark: str):
        """描述说明"""
        self.remark = remark
        return self

    def limit(self, price: float):
        """设置限价"""
        self.limit_price = price
        return self

    def clear(self):
        """标记为：先撤销挂单"""
        self.is_clr_first = True
        return self

    def market(self):
        """标记为：市价单"""
        self.is_mkt_order = True
        return self

    def next(self, status: State):
        """下一状态"""
        self.next_status = status
        return self


class ModKMA:
    __slots__ = ('est_price', 'post_cov', 'base_atr')

    def __init__(self, est_price=0.0, post_cov=0.0, base_atr=0.0):
        self.est_price = est_price  # 卡尔曼平滑价格
        self.post_cov = post_cov  # 后验估计价格方差
        self.base_atr = base_atr  # 常态基准ATR


class ModATR(NamedTuple):
    tr_sum: float = 0.0  # 平滑后的 TR 和
    val: float = 0.0  # 平均真实波幅


class ModAVL(NamedTuple):
    sum_money: float = 0.0  # 当日成交额总和
    sum_volume: float = 0.0  # 当日成交量总和
    win_vwap: float = 0.0  # 目标成交量：成交量加权平均价
    acc_vwap: float = 0.0  # 当日：成交量加权平均价


class ModOBV(NamedTuple):
    val: float = 0.0  # OBV 累积值
    ema: float = 0.0  # OBV 的均线


class ModMACD(NamedTuple):
    fast: float = 0.0
    slow: float = 0.0
    dif: float = 0.0
    dea: float = 0.0
    val: float = 0.0


# endregion
# region ======  技术指标层  ======
class IndSMA:
    @classmethod
    def calc(cls, bars: list, periods: list):
        if not bars: return
        length = len(bars)
        cur_sma = bars[-1].sma
        tmp_avg = None

        for p in periods:
            if length > p:
                cur_sma[p] = sum([bar.raw.close for bar in bars[-p:]]) / p
            else:
                if tmp_avg is None:
                    tmp_avg = sum([bar.raw.close for bar in bars]) / length
                cur_sma[p] = tmp_avg


class IndKMA:
    @classmethod
    def calc(cls, bars: list, sens=0.05, atr_period=20):
        if not bars: return

        bar = bars[-1]
        close = bar.raw.close
        atr = max(bar.atr.val, close * 0.0005)
        atr_sq = atr * atr
        if len(bars) == 1:
            bar.kma = ModKMA(est_price=close, post_cov=atr_sq, base_atr=atr)
            return

        # 常态基准ATR、波动率突变比
        prev = bars[-2].kma
        base_atr = prev.base_atr + (2.0 / (atr_period + 1.0)) * (atr - prev.base_atr)
        vol_ratio = min(max(atr / base_atr, 0.5), 3.0)

        # 过程噪声方程、测量噪声方差、先验预测方差、卡尔曼残差
        proc_cov = (base_atr * base_atr) * sens
        meas_cov = atr_sq * (vol_ratio * vol_ratio)
        pred_cov = prev.post_cov + proc_cov
        gran = pred_cov / (pred_cov + meas_cov)

        est_price = prev.est_price + gran * (close - prev.est_price)
        post_cov = (1.0 - gran) * pred_cov
        bar.kma = ModKMA(est_price=est_price, post_cov=post_cov, base_atr=base_atr)


class IndAVL:
    @classmethod
    def calc(cls, bars: list, ctx: RunCtx, max_bars: int = 60):
        if not bars: return
        bar = bars[-1]

        win_money = 0.0
        win_volume = 0.0
        vol_window = ctx.avl_vol_thr
        for b in reversed(bars[-max_bars:]):
            win_money += b.raw.money
            win_volume += b.raw.volume
            if win_volume >= vol_window > 0:
                break
        win_vwap = round(win_money / win_volume, 3) if win_volume > 0 else bar.raw.close

        if len(bars) == 1:
            sum_money = bar.raw.money
            sum_volume = bar.raw.volume
        else:
            pre_avl = bars[-2].avl
            sum_money = pre_avl.sum_money + bar.raw.money
            sum_volume = pre_avl.sum_volume + bar.raw.volume
        acc_vwap = round(sum_money / sum_volume, 3) if sum_volume > 0 else bar.raw.close
        bar.avl = ModAVL(sum_money=sum_money, sum_volume=sum_volume, win_vwap=win_vwap, acc_vwap=acc_vwap)


class IndATR:
    @classmethod
    def calc(cls, bars: list, period: int = 14) -> None:
        if not bars: return
        bar = bars[-1]
        raw = bar.raw

        if len(bars) == 1:
            tr_sum = raw.high - raw.low
            val = round(tr_sum, 4)
            bar.atr = ModATR(tr_sum=tr_sum, val=val)
            return

        pre = bars[-2]
        pre_atr = pre.atr
        tr = max(raw.high - raw.low, abs(raw.high - pre.raw.close), abs(raw.low - pre.raw.close))

        if len(bars) <= period + 1:
            tr_sum = pre_atr.tr_sum + tr
            val = round(tr_sum / len(bars), 4)
        else:
            tr_sum = pre_atr.tr_sum - pre_atr.tr_sum / period + tr
            val = round(tr_sum / period, 4)
        bar.atr = ModATR(tr_sum=tr_sum, val=val)


class IndOBV:
    T1_MULT = {
        "09:45": 6.30, "10:00": 3.70, "10:15": 2.80, "10:30": 2.30,
        "10:45": 2.02, "11:00": 1.84, "11:15": 1.72, "11:30": 1.63,
        "13:15": 1.54, "13:30": 1.45, "13:45": 1.37, "14:00": 1.29,
        "14:15": 1.22, "14:30": 1.15, "14:45": 1.09, "15:00": 1.00,
    }

    T0_MULT = {
        "09:45": 4.20, "10:00": 2.75, "10:15": 2.20, "10:30": 1.90,
        "10:45": 1.72, "11:00": 1.60, "11:15": 1.52, "11:30": 1.46,
        "13:15": 1.40, "13:30": 1.34, "13:45": 1.28, "14:00": 1.22,
        "14:15": 1.17, "14:30": 1.12, "14:45": 1.07, "15:00": 1.00,
    }

    @classmethod
    def calc(cls, bars: list, period=20):
        if not bars: return
        bar = bars[-1]
        raw = bar.raw
        if len(bars) == 1:
            val = cls._next_vol(raw.open, raw.close, raw.volume)
            bar.obv = ModOBV(val=val, ema=val)
            return
        cls._calc_obv(bars, period, mult=1.0)

    @classmethod
    def calc_today(cls, bars: list, period=20):
        if len(bars) < 2: return
        key = bars[-1].datetime.strftime("%H:%M")
        mult = cls.T1_MULT.get(key, 1.0)
        cls._calc_obv(bars, period, mult=mult)

    @classmethod
    def _calc_obv(cls, bars: list, period: int, mult=1.0):
        bar, pre = bars[-1], bars[-2]
        raw = bar.raw
        vol = cls._next_vol(pre.raw.close, raw.close, raw.volume)
        val = mult * vol + pre.obv.val
        ema = cls._next_ema(pre.obv.ema, val, period)
        bar.obv = ModOBV(val=val, ema=ema)

    @staticmethod
    def _next_vol(pre_close: float, close: float, volume: float):
        if close > pre_close:
            return volume
        if close < pre_close:
            return - volume
        return 0

    @staticmethod
    def _next_ema(pre_val: float, val: float, period: int):
        alpha = 2.0 / (period + 1)
        return alpha * val + (1 - alpha) * pre_val


class IndMACD:
    @classmethod
    def calc(cls, bars: list, fast_period=12, slow_period=26, sign_period=9):
        if not bars: return
        bar = bars[-1]
        price = bar.raw.close

        if len(bars) == 1:
            bar.macd = ModMACD(fast=price, slow=price)
            return

        pre_macd = bars[-2].macd
        fast = pre_macd.fast + (2.0 / (fast_period + 1) * (price - pre_macd.fast))
        slow = pre_macd.slow + (2.0 / (slow_period + 1) * (price - pre_macd.slow))
        dif = fast - slow
        dea = pre_macd.dea + (2.0 / (sign_period + 1) * (dif - pre_macd.dea))
        val = round((dif - dea) * 2.0, 4)
        bar.macd = ModMACD(fast=fast, slow=slow, dif=dif, dea=dea, val=val)


# endregion
# region ======  策略逻辑层  ======
class Stg:
    @staticmethod
    def match(mkt: Market) -> bool:
        return False

    @staticmethod
    def apply(mkt: Market) -> ModAct:
        return ModAct("")


class StgBullTrend(Stg):
    @staticmethod
    def match(mkt: Market) -> bool:
        return False

    @staticmethod
    def apply(mkt: Market) -> ModAct:
        return ModAct("")


class StgBullDecay(Stg):
    @staticmethod
    def match(mkt: Market) -> bool:
        return False

    @staticmethod
    def apply(mkt: Market) -> ModAct:
        return ModAct("")


class StgBearTrend(Stg):
    @staticmethod
    def match(mkt: Market) -> bool:
        return False

    @staticmethod
    def apply(mkt: Market) -> ModAct:
        return ModAct("")


class StgBearDecay(Stg):
    @staticmethod
    def match(mkt: Market) -> bool:
        return False

    @staticmethod
    def apply(mkt: Market) -> ModAct:
        return ModAct("")


class StgRangeWave(Stg):
    @staticmethod
    def match(mkt: Market) -> bool:
        return False

    @staticmethod
    def apply(mkt: Market) -> ModAct:
        return ModAct("")


# endregion
# region ======  环境和配置  ======
class Env:
    markets: dict[str, Market] = {}  # 股票行情
    is_live_env = False  # 是否实盘环境


class RunCtx:
    __slots__ = ('state', 'avl_vol_thr', 'vol_ma20')

    def __init__(self):
        self.state: State = State.INIT  # 当前趋势状态
        self.avl_vol_thr = None  # AVL成交量门槛
        self.vol_ma20 = None  # AVL成交量门槛


# endregion
# region ======  行情和交易  ======
class Market:
    def __init__(self, symbol: str):
        self.symbol: str = symbol  # 股票代码
        self.dayBus: list[ModBar] = []  # 日线数据
        self.minBus: list[ModBar] = []  # 分钟数据
        self.dayBar: ModBar | None = None  # 当前日K
        self.curPos: ModPos | None = None  # 当前持仓
        self.runCtx: RunCtx | None = None  # 上下文数据

    def init(self, day_df: pd.DataFrame):
        self.runCtx = RunCtx()
        for _, row in day_df.iterrows():
            self.dayBus.append(ModBar(row))
        return self

    def push(self, pos, bar):
        self.minBus.append(ModBar(bar))
        if self.dayBar is None:
            self.dayBar = ModBar(bar)
            self.curPos = ModPos(pos)
        else:
            self.dayBar.raw.agg(bar)
            self.curPos.update(pos)


class Solver:
    @classmethod
    def init(cls, mkt: Market):
        bars = []
        for bar in mkt.dayBus:
            bars.append(bar)
            cls.calc_day(bars)
        avg_vol_20 = sum(bar.raw.volume for bar in bars[-20:]) / min(len(bars), 20)
        mkt.runCtx.avl_vol_thr = avg_vol_20 / 240 * 30

    @classmethod
    def calc(cls, mkt: Market):
        cls.calc_min(mkt)
        bar = mkt.minBus[-1]
        if bar.raw.datetime.minute % 15 == 0:
            bars = [*mkt.dayBus, mkt.dayBar]
            cls.calc_day(bars)

    @staticmethod
    def calc_day(bars: list):
        IndMACD.calc(bars, 12, 26, 9)
        IndATR.calc(bars, 14)
        IndOBV.calc(bars, 20)

    @staticmethod
    def calc_min(mkt: Market):
        bars = mkt.minBus
        IndMACD.calc(bars, 12, 26, 9)
        IndAVL.calc(bars, mkt.runCtx)
        IndATR.calc(bars, 14)


class Runner:
    breakers: list[type[Stg]] = []
    stg_dict: dict[State, type[Stg]] = {
        State.BULL_TREND: StgBullTrend,
        State.BULL_DECAY: StgBullDecay,
        State.BEAR_TREND: StgBearTrend,
        State.BEAR_DECAY: StgBearDecay,
        State.RANGE_WAVE: StgRangeWave,
    }

    @classmethod
    def eval(cls, mkt: Market) -> ModAct:
        if mkt.status == State.DONE:
            return ModAct(mkt.symbol)

        # 熔断策略
        for breaker in cls.breakers:
            if breaker.match(mkt):
                action = breaker.apply(mkt)
                cls._swap_status(mkt, action.next_status)
                return action

        # 定时检测状态
        cur_time = mkt.minBus[-1].raw.datetime
        if mkt.status == State.INIT or cur_time.minute % 15 == 0:
            new_status = cls._pick_status(mkt)
            cls._swap_status(mkt, new_status)

        # 执行当前状态策略
        stg = cls.stg_dict.get(mkt.status)
        if stg is None:
            return ModAct(mkt.symbol)
        return stg.apply(mkt)

    @staticmethod
    def _swap_status(mkt: Market, new_status: State | None):
        if new_status is not None and mkt.status != new_status:
            log.info(f"[{mkt.symbol:<9}] | status: {mkt.status} -> {new_status}")
            mkt.status = new_status

    @classmethod
    def _pick_status(cls, mkt: Market):
        if StgBullTrend.match(mkt):
            return State.BULL_TREND
        if StgBullDecay.match(mkt):
            return State.BULL_DECAY
        if StgBearTrend.match(mkt):
            return State.BEAR_TREND
        if StgBearDecay.match(mkt):
            return State.BEAR_DECAY
        return State.RANGE_WAVE


class Trader:
    @classmethod
    def exec(cls, act: ModAct):
        if not act or act.mode == Mode.HOLD:
            return
        if act.remark:
            log.info(f"[{act.code:<9}] | mode={act.mode.name:<6} | value={act.value:>8} | {act.remark}")
        if Env.is_live_env:
            cls._exec_live(act)
        else:
            cls._exec_test(act)

    @classmethod
    def _exec_test(cls, action: ModAct):
        if not action.value:
            return
        if action.is_mkt_order and action.mode == Mode.QTY:
            pass
        elif action.mode == Mode.AMT:
            pass
        elif action.mode == Mode.QTY:
            pass

    @classmethod
    def _exec_live(cls, action: ModAct):
        if action.is_clr_first:
            for item in get_open_orders(action.code) or []:
                cancel_order(item)
        if not action.value:
            return
        if action.is_mkt_order and action.mode == Mode.QTY:
            # 市价委托，按股数
            order_market(action.code, action.value, limit_price=action.limit_price, market_type=0)
        elif action.mode == Mode.AMT:
            # 限价委托，按金额
            order_value(action.code, action.value, limit_price=action.limit_price)
        elif action.mode == Mode.QTY:
            # 限价委托，按股数
            order(action.code, action.value, limit_price=action.limit_price)


# endregion
# region ====== PTrade 环境 ======
def initialize(context):
    """启动时执行一次"""
    pass


def before_trading_start(context, data):
    """每天交易开始之前执行一次"""
    positions = context.portfolio.positions
    all_codes = list(positions.keys())
    set_universe(pos_codes)
    day_history = get_history(250, frequency='1d', security_list=all_codes, fq='dypre')
    for code in all_codes:
        day_df = day_history.query(f'code in ["{code}"]')
        market = Market(code).init(day_df)
        Solver.init(market)
        Env.markets[code] = market


def handle_data(context, data):
    """每个单位周期执行一次"""
    if not Env.markets:
        before_trading_start(context, data)
    positions = context.portfolio.positions
    for symbol, market in Env.markets.items():
        bar = data[symbol]
        pos = positions.get(symbol)
        if not bar:
            continue
        market.push(pos, bar)
        Solver.calc(market)
        action = Runner.eval(market)
        Trader.exec(action)


def after_trading_end(context, data):
    """每天交易结束之后执行一次"""
    pass

# endregion
