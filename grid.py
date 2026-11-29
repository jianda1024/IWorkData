from __future__ import annotations

from enum import Enum
from typing import NamedTuple

import pandas as pd


# region ======  数据模型层  ======
class ModBar:
    __slots__ = ('datetime', 'bar',
                 'sma', 'macd', 'atr',
                 'avl', 'obv', 'rsi',
                 )

    def __init__(self, bar):
        self.datetime = bar.datetime
        self.bar = ModKLine(bar)
        self.sma: dict[int, float] = {}
        self.macd: ModMACD | None = None

        self.avl: ModAVL | None = None
        self.atr: ModATR | None = None
        self.obv: ModOBV | None = None
        self.rsi: ModRSI | None = None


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


class ModKLine:
    __slots__ = ('volume', 'money', 'price', 'open', 'high', 'low', 'close')

    def __init__(self, bar):
        self.volume = round(float(bar.volume), 3)  # 交易量
        self.money = round(float(bar._base.money), 3)  # 交易金额
        self.price = round(float(bar.price), 3)  # 最新价
        self.close = round(float(bar.close), 3)  # 收盘价
        self.open = round(float(bar.open), 3)  # 开盘价
        self.high = round(float(bar.high), 3)  # 最高价
        self.low = round(float(bar.low), 3)  # 最低价

    def agg(self, bar):
        self.volume = round(self.volume + float(bar.volume), 3)
        self.money = round(self.money + float(bar._base.money), 3)
        self.close = round(float(bar.close), 3)
        self.high = round(max(self.high, float(bar.high)), 3)
        self.low = round(min(self.low, float(bar.low), 3))


class ModMACD(NamedTuple):
    fast: float = 0.0
    slow: float = 0.0
    dif: float = 0.0
    dea: float = 0.0
    val: float = 0.0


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
    ma: float = 0.0  # OBV 的均线


class ModRSI(NamedTuple):
    gain: float = 0.0
    loss: float = 0.0
    val: float | None = None  # None 表示数据不足、RSI 无效


class Mode(Enum):
    QTY = 'ByQTY'  # 按数量交易
    AMT = 'ByAMT'  # 按金额交易
    HOLD = 'Hold'  # 不交易


class Status(Enum):
    INIT = "init"  # 初始状态
    BULL_TREND = "bull_trend"  # 多头趋势
    BULL_DECAY = "bull_decay"  # 多头衰竭
    BEAR_TREND = "bear_trend"  # 空头趋势
    BEAR_DECAY = "bear_decay"  # 空头衰竭
    RANGE_WAVE = "range_wave"  # 震荡


# endregion
# region ======  技术指标层  ======
class IndMACD:
    @classmethod
    def calc(cls, bars: list, fast_period=12, slow_period=26, sign_period=9):
        if not bars: return
        cur = bars[-1]
        price = cur.bar.close

        if len(bars) == 1:
            cur.macd = ModMACD(fast=price, slow=price)
            return

        pre_macd = bars[-2].macd
        fast = pre_macd.fast + (2.0 / (fast_period + 1) * (price - pre_macd.fast))
        slow = pre_macd.slow + (2.0 / (slow_period + 1) * (price - pre_macd.slow))
        dif = fast - slow
        dea = pre_macd.dea + (2.0 / (sign_period + 1) * (dif - pre_macd.dea))
        val = round((dif - dea) * 2.0, 4)
        cur.macd = ModMACD(fast=fast, slow=slow, dif=dif, dea=dea, val=val)


class IndSMA:
    @classmethod
    def calc(cls, bars: list, periods: list):
        if not bars: return
        length = len(bars)
        cur_sma = bars[-1].sma
        tmp_avg = None

        for p in periods:
            if length > p:
                cur_sma[p] = sum([b.bar.close for b in bars[-p:]]) / p
            else:
                if tmp_avg is None:
                    tmp_avg = sum([b.bar.close for b in bars]) / length
                cur_sma[p] = tmp_avg


class IndAVL:
    @classmethod
    def calc(cls, bars: list, vol_window: float, max_bars: int = 60):
        if not bars: return
        cur = bars[-1]

        win_money = 0.0
        win_volume = 0.0
        for b in reversed(bars[-max_bars:]):
            win_money += b.bar.money
            win_volume += b.bar.volume
            if win_volume >= vol_window > 0:
                break
        win_vwap = round(win_money / win_volume, 3) if win_volume > 0 else cur.bar.close

        if len(bars) == 1:
            sum_money = cur.bar.money
            sum_volume = cur.bar.volume
        else:
            pre_avl = bars[-2].avl
            sum_money = pre_avl.sum_money + cur.bar.money
            sum_volume = pre_avl.sum_volume + cur.bar.volume
        acc_vwap = round(sum_money / sum_volume, 3) if sum_volume > 0 else cur.bar.close
        cur.avl = ModAVL(sum_money=sum_money, sum_volume=sum_volume, win_vwap=win_vwap, acc_vwap=acc_vwap)


class IndATR:
    @classmethod
    def calc(cls, bars: list, period: int = 14) -> None:
        if not bars: return
        cur = bars[-1]
        cur_bar = cur.bar

        if len(bars) == 1:
            tr_sum = cur_bar.high - cur_bar.low
            val = round(tr_sum, 4)
            cur.atr = ModATR(tr_sum=tr_sum, val=val)
            return

        pre = bars[-2]
        pre_atr = pre.atr
        tr = max(cur_bar.high - cur_bar.low, abs(cur_bar.high - pre.bar.close), abs(cur_bar.low - pre.bar.close))

        if len(bars) <= period + 1:
            tr_sum = pre_atr.tr_sum + tr
            val = round(tr_sum / len(bars), 4)
        else:
            tr_sum = pre_atr.tr_sum - pre_atr.tr_sum / period + tr
            val = round(tr_sum / period, 4)
        cur.atr = ModATR(tr_sum=tr_sum, val=val)


class IndOBV:
    @classmethod
    def calc(cls, bars: list, period: int = 20) -> None:
        if not bars: return
        cur = bars[-1]
        cur_bar = cur.bar
        if len(bars) == 1:
            cur.obv = ModOBV()
            return

        pre = bars[-2]
        pre_obv = pre.obv
        if cur_bar.close > pre.bar.close:
            val = pre_obv.val + cur_bar.volume
        elif cur_bar.close < pre.bar.close:
            val = pre_obv.val - cur_bar.volume
        else:
            val = pre_obv.val

        if len(bars) == 2:
            ma = val
        else:
            alpha = 2.0 / (period + 1)
            ma = alpha * val + (1 - alpha) * pre_obv.ma
        cur.obv = ModOBV(val=val, ma=ma)


class IndRSI:
    @classmethod
    def calc(cls, bars: list, period=14):
        if not bars: return

        cur = bars[-1]
        close = cur.bar.close
        if len(bars) == 1:
            cur.rsi = ModRSI()
            return

        pre = bars[-2]
        pre_rsi = pre.rsi
        change = close - pre.bar.close
        gain = change if change > 0 else 0.0
        loss = -change if change < 0 else 0.0

        if len(bars) <= period + 1:
            n = len(bars) - 1
            cur_gain = (pre_rsi.gain * (n - 1) + gain) / n
            cur_loss = (pre_rsi.loss * (n - 1) + loss) / n
        else:
            cur_gain = (pre_rsi.gain * (period - 1) + gain) / period
            cur_loss = (pre_rsi.loss * (period - 1) + loss) / period

        val = None
        if len(bars) > period:
            if cur_loss == 0:
                val = 100.0
            else:
                rs = cur_gain / cur_loss
                val = round(100.0 - 100.0 / (1.0 + rs), 4)
        cur.rsi = ModRSI(gain=cur_gain, loss=cur_loss, val=val)


## 卡尔曼滤波趋势、R平方与斜率双特征控制
# endregion
# region ======  策略逻辑层  ======
class Act:
    __slots__ = ('symbol', 'mode', 'value', 'limit_price', 'clear_first', 'market_bill', 'description')

    def __init__(self, symbol: str, mode=Mode.HOLD, value=None):
        self.symbol = symbol  # 股票代码
        self.mode = mode  # 交易模式：QTY、ATM
        self.value = value  # 交易的股数或金额
        self.limit_price: float | None = None
        self.clear_first: bool = False
        self.market_bill: bool = False
        self.description: str = ""

    def limit(self, price: float):
        """设置限价"""
        self.limit_price = price
        return self

    def clear(self):
        """标记为：先撤销挂单"""
        self.clear_first = True
        return self

    def market(self):
        """标记为：市价单"""
        self.market_bill = True
        return self

    def desc(self, desc: str):
        """描述说明"""
        self.description = desc
        return self


class Stg:
    def next_state(self):
        pass

    def execute(self):
        pass


class StgInit(Stg):
    def next_state(self):
        pass

    def execute(self):
        pass


class StgBullTrend(Stg):
    def next_state(self):
        pass

    def execute(self):
        pass


class StgBullDecay(Stg):
    def next_state(self):
        pass

    def execute(self):
        pass


class StgBearTrend(Stg):
    def next_state(self):
        pass

    def execute(self):
        pass


class StgBearDecay(Stg):
    def next_state(self):
        pass

    def execute(self):
        pass


class StgRangeWave(Stg):
    def next_state(self):
        pass


# endregion
# region ======  行情和交易  ======
class Cfg:
    base_fund = 3000  # 交易基础金额（元）


class Env:
    markets: dict[str, Market] = {}


class Market:
    def __init__(self, symbol: str):
        self.symbol = symbol  # 股票代码
        self.dayBus: list[ModBar] = []  # 日线数据
        self.minBus: list[ModBar] = []  # 分钟数据
        self.dayBar: ModBar | None = None  # 当前日K
        self.curPos: ModPos | None = None  # 当前持仓
        self.status: Status | None = None  # 当前状态
        self.ctxVar = {}  # 上下文参数

    def init(self, day_df: pd.DataFrame):
        self.status = Status.INIT
        for _, row in day_df.iterrows():
            self.dayBus.append(ModBar(row))
        return self

    def next(self, pos, bar):
        self.minBus.append(ModBar(bar))
        if self.dayBar is None:
            self.dayBar = ModBar(bar)
            self.curPos = ModPos(pos)
        else:
            self.dayBar.bar.agg(bar)
            self.curPos.update(pos)


class Solver:
    @classmethod
    def init(cls, mkt: Market):
        bars = []
        for bar in mkt.dayBus:
            bars.append(bar)
            cls.calc_day(bars)
        avg_vol_20 = sum(b.bar.volume for b in bars[-20:]) / min(len(bars), 20)
        mkt.ctxVar['vol_window'] = avg_vol_20 / 240 * 30

    @classmethod
    def next(cls, mkt: Market):
        cls.calc_min(mkt)
        bar = mkt.minBus[-1]
        if bar.datetime.minute % 15 == 0:
            bars = [*mkt.dayBus, mkt.dayBar]
            cls.calc_day(bars)

    @staticmethod
    def calc_day(bars: list):
        IndMACD.calc(bars, 12, 26, 9)
        IndATR.calc(bars, 14)
        IndOBV.calc(bars, 20)
        IndRSI.calc(bars, 14)

    @staticmethod
    def calc_min(mkt: Market):
        bars = mkt.minBus
        IndMACD.calc(bars, 12, 26, 9)
        IndAVL.calc(bars, mkt.ctxVar.get('vol_window'))
        IndATR.calc(bars, 14)


class Trader:
    @classmethod
    def exec(cls, act: Act):
        if act.mode == Mode.HOLD:
            return
        if not act.value:
            return
        if act.clear_first:
            return
        if act.mode == Mode.AMT:
            order_value(act.symbol, act.value, act.limit_price)
            return
        if act.mode == Mode.QTY:
            if act.market_bill:
                order_market(act.symbol, act.value, 0, act.limit_price)
            else:
                order(act.symbol, act.value, act.limit_price)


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
        market.next(pos, bar)
        Solver.next(market)


def after_trading_end(context, data):
    """每天交易结束之后执行一次"""
    pass

# endregion
