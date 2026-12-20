from __future__ import annotations

import json
import os
from enum import Enum
from typing import NamedTuple, TYPE_CHECKING, Any

import pandas as pd

# region ======    基础组件    ======
if TYPE_CHECKING:
    log: Any
    set_universe = get_history = lambda *a, **kw: Any
    cancel_order = get_open_orders = lambda *a, **kw: Any
    order_market = order_value = order = lambda *a, **kw: Any
    run_interval = lambda *a, **kw: Any


class Mode(Enum):
    QTY = 'ByQTY'  # 按数量交易
    AMT = 'ByAMT'  # 按金额交易
    HOLD = 'Hold'  # 不交易


class State(Enum):
    IDLE_INIT = "Idle_Init"  # 初始状态
    IDLE_DONE = "Idle_Done"  # 结束状态
    BULL_MAIN = "Bull_Main"  # 多头趋势
    BULL_FADE = "Bull_Fade"  # 多头衰竭
    BEAR_MAIN = "Bear_Main"  # 空头趋势
    BEAR_FADE = "Bear_Fade"  # 空头衰竭
    BAND_WAVE = "Band_Wave"  # 区间震荡


class OptLog:
    _parts = []

    @classmethod
    def add(cls, text: str):
        cls._parts.append(str(text))
        return cls

    @classmethod
    def send(cls):
        if not cls._parts: return
        msg = " | ".join(cls._parts)
        if Env.in_ptrade:
            log.info(msg)
        else:
            print(msg)
        cls._parts.clear()


class JsonStore:
    FILE = "grid_data.json"
    _path: str | None = None
    _data: dict = {}

    @classmethod
    def init(cls, root_dir: str):
        cls._path = os.path.join(root_dir, cls.FILE)
        cls._data = {}
        cls._read()

    @classmethod
    def get(cls, symbol: str, field: str, default=None):
        return cls._data.get(symbol, {}).get(field, default)

    @classmethod
    def set(cls, symbol: str, field: str, value):
        cls._data.setdefault(symbol, {})[field] = value
        cls._write()

    @classmethod
    def _read(cls):
        try:
            with open(cls._path, "r", encoding="utf-8") as f:
                cls._data = json.load(f)
        except (OSError, json.JSONDecodeError):
            cls._data = {}

    @classmethod
    def _write(cls):
        tmp = cls._path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cls._data, f, ensure_ascii=False, indent=4)
        os.replace(tmp, cls._path)


# endregion
# region ======    数据模型    ======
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
        self.low = round(min(self.low, float(bar.low)), 3)


class ModNet:
    __slots__ = ("base", "high", "low", "cur")

    def __init__(self, base: float):
        self.base = base  # 基准价
        self.high = base  # 最高价
        self.low = base  # 最低价
        self.cur = base  # 当前价

    def update(self, price: float):
        self.cur = price
        self.high = max(self.high, price)
        self.low = min(self.low, price)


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
    __slots__ = ('code', 'mode', 'value', 'remark', 'limit_price', 'is_clr_first', 'is_mkt_order', 'next_state')

    def __init__(self, code: str, mode=Mode.HOLD, value=0.0):
        self.code = code  # 股票代码
        self.mode = mode  # 交易模式：QTY、ATM
        self.value = value  # 交易的股数或金额
        self.remark: str = ""  # 描述说明
        self.limit_price: float | None = None  # 保护限价
        self.is_clr_first: bool = False  # 是否先撤销挂单
        self.is_mkt_order: bool = False  # 是否市价单
        self.next_state: State | None = None  # 下一个状态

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

    def next(self, state: State):
        """下一状态"""
        self.next_state = state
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
# region ======    技术指标    ======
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
        945: 6.30, 1000: 3.70, 1015: 2.80, 1030: 2.30,
        1045: 2.02, 1100: 1.84, 1115: 1.72, 1130: 1.63,
        1315: 1.54, 1330: 1.45, 1345: 1.37, 1400: 1.29,
        1415: 1.22, 1430: 1.15, 1445: 1.09, 1500: 1.00,
    }

    T0_MULT = {
        945: 4.20, 1000: 2.75, 1015: 2.20, 1030: 1.90,
        1045: 1.72, 1100: 1.60, 1115: 1.52, 1130: 1.46,
        1315: 1.40, 1330: 1.34, 1345: 1.28, 1400: 1.22,
        1415: 1.17, 1430: 1.12, 1445: 1.07, 1500: 1.00,
    }

    @classmethod
    def calc(cls, bars: list, period: int = 20):
        if not bars:
            return
        vol = bars[-1].raw.volume
        cls._update(bars, vol, period)

    @classmethod
    def calc_today(cls, bars: list, ctx: RunCtx, period: int = 20):
        if len(bars) < 2:
            return
        bar = bars[-1]
        key = bar.datetime.hour * 100 + bar.datetime.minute
        mult_table = cls.T0_MULT if ctx.settle == 'T+0' else cls.T1_MULT
        multiplier = mult_table.get(key, 1.0)

        est_vol = multiplier * bar.raw.volume
        if multiplier > 2.0 and ctx.vol_ma20 > 0:
            est_vol = min(est_vol, 2.5 * ctx.vol_ma20)
        cls._update(bars, est_vol, period)

    @classmethod
    def _update(cls, bars: list, volume: float, period: int):
        bar = bars[-1]
        raw = bar.raw
        if len(bars) == 1:
            val = cls._clv(raw.open, raw) * volume
            bar.obv = ModOBV(val=val, ema=val)
            return

        pre = bars[-2]
        val = pre.obv.val + cls._clv(pre.raw.close, raw) * volume
        ema = pre.obv.ema + (2.0 / (period + 1)) * (val - pre.obv.ema)
        bar.obv = ModOBV(val=val, ema=ema)

    @staticmethod
    def _clv(pre_close: float, raw: ModRaw):
        true_high = max(raw.high, pre_close)
        true_low = min(raw.low, pre_close)
        true_amp = true_high - true_low
        if true_amp <= 0:
            return 0.0
        clv = (2.0 * raw.close - true_high - true_low) / true_amp
        amp_pct = true_amp / pre_close
        if amp_pct < 0.002:
            clv *= amp_pct / 0.002
        return clv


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
# region ======    规则策略    ======
class Stg:
    @staticmethod
    def match(mkt: Market) -> bool:
        """匹配策略"""
        return False

    @staticmethod
    def react(mkt: Market) -> ModAct:
        """应用策略"""
        return ModAct("")


class StgBullMain(Stg):
    @staticmethod
    def match(mkt: Market) -> bool:
        return False

    @staticmethod
    def react(mkt: Market) -> ModAct:
        return ModAct("")


class StgBullFade(Stg):
    @staticmethod
    def match(mkt: Market) -> bool:
        return False

    @staticmethod
    def react(mkt: Market) -> ModAct:
        return ModAct("")


class StgBearMain(Stg):
    @staticmethod
    def match(mkt: Market) -> bool:
        return False

    @staticmethod
    def react(mkt: Market) -> ModAct:
        return ModAct("")


class StgBearFade(Stg):
    @staticmethod
    def match(mkt: Market) -> bool:
        return False

    @staticmethod
    def react(mkt: Market) -> ModAct:
        return ModAct("")


class StgBandWave(Stg):
    @staticmethod
    def match(mkt: Market) -> bool:
        return False

    @staticmethod
    def react(mkt: Market) -> ModAct:
        return ModAct("")


class GridRule:
    pass


# endregion
# region ======    运行状态    ======
class Env:
    markets: dict[str, Market] = {}  # 股票行情
    in_ptrade: bool = False  # 是否ptrade环境


class RunCtx:
    __slots__ = ('state', 'avl_vol_thr', 'vol_ma20', 'settle')

    def __init__(self):
        self.state: State = State.IDLE_INIT  # 当前趋势状态
        self.avl_vol_thr = None  # AVL成交量门槛
        self.vol_ma20 = None  # 最近20日交易量日均值
        self.settle = 'T+1'  # 交收制度：T+1，T+0


# endregion
# region ======    调度引擎    ======
class Market:
    def __init__(self, symbol: str):
        self.symbol: str = symbol  # 股票代码
        self.dayBus: list[ModBar] = []  # 日线数据
        self.minBus: list[ModBar] = []  # 分钟数据
        self.dayBar: ModBar | None = None  # 当前日K
        self.netBox: ModNet | None = None  # 网格区间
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
        # 上下文
        ctx = mkt.runCtx
        ctx.vol_ma20 = sum(bar.raw.volume for bar in bars[-20:]) / min(len(bars), 20)
        ctx.avl_vol_thr = ctx.vol_ma20 / 240 * 30

    @classmethod
    def calc(cls, mkt: Market):
        """计算指标"""
        cls.calc_min(mkt)
        bar = mkt.minBus[-1]
        if bar.raw.datetime.minute % 15 == 0:
            bars = [*mkt.dayBus, mkt.dayBar]
            cls.calc_day(bars)

    @staticmethod
    def calc_day(bars: list):
        IndATR.calc(bars, 14)
        IndKMA.calc(bars)
        IndSMA.calc(bars, [10, 20, 30, 60])
        IndOBV.calc(bars, 20)
        IndMACD.calc(bars, 12, 26, 9)

    @staticmethod
    def calc_min(mkt: Market):
        bars = mkt.minBus
        IndATR.calc(bars, 14)
        IndAVL.calc(bars, mkt.runCtx)
        IndKMA.calc(bars)
        IndMACD.calc(bars, 12, 26, 9)


class Runner:
    breakers: list[type[Stg]] = []
    stg_dict: dict[State, type[Stg]] = {
        State.BULL_MAIN: StgBullMain,
        State.BULL_FADE: StgBullFade,
        State.BEAR_MAIN: StgBearMain,
        State.BEAR_FADE: StgBearFade,
        State.BAND_WAVE: StgBandWave,
    }

    @classmethod
    def sync(cls, mkt: Market) -> None:
        """判断当前行情状态，并更新"""
        cur_state = mkt.runCtx.state
        if cur_state == State.IDLE_DONE:
            return
        cur_time = mkt.minBus[-1].raw.datetime
        if cur_state != State.IDLE_INIT and cur_time.minute % 15 != 0:
            return
        new_state = cls._eval_state(mkt)
        if cur_time.minute % 30 == 0 or new_state == State.BEAR_MAIN:
            cls._sync_state(mkt, new_state)

    @classmethod
    def eval(cls, mkt: Market) -> ModAct:
        """运行策略，返回交易动作"""
        cur_state = mkt.runCtx.state
        if cur_state == State.IDLE_DONE:
            return ModAct(mkt.symbol)

        # 熔断策略
        for breaker in cls.breakers:
            if breaker.match(mkt):
                action = breaker.react(mkt)
                cls._sync_state(mkt, action.next_state)
                return action

        # 状态策略
        stg = cls.stg_dict.get(cur_state)
        if stg is None:
            return ModAct(mkt.symbol)
        return stg.react(mkt)

    @classmethod
    def _eval_state(cls, mkt: Market):
        if StgBullMain.match(mkt):
            return State.BULL_MAIN
        if StgBullFade.match(mkt):
            return State.BULL_FADE
        if StgBearMain.match(mkt):
            return State.BEAR_MAIN
        if StgBearFade.match(mkt):
            return State.BEAR_FADE
        return State.BAND_WAVE

    @staticmethod
    def _sync_state(mkt: Market, new_state: State | None):
        cur_state = mkt.runCtx.state
        if new_state is None or cur_state == new_state:
            return
        mkt.runCtx.state = new_state
        OptLog.add(f"[{mkt.symbol:<9}]")
        OptLog.add(f"status: {cur_state} -> {new_state}")
        OptLog.send()


class Trader:
    @classmethod
    def exec(cls, act: ModAct):
        """执行交易动作"""
        if not act or act.mode == Mode.HOLD:
            return
        if Env.in_ptrade:
            cls._exec_live(act)
        else:
            cls._exec_test(act)
        if act.remark:
            OptLog.add(f"[{act.code:<9}]")
            OptLog.add(f"mode={act.mode.name:<6}")
            OptLog.add(f"value={act.value:>8.1f}")
            OptLog.add(act.remark)
            OptLog.send()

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
# region ======    平台入口    ======
def initialize(context):
    """启动时执行一次"""
    Env.in_ptrade = callable(globals().get("set_universe"))
    run_interval(context, handle_tick, seconds=3)
    pass


def before_trading_start(context, data):
    """每天交易开始之前执行一次"""
    positions = context.portfolio.positions
    all_codes = list(positions.keys())
    set_universe(all_codes)
    day_history = get_history(250, frequency='1d', security_list=all_codes, fq='dypre')
    for code in all_codes:
        day_df = day_history.query(f'code in ["{code}"]')
        market = Market(code)
        market.init(day_df)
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
        Runner.sync(market)
        Trader.exec(Runner.eval(market))


def handle_tick(context):
    """设定周期触发执行"""


def after_trading_end(context, data):
    """每天交易结束之后执行一次"""
    pass

# endregion
