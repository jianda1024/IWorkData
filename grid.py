from __future__ import annotations

import json
import math
import os
from enum import Enum
from types import SimpleNamespace as Nspace
from typing import Any, NamedTuple, TYPE_CHECKING

import pandas as pd

# region ======    基础组件    ======
if TYPE_CHECKING:
    log: Any
    set_universe = get_history = lambda *a, **kw: Any
    run_interval = get_snapshot = lambda *a, **kw: Any
    cancel_order = get_open_orders = lambda *a, **kw: Any
    order_market = order_value = order = lambda *a, **kw: Any


class Mode(Enum):
    QTY = 'ByQTY'  # 按数量交易
    AMT = 'ByAMT'  # 按金额交易
    HOLD = 'Hold'  # 不交易


class State(Enum):
    IDLE_INIT = -1  # 初始状态
    IDLE_DONE = -2  # 结束状态
    BEAR_MAIN = 0  # 空头趋势
    BEAR_FADE = 1  # 空头衰竭
    BAND_WAVE = 2  # 区间震荡
    BULL_FADE = 3  # 多头衰竭
    BULL_MAIN = 4  # 多头趋势


class OptLog:
    def __init__(self, *parts):
        self._parts = list(map(str, parts))

    def add(self, *parts):
        self._parts.extend(map(str, parts))
        return self

    def clear(self):
        self._parts.clear()

    def __del__(self):
        if self._parts:
            msg = " | ".join(self._parts)
            log.info(msg) if Env.in_ptrade else print(msg)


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
    def update(cls, symbol: str, **fields):
        if fields:
            cls._data.setdefault(symbol, {}).update(fields)
            cls._write()

    @classmethod
    def delete(cls, symbol: str):
        if symbol in cls._data:
            del cls._data[symbol]
            cls._write()

    @classmethod
    def _read(cls):
        if not cls._path:
            return
        try:
            with open(cls._path, "r", encoding="utf-8") as f:
                cls._data = json.load(f)
        except (OSError, json.JSONDecodeError):
            cls._data = {}

    @classmethod
    def _write(cls):
        if not cls._path:
            OptLog("[JsonStore] 尚未初始化")
            return
        try:
            tmp = cls._path + ".tmp"
            txt = json.dumps(cls._data, ensure_ascii=False, indent=4)
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(txt)
            os.replace(tmp, cls._path)
        except OSError as e:
            OptLog(f"[JsonStore] 写入识别：{e}")


# endregion
# region ======    数据模型    ======
class ModBar:
    __slots__ = ('datetime', 'raw',
                 'kma', 'sma', 'macd',
                 'atr', 'obv', 'vwap',
                 )

    def __init__(self, bar):
        self.raw = ModRaw(bar)
        self.sma: dict[int, float] = {}
        self.kma: ModKMA | None = None
        self.atr: ModATR | None = None
        self.obv: ModOBV | None = None
        self.macd: ModMACD | None = None
        self.vwap: ModVWAP | None = None


class ModRaw:
    __slots__ = ('datetime', 'vol', 'amt', 'price', 'open', 'high', 'low', 'close')

    def __init__(self, bar):
        self.datetime = bar.datetime
        self.price = round(float(bar.price), 3)  # 最新价
        self.close = round(float(bar.close), 3)  # 收盘价
        self.open = round(float(bar.open), 3)  # 开盘价
        self.high = round(float(bar.high), 3)  # 最高价
        self.low = round(float(bar.low), 3)  # 最低价
        self.vol = round(float(bar.volume), 3)  # 成交量
        self.amt = round(float(bar._base.money), 3)  # 交易额

    def agg(self, bar):
        self.datetime = bar.datetime
        self.vol = round(self.vol + float(bar.volume), 3)
        self.amt = round(self.amt + float(bar._base.money), 3)
        self.close = round(float(bar.close), 3)
        self.high = round(max(self.high, float(bar.high)), 3)
        self.low = round(min(self.low, float(bar.low)), 3)


class ModTip:
    __slots__ = ('open', 'price', 'pre_close', 'trade_status')

    def __init__(self, tick: dict):
        self.open = round(float(tick['open_px']), 3)  # 今日开盘价
        self.price = round(float(tick['last_px']), 3)  # 最新成交价
        self.pre_close = round(float(tick['preclose_px']), 3)  # 昨日收盘价
        self.trade_status = tick['trade_status']  # 交易状态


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


class ModOBV(NamedTuple):
    val: float = 0.0  # OBV 累积值
    ema: float = 0.0  # OBV 的均线


class ModMACD(NamedTuple):
    fast: float = 0.0
    slow: float = 0.0
    dif: float = 0.0
    dea: float = 0.0
    val: float = 0.0


class ModVWAP(NamedTuple):
    sum_vol: float = 0.0  # 当日累计成交量
    sum_amt: float = 0.0  # 当日累计成交额
    vema: float = 0.0  # 滚动量窗：量能自适应均价
    vwap: float = 0.0  # 当日累计：成交量加权平均价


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

        if len(bars) <= period:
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
        vol = bars[-1].raw.vol
        cls._update(bars, vol, period)

    @classmethod
    def calc_today(cls, bars: list, ctx: RunCtx, period: int = 20):
        if len(bars) < 2:
            return
        bar = bars[-1]
        key = bar.datetime.hour * 100 + bar.datetime.minute
        mult_table = cls.T0_MULT if ctx.settle == 'T+0' else cls.T1_MULT
        multiplier = mult_table.get(key, 1.0)

        # 动态阻尼混合预估
        cur_vol = bar.raw.vol
        if multiplier > 1.0 and ctx.adv20 > 0:
            progress = 1.0 / multiplier
            rel_vol = cur_vol / (ctx.adv20 * progress)
            damping = 0.3 + 0.3 * progress
            future_mult = 1.0 + damping * (rel_vol - 1.0)
            future_mult = max(0.5, min(future_mult, 2.5))
            est_vol = cur_vol + ctx.adv20 * (1.0 - progress) * future_mult
        else:
            est_vol = multiplier * cur_vol
        cls._update(bars, est_vol, period)

    @classmethod
    def _update(cls, bars: list, vol: float, period: int):
        bar = bars[-1]
        raw = bar.raw
        if len(bars) == 1:
            val = cls._clv(raw.open, raw) * vol
            bar.obv = ModOBV(val=val, ema=val)
            return

        pre = bars[-2]
        val = pre.obv.val + cls._clv(pre.raw.close, raw) * vol
        ema = pre.obv.ema + (2.0 / (period + 1)) * (val - pre.obv.ema)
        bar.obv = ModOBV(val=val, ema=ema)

    @staticmethod
    def _clv(pre_close: float, raw: ModRaw):
        # 计算加权系数[-1,1]，以多大比例、向哪个方向计入OBV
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


class IndVWAP:
    @classmethod
    def calc(cls, bars: list, ctx: RunCtx):
        if not bars:
            return
        bar = bars[-1]
        raw = bar.raw
        bar_vwap = (raw.amt / raw.vol) if raw.vol > 0 else raw.close
        if len(bars) == 1:
            init_price = round(bar_vwap, 3)
            bar.vwap = ModVWAP(raw.amt, raw.vol, init_price, init_price)
            return

        alpha = 0.0
        pre = bars[-2].vwap
        sum_amt = pre.sum_amt + raw.amt
        sum_vol = pre.sum_vol + raw.vol
        vol_threshold = ctx.adv20 / 240 * 30
        if vol_threshold > 0 and raw.vol > 0:
            alpha = min(raw.vol / vol_threshold, 1.0)
        vema = round(alpha * bar_vwap + (1.0 - alpha) * pre.vema, 3)
        vwap = round(sum_amt / sum_vol, 3) if sum_vol > 0 else raw.close
        bar.vwap = ModVWAP(sum_amt, sum_vol, vema, vwap)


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


class PosCtrlRule:
    # ========== 【波动率策略：防御型/均衡型/进攻型】 ==========
    # max_atr波幅上限阈值、budget日度总风险预算、pace推进节奏乘数、targets对应State(0~4)目标仓位
    defense = Nspace(max_atr=0.012, budget=0.008, pace=1.30, targets=(0.00, 0.35, 0.60, 0.75, 0.90))
    neutral = Nspace(max_atr=0.020, budget=0.010, pace=1.20, targets=(0.00, 0.25, 0.50, 0.65, 0.80))
    offense = Nspace(max_atr=0.300, budget=0.012, pace=1.10, targets=(0.00, 0.15, 0.40, 0.55, 0.70))

    # ========== 【通用控制参数】 ==========
    boost = 0.50  # 加速收敛系数
    deadband = 0.05  # 调仓死区
    sensitivity = 3.5  # 非线性曲线误差灵敏度系数
    nodes_per_day = 4  # 每日调仓节点总数
    min_atr_floor = 0.005  # 最低日波幅保护下限
    vol_surge_ratio = 1.5  # 放量判定阈值

    @classmethod
    def calc(cls, mkt: Market) -> float:
        cur_state = mkt.runCtx.state
        sma10 = mkt.dayBar.sma[10]
        if cur_state.value < 0 or not sma10:
            return 0.0

        # 计算实时仓位缺口
        atr_pct = mkt.dayBar.atr.val / sma10
        cfg = cls._match_style(atr_pct)
        cur_pos = mkt.curPos.total_value / Var.base_funds
        cur_gap = cfg.targets[cur_state.value] - cur_pos
        abs_gap = abs(cur_gap)
        if abs_gap < cls.deadband:
            return 0.0
        if cur_gap > 0:
            return cls._calc_buy_amount(mkt, cfg, abs_gap, atr_pct)
        return cls._calc_sell_amount(mkt, cfg, abs_gap)

    @classmethod
    def _calc_buy_amount(cls, mkt: Market, cfg: Nspace, abs_gap: float, atr_pct: float) -> float:
        """计算加仓金额"""
        cur_val = mkt.curPos.total_value
        cur_pos = cur_val / Var.base_funds
        buy_min = min(0.08 * cfg.pace, 0.50)  # 最小推进比例
        buy_max = min(0.25 * cfg.pace, 0.80)  # 最大推进比例

        # 【加速】残值收敛加速
        is_boost = cls._is_vol_surge(mkt) or mkt.runCtx.state == State.BULL_MAIN
        boost = cls.boost if is_boost else 0.0

        # 【油门】非线性油门，远快近慢
        alpha = buy_min + (buy_max - buy_min) * math.tanh(cls.sensitivity * abs_gap)
        alpha = alpha + boost * (buy_max - alpha)

        # 【刹车】安全加仓上限
        budget = (cfg.budget / math.sqrt(cls.nodes_per_day)) * (1.0 + boost)
        vol_cap = budget / max(cls.min_atr_floor, atr_pct)

        # 计算加仓金额
        step = min(alpha * abs_gap, vol_cap)
        next_pos = min(cur_pos + step, 1.0)
        return round(Var.base_funds * next_pos - cur_val)

    @classmethod
    def _calc_sell_amount(cls, mkt: Market, cfg: Nspace, abs_gap: float) -> float:
        """计算减仓金额"""
        cur_val = mkt.curPos.total_value
        cur_pos = cur_val / Var.base_funds
        sell_min = min(0.35 * cfg.pace, 0.90)  # 最小推进比例
        sell_max = min(0.85 * cfg.pace, 1.00)  # 最大推进比例

        # 【加速】残值收敛加速
        is_boost = cls._is_vol_surge(mkt) or mkt.runCtx.state == State.BEAR_MAIN
        boost = cls.boost if is_boost else 0.0

        # 【油门】非线性油门，远快近慢
        alpha = sell_min + (sell_max - sell_min) * math.tanh(cls.sensitivity * abs_gap)
        alpha = alpha + boost * (sell_max - alpha)

        # 计算减仓金额
        step = min(alpha * abs_gap, 1.0)
        next_pos = max(cur_pos - step, 0.0)
        return round(Var.base_funds * next_pos - cur_val)

    @classmethod
    def _match_style(cls, atr_pct):
        if atr_pct <= cls.defense.max_atr:
            return cls.defense
        if atr_pct <= cls.neutral.max_atr:
            return cls.neutral
        return cls.offense

    @classmethod
    def _is_vol_surge(cls, mkt):
        adv20 = mkt.runCtx.adv20
        est_vol = mkt.dayBar.obv.est_vol
        return adv20 > 0 and (est_vol / adv20) >= cls.vol_surge_ratio


class DynGridRule:
    # ========== 【波动率策略：防御/稳健/波段/弹性/狂暴】 ==========
    # max_atr波幅上限阈值、cell单格间隔、cash单格金额、coef波动系数、slope趋势追踪斜率
    calm = Nspace(max_atr=0.012, cell=0.0100, cash=1000.0, coef=0.12, slope=0.16)
    mild = Nspace(max_atr=0.018, cell=0.0125, cash=1000.0, coef=0.18, slope=0.24)
    wave = Nspace(max_atr=0.026, cell=0.0150, cash=1000.0, coef=0.22, slope=0.32)
    fast = Nspace(max_atr=0.035, cell=0.0175, cash=1000.0, coef=0.26, slope=0.40)
    fury = Nspace(max_atr=0.300, cell=0.0225, cash=1000.0, coef=0.30, slope=0.48)

    # ========== 【通用控制参数】 ==========
    max_grids = 5  # 单次触发最大累加格数上限
    max_buf_ratio = 0.60  # 起步波动缓冲上限比例

    @classmethod
    def calc(cls, mkt: Market) -> float:
        """计算网格交易金额"""
        box = mkt.netBox
        atr = mkt.dayBar.atr.val
        sma10 = mkt.dayBar.sma[10]
        if not box or not sma10:
            return 0.0
        cfg = cls._match_style(atr / sma10)
        grid_step = box.base * cfg.cell
        upper_line = box.base + grid_step
        lower_line = box.base - grid_step
        base_buffer = min(cfg.coef * atr, cls.max_buf_ratio * grid_step)

        # 向上突破后回落卖出
        if box.cur > box.base and box.high >= upper_line:
            up_band = base_buffer + cfg.slope * (box.high - upper_line)
            up_band = min(up_band, grid_step)
            if box.base + base_buffer <= box.cur <= box.high - up_band:
                grids = int((box.cur - box.base) / grid_step)
                grids = min(max(grids, 1), cls.max_grids)
                return -grids * cfg.cash

        # 向下突破后反弹买入
        if box.cur < box.base and box.low <= lower_line:
            dn_band = base_buffer + cfg.slope * (lower_line - box.low)
            dn_band = min(dn_band, grid_step)
            if box.base - base_buffer >= box.cur >= box.low + dn_band:
                grids = int((box.base - box.cur) / grid_step)
                grids = min(max(grids, 1), cls.max_grids)
                return grids * cfg.cash

        return 0.0

    @classmethod
    def _match_style(cls, atr_pct: float):
        if atr_pct <= cls.calm.max_atr:
            return cls.calm
        if atr_pct <= cls.mild.max_atr:
            return cls.mild
        if atr_pct <= cls.wave.max_atr:
            return cls.wave
        if atr_pct <= cls.fast.max_atr:
            return cls.fast
        return cls.fury


# endregion
# region ======    调度引擎    ======
class Solver:
    @classmethod
    def init(cls, mkt: Market):
        bars = []
        for bar in mkt.dayBus:
            bars.append(bar)
            cls.calc_day(bars)
        ctx = mkt.runCtx
        ctx.adv20 = sum(bar.raw.vol for bar in bars[-20:]) / min(len(bars), 20)

    @classmethod
    def calc(cls, mkt: Market):
        """计算指标"""
        cls.calc_min(mkt)
        bar = mkt.minBus[-1]
        if bar.raw.datetime.minute % 15 == 0:
            bars = [*mkt.dayBus, mkt.dayBar]
            cls.calc_today(bars, mkt.runCtx)

    @staticmethod
    def calc_min(mkt: Market):
        bars = mkt.minBus
        IndATR.calc(bars, 14)
        IndVWAP.calc(bars, mkt.runCtx)
        IndKMA.calc(bars)
        IndMACD.calc(bars, 12, 26, 9)
        IndOBV.calc(bars, 20)

    @staticmethod
    def calc_day(bars: list):
        IndATR.calc(bars, 14)
        IndKMA.calc(bars)
        IndSMA.calc(bars, [10, 20, 30, 60])
        IndMACD.calc(bars, 12, 26, 9)

    @staticmethod
    def calc_today(bars: list, ctx: RunCtx):
        IndATR.calc(bars, 14)
        IndKMA.calc(bars)
        IndSMA.calc(bars, [10, 20, 30, 60])
        IndOBV.calc_today(bars, ctx, 20)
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
        OptLog(f"[{mkt.symbol:<9}]", f"status: {cur_state} -> {new_state}")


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
            lg = OptLog()
            lg.add(f"[{act.code:<9}]")
            lg.add(f"mode={act.mode.name:<6}")
            lg.add(f"value={act.value:>8.1f}")
            lg.add(act.remark)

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
# region ======    运行数据    ======
class Env:
    markets: dict[str, Market] = {}  # 股票行情
    in_ptrade: bool = False  # 是否ptrade环境

    @classmethod
    def clear(cls):
        cls.markets.clear()


class Var:
    base_funds = 20000.0  # 基础资金


class RunCtx:
    __slots__ = ('state', 'adv20', 'settle')

    def __init__(self):
        self.state: State = State.IDLE_INIT  # 当前趋势状态
        self.adv20: float = 0.0  # 最近20日交易量日均值
        self.settle: str = 'T+1'  # 交收制度：T+1，T+0


class Market:
    def __init__(self, symbol: str):
        self.symbol: str = symbol  # 股票代码
        self.dayBus: list[ModBar] = []  # 日线数据
        self.minBus: list[ModBar] = []  # 分钟数据
        self.dayBar: ModBar | None = None  # 当前日K
        self.netBox: ModNet | None = None  # 网格区间
        self.curPos: ModPos | None = None  # 当前持仓
        self.runCtx: RunCtx | None = None  # 上下文数据

    def init(self, bars):
        self.runCtx = RunCtx()
        self.dayBus = [ModBar(bar) for bar in bars]
        return self

    def push(self, pos, bar):
        self.minBus.append(ModBar(bar))
        if self.dayBar is None:
            self.dayBar = ModBar(bar)
            self.curPos = ModPos(pos)
        else:
            self.dayBar.raw.agg(bar)
            self.curPos.update(pos)

    def push_tick(self, tick: dict):
        if not tick:
            return
        tip = ModTip(tick)
        if tip.trade_status != 'TRADE' or tip.price <= 0.0:
            return
        if self.netBox is None:
            base_price = JsonStore.get(self.symbol, 'base_price', tip.open)
            self.netBox = ModNet(base_price)
        self.netBox.update(tip.price)

    def mark_grid(self, price):
        self.netBox = ModNet(price)
        JsonStore.set(self.symbol, 'base_price', price)


# endregion
# region ======    平台入口    ======
def initialize(context):
    """启动时执行一次"""
    run_interval(context, handle_tick, seconds=3)
    pass


def before_trading_start(context, data):
    """每天交易开始之前执行一次"""
    positions = context.portfolio.positions
    all_codes = list(positions.keys())
    Env.symbols.extend(all_codes)
    set_universe(Env.symbols)
    Env.in_ptrade = callable(globals().get("set_universe"))

    day_history = get_history(250, frequency='1d', security_list=all_codes, fq='dypre')
    for code in all_codes:
        market = Market(code)
        Env.markets[code] = market
        day_data = day_history.query(f'code in ["{code}"]')
        day_bars = [Nspace(datetime=idx, **row.to_dict()) for idx, row in day_data.iterrows()]
        market.init(day_bars)
        Solver.init(market)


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
    snapshot = get_snapshot(Env.symbols)
    if not snapshot:
        return
    for symbol, market in Env.markets.items():
        tick = snapshot.get(symbol)
        market.push_tick(tick)


def after_trading_end(context, data):
    """每天交易结束之后执行一次"""
    Env.clear()
    pass

# endregion
