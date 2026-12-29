"""A股交易成本模型。

包含三块：
- 佣金：买卖双边，按成交金额比例收取，且有最低 5 元（``min_commission``）
- 印花税：仅卖出单边收取（2023-08-28 起 0.05%）
- 过户费：买卖双边（沪深统一 0.001%，即 0.00001）
- 滑点：按比例作用于成交价（买入抬价、卖出压价）

所有费用都按「实际成交金额」计算，而不是按全仓资金比例估算——这点和
旧版 ``commission_rate + slippage`` 的向量化扣费不同，半仓时不会多扣。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CostModel:
    """A股实盘成本参数。

    Parameters
    ----------
    commission_rate : float
        佣金费率（双边），默认万三 0.0003
    min_commission : float
        单笔最低佣金，默认 5 元；设为 0 可关闭（用于对比）
    stamp_duty : float
        印花税率（仅卖出），默认 0.0005（万五）
    transfer_fee : float
        过户费率（双边），默认 0.00001（十万分之一）
    slippage : float
        滑点比例，默认 0；如 0.001 表示千一
    """

    commission_rate: float = 0.0003
    min_commission: float = 5.0
    stamp_duty: float = 0.0005
    transfer_fee: float = 0.00001
    slippage: float = 0.0

    # ---- 价格 ----
    def buy_price(self, raw_price: float) -> float:
        """买单实际成交价（含滑点，向上抬价）"""
        return float(raw_price) * (1.0 + self.slippage)

    def sell_price(self, raw_price: float) -> float:
        """卖单实际成交价（含滑点，向下压价）"""
        return float(raw_price) * (1.0 - self.slippage)

    # ---- 费用 ----
    def commission(self, amount: float) -> float:
        amount = max(0.0, float(amount))
        if amount <= 0:
            return 0.0
        return max(amount * self.commission_rate, self.min_commission)

    def buy_fee(self, amount: float) -> float:
        """买入费用 = 佣金（含最低）+ 过户费，无印花税"""
        amount = max(0.0, float(amount))
        return self.commission(amount) + amount * self.transfer_fee

    def sell_fee(self, amount: float) -> float:
        """卖出费用 = 佣金（含最低）+ 印花税 + 过户费"""
        amount = max(0.0, float(amount))
        return self.commission(amount) + amount * self.stamp_duty + amount * self.transfer_fee

    # ---- 便捷 ----
    def effective_buy_rate(self, amount: float) -> float:
        """买入综合费率（费用/成交金额）"""
        return self.buy_fee(amount) / amount if amount > 0 else 0.0

    def effective_sell_rate(self, amount: float) -> float:
        """卖出综合费率（费用/成交金额）"""
        return self.sell_fee(amount) / amount if amount > 0 else 0.0

    def max_affordable_shares(self, cash: float, price: float, lot_size: int = 100) -> int:
        """现金约束下最多能买多少股（整手）。

        先按「价格 × (1 + 佣金率 + 过户费率)」粗估，再因为最低 5 元佣金的存在
        做一次精确校验并逐手回退，保证 ``股数*价格 + 买入费用 <= cash``。
        """
        if price <= 0 or cash <= 0 or lot_size <= 0:
            return 0
        est_rate = self.commission_rate + self.transfer_fee
        shares = int(cash / (price * (1.0 + est_rate)) // lot_size) * lot_size
        while shares > 0:
            amount = shares * price
            if amount + self.buy_fee(amount) <= cash + 1e-9:
                return shares
            shares -= lot_size
        return 0
