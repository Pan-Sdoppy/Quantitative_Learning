"""涨停板专项因子计算"""
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def add_limit_up_features(df):
    """添加涨停板专属因子

    必须传入每只股票完整的逐日历史（含非涨停日），不能预先只筛涨停行：
    连板重置、自然日窗口计数、60 日高点等都依赖非涨停日的存在。
    调用方在本函数执行后再按 pct_chg>=9.5 筛选涨停样本。

    Args:
        df: 全市场逐日数据（含 date, code, pct_chg, close, high, low 等）

    Returns:
        DataFrame: 添加了专属因子的数据（行数不变）
    """
    df = df.sort_values(['code', 'date']).copy()

    # 1. 涨停标记 + 连板数（非涨停日为 0，分组切换时连板自动重置）
    df['is_limit_up'] = (df['pct_chg'] >= 9.5).astype(int)
    df['consecutive_limit_up'] = df.groupby('code')['is_limit_up'].transform(
        lambda x: x * (x.groupby((x != x.shift()).cumsum()).cumcount() + 1)
    )

    # 2. 当日振幅（(high - low) / close * 100）
    df['intraday_amplitude'] = (df['high'] - df['low']) / df['close'] * 100

    # 3. 距 60 日高点距离（按自然交易日滚动，不是涨停事件）
    df['high_60d'] = df.groupby('code')['high'].rolling(60).max().reset_index(0, drop=True)
    df['dist_from_60d_high'] = (df['close'] - df['high_60d']) / df['high_60d'] * 100

    # 4. 近 N 个自然交易日内的涨停次数（含当日）
    for window in [5, 10, 20]:
        df[f'limit_up_count_{window}d'] = df.groupby('code')['is_limit_up'].transform(
            lambda x: x.rolling(window, min_periods=1).sum()
        )

    # 5. 首板 vs 连板
    df['is_first_limit_up'] = (df['consecutive_limit_up'] == 1).astype(int)
    df['is_multi_limit_up'] = (df['consecutive_limit_up'] >= 2).astype(int)

    # 6. 当日换手率
    if 'turnover_ma5' in df.columns:
        df['turnover_ratio'] = df['turnover_ma5']

    # 7. 市值因子
    if 'mv_log_yi' in df.columns:
        df['mv_factor'] = df['mv_log_yi']

    # 8. 本轮涨停内的位置（首板=0，第二个涨停=1，依此类推；断板后重新从 0 开始）
    df['days_since_last_limit_up'] = df.groupby('code')['is_limit_up'].transform(
        lambda x: x.groupby((x != x.shift()).cumsum()).cumcount()
    )

    # 9. 当日资金流入强度
    if 'mf_intraday' in df.columns:
        df['mf_strength'] = df['mf_intraday']

    logger.info("已添加涨停板专属因子（全历史口径，含非涨停日）")
    return df


def get_limit_up_feature_cols(df):
    """获取涨停板专属因子列名"""
    limit_up_features = [
        'consecutive_limit_up',
        'intraday_amplitude',
        'dist_from_60d_high',
        'limit_up_count_5d',
        'limit_up_count_10d',
        'limit_up_count_20d',
        'is_first_limit_up',
        'is_multi_limit_up',
        'turnover_ratio',
        'days_since_last_limit_up',
        'mf_strength',
    ]
    return [c for c in limit_up_features if c in df.columns]
