"""涨停板专项 - 预测入口（二分类：预测当天涨停板股票次日盘中是否有溢价）"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logging
import joblib

from core.data_loader import load_latest_factor_data
from core.utils import MODEL_DIR, LIMIT_UP_PCT

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 60)
    logger.info("涨停板专项预测开始")
    logger.info("=" * 60)

    # 1. 加载模型（LGBMClassifier 二分类，标签=次日最高价高于今日收盘）
    model_path = MODEL_DIR / "limit_up_lgb.pkl"
    if not model_path.exists():
        logger.error(f"模型不存在: {model_path}，请先运行 train.py")
        return
    bundle = joblib.load(model_path)
    model = bundle['model']
    feature_cols = bundle['feature_cols']
    logger.info(f"模型已加载: {model_path}，特征 {len(feature_cols)} 个")

    # 2. 全市场重算因子（含最新交易日，口径与训练对齐）
    df = load_latest_factor_data()

    # 3. 取最新交易日的涨停板样本
    latest_date = df['date'].max()
    today_df = df[(df['date'] == latest_date) & (df['pct_chg'] >= LIMIT_UP_PCT)].copy()
    logger.info(f"最新交易日: {latest_date.date()}，涨停板 {len(today_df)} 只")

    if len(today_df) == 0:
        logger.info("今日无涨停板股票，无需预测")
        return

    # 4. 预测：直接用 LGBMClassifier 输出正类概率（次日 high > 今日 close）
    missing = [c for c in feature_cols if c not in today_df.columns]
    if missing:
        logger.error(f"因子缺失，无法预测: {missing}")
        return
    today_df['pred_premium_prob'] = model.predict_proba(today_df[feature_cols])[:, 1]

    # 5. 按预测概率排序
    today_df = today_df.sort_values('pred_premium_prob', ascending=False).reset_index(drop=True)

    # 6. 输出结果
    print("\n" + "=" * 80)
    print(f"涨停板次日盘中溢价概率预测 - {latest_date.date()}")
    print("=" * 80)
    print(f"{'排名':<4} {'股票代码':<8} {'收盘价':<8} {'当日涨幅':<10} {'次日溢价概率':<10}")
    print("-" * 80)
    for i, row in today_df.iterrows():
        print(f"{i+1:<4} {row['code']:<8} {row['close']:<8.2f} "
              f"{row['pct_chg']:<8.2f}% {row['pred_premium_prob']:<10.2%}")


if __name__ == "__main__":
    main()
