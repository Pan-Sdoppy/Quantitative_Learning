# 涨停板专项研究（Limit-Up Board）

## 策略逻辑

- **训练样本**：只训练主板涨停板股票（当日涨幅 >= 9.5%）
- **预测目标**：二分类概率——次日盘中最高价高于当日收盘价（次日有溢价）的概率
- **预测范围**：只预测当天涨停板股票
- **输出**：按次日溢价概率从高到低排序
- **最新交易日因子**：因子缓存可能滞后，predict.py 会全市场重算因子（含最新交易日），口径与训练对齐
- **涨停专属因子**：连板数、近 N 日涨停次数、60 日高点距离等均在含非涨停日的完整逐日历史上构造，断板日触发连板重置，滚动窗口按自然交易日而非涨停事件

## 目录结构

```
limit_up/
├── core/
│   ├── __init__.py
│   ├── utils.py          # 路径配置（复用主板 data/raw/）
│   ├── data_loader.py   # 数据加载（复用主板 factor_data.parquet）
│   ├── model.py         # LightGBM 模型训练
│   ├── backtest_engine.py  # 回测引擎（待实现）
│   └── factors.py       # 因子计算（复用主板因子）
├── models/              # 模型文件
├── results/             # 预测结果
├── logs/                # 日志
├── train.py             # 训练入口
├── predict.py           # 预测入口
└── backtest.py           # 回测入口（待实现）
```

## 数据来源

- 复用主板 `data/raw/` 日线数据（只读）
- 复用主板 `data/processed/factor_data.parquet` 因子缓存（只读）

## 使用方法

```bash
# 训练
python limit_up/train.py

# 预测当天涨停板
python limit_up/predict.py
```
