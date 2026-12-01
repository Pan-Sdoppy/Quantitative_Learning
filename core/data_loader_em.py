# -*- coding: utf-8 -*-
"""东财日线增量（baostock 被拉黑时的备用通道）

用途：baostock 登录失败（10001011 黑名单 / 10002007 网络错误）时，用东财
`push2his` 日线把本地 raw parquet 补到最新交易日。字段完全对齐本地 schema：
  date, open, high, low, close, volume(股), amount(元), turnover(%), pct_chg(%)

三重防污染校验（每次并入前必跑）：
  1. 复权基准对齐：东财与 baostock 的前复权因子口径不同，不能直接拒收——
     本地末日两边一致 → 新增行直接并入（窗口内若有比值阶跃，说明本地历史缺
     一次除权前复权，按阶跃前的比值缩放回去）；
     本地末日只差常数因子（近 5 日比值平稳）→ 新增行按该比值缩放后并入；
     比值来回跳 → 判污染，拒收并留清单（下次自动重试）
  2. 衔接日跳变：新bar首日 vs 本地末日 涨跌幅 |>22%| 且非次新 → 判污染丢弃
  3. 成交量口径：东财为"手"，统一 ×100 转"股"，与本地一致

用法：
  python -m core.data_loader_em            # 补到最新交易日（全市场）
  python -m core.data_loader_em --codes 600000,000001
  python -m core.data_loader_em --dry-run
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
META_PATH = RAW_DIR / "_meta.json"
LIST_PATH = RAW_DIR / "_stock_list.csv"
COLS = ["date", "open", "high", "low", "close", "volume", "amount", "turnover", "pct_chg"]
URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
HEAD = {"User-Agent": "Mozilla/5.0"}
LOCK = threading.Lock()

_diag = {"updated": 0, "no_new": 0, "mismatch": 0, "failed": 0, "rows": 0}
_bad = []
_pending = []          # 复权基准确实对不上、系统自动修不了的票（一般为空）
_healed = []           # 自动对齐复权基准/补回前复权调整的票
PENDING_PATH = ROOT / "logs" / "em_update_pending.json"


def _secid(code: str) -> str:
    return f"1.{code}" if code.startswith(("6", "9")) else f"0.{code}"


def fetch(code: str, beg: str, end: str = "20991231") -> pd.DataFrame:
    p = {"secid": _secid(code), "fields1": "f1,f2,f3,f4,f5,f6",
         "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
         "klt": "101", "fqt": "1", "beg": beg, "end": end}
    r = requests.get(URL, params=p, timeout=20, headers=HEAD)
    d = (r.json() or {}).get("data") or {}
    kl = d.get("klines") or []
    if not kl:
        return pd.DataFrame(columns=COLS)
    rows = [x.split(",") for x in kl]
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low",
                                     "volume", "amount", "amp", "pct_chg", "chg", "turnover"])
    for c in ("open", "high", "low", "close", "volume", "amount", "turnover", "pct_chg"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] = df["volume"] * 100  # 手 → 股
    df["date"] = pd.to_datetime(df["date"])
    return df[COLS]


def _merge_basis(code: str, loc: pd.DataFrame, em: pd.DataFrame):
    """把东财序列对齐到本地前复权基准，返回 (可并入的新增行, 修复说明)。

    三种情形（都不需要人工重拉）：
      A. 拼接点（本地末日）两边基准一致：新增行直接用；若窗口内比值出现阶跃，
         说明本地历史在上次除权日没有做前复权（baostock 因子滞后），把阶跃之前
         的历史按缺口前的比值缩放回去，假跌/假涨当日就消失。
      B. 拼接点基准差一个常数（东财累计复权因子口径差）：比值在窗口内平稳，
         把新增行按该比值缩放后并入，序列天然连续。
      C. 比值飘忽不定：真污染，返回 None，进待重拉清单。
    """
    ov = loc.merge(em, on="date", suffixes=("_l", "_e")).sort_values("date")
    ov = ov[ov["close_e"] > 0]
    if ov.empty:
        return None, ""
    ov["r"] = ov["close_l"] / ov["close_e"]
    tail = ov.tail(20).reset_index(drop=True)
    last = loc["date"].max()
    k = float(tail["r"].tail(3).median())  # 本地末日附近的基准比（取近3日中位，防单日脏点）

    if abs(k - 1) <= 0.003:
        new = em[em["date"] > last].copy()
        note = ""
        r = tail["r"]
        step = (r.shift(1) - r).abs()
        hit = step[step > 0.005]
        if len(hit):
            j = int(hit.index[-1])
            pre = float(r.iloc[max(0, j - 5):j].median())
            if abs(pre - 1) > 0.003:
                bd = tail["date"].iloc[j]
                m = loc["date"] < bd
                for c in ("open", "high", "low", "close"):
                    loc.loc[m, c] = loc.loc[m, c] / pre
                loc["pct_chg"] = loc["close"].pct_change() * 100
                note = f"修复除权缺口({bd.date()} 之前×{1/pre:.4f})"
        return new, note

    # 近5日比值平稳（历史段允许缓慢漂移）→ 纯缩放；整体塌陷/来回跳才判污染
    if (tail["r"].tail(5).max() - tail["r"].tail(5).min()) <= 0.004:
        new = em[em["date"] > last].copy()
        for c in ("open", "high", "low", "close"):
            new[c] = new[c] * k
        return new, f"基准缩放×{k:.4f}"

    return None, ""


def update_one(code: str, dry: bool, meta: dict) -> str:
    f = RAW_DIR / f"{code}.parquet"
    if not f.exists():
        return "failed"
    loc = pd.read_parquet(f)
    loc["date"] = pd.to_datetime(loc["date"])
    last = loc["date"].max()
    beg = (last - pd.Timedelta(days=120)).strftime("%Y%m%d")

    try:
        em = fetch(code, beg)
    except Exception as e:
        with LOCK:
            _diag["failed"] += 1
            _bad.append((code, f"fetch {e}"))
        return "failed"
    if em.empty:
        with LOCK:
            _diag["no_new"] += 1
        return "no_new"

    # 校验1：重叠日对账 + 复权基准对齐（能自己修的自己修，修不了才挂清单）
    new, note = _merge_basis(code, loc, em)
    if new is None:
        with LOCK:
            _diag["mismatch"] += 1
            _bad.append((code, "复权基准无法对齐，拒绝并入"))
            _pending.append({"code": code, "reason": "复权基准无法对齐",
                             "local_last": str(last.date())})
        return "mismatch"

    if new.empty:
        with LOCK:
            _diag["no_new"] += 1
        return "no_new"

    # 校验2：衔接日跳变（次新上市不足 20 个交易日豁免）
    if len(loc) >= 20:
        jump = new["close"].iloc[0] / loc["close"].iloc[-1] - 1
        if abs(jump) > 0.22:
            with LOCK:
                _diag["mismatch"] += 1
                _bad.append((code, f"衔接日跳变 {jump:+.2%}"))
                _pending.append({"code": code, "reason": f"衔接日跳变 {jump:+.2%}",
                                 "local_last": str(last.date())})
            return "mismatch"

    if dry:
        with LOCK:
            _diag["updated"] += 1
            _diag["rows"] += len(new)
        return "updated"

    # 东财 pct_chg 是相对它自己上一根算的，衔接首行要和本地前收对齐，
    # 否则两套复权基准差一点就会在衔接日留下 0.1~0.3pp 的假涨跌
    new = new.copy()
    new.loc[new.index[0], "pct_chg"] = (new["close"].iloc[0] / loc["close"].iloc[-1] - 1) * 100

    out = pd.concat([loc, new[COLS]], ignore_index=True).drop_duplicates("date").sort_values("date")
    out.to_parquet(f, index=False)
    meta[code] = out["date"].max().strftime("%Y-%m-%d")
    with LOCK:
        _diag["updated"] += 1
        _diag["rows"] += len(new)
        if note:
            _healed.append((code, note))
    return "updated"


def update_all_em(dry: bool = False, codes=None, workers: int = 6) -> dict:
    _pending.clear()
    _healed.clear()
    _bad.clear()
    for _k in _diag:
        _diag[_k] = 0
    lst = pd.read_csv(LIST_PATH)
    lst["code"] = lst["code"].astype(int).astype(str).str.zfill(6)
    todo = list(lst["code"]) if codes is None else list(codes)
    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}

    print(f"东财通道：{len(todo)} 只，并发 {workers}，dry_run={dry}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(update_one, c, dry, meta): c for c in todo}
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                fu.result()
            except Exception as e:
                with LOCK:
                    _diag["failed"] += 1
                    _bad.append((futs[fu], str(e)))
            if k % 200 == 0:
                print(f"  {k}/{len(todo)} updated={_diag['updated']} no_new={_diag['no_new']} "
                      f"mismatch={_diag['mismatch']} failed={_diag['failed']}", flush=True)

    if not dry and _diag["updated"]:
        META_PATH.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(_diag, ensure_ascii=False))
    if _bad:
        print("异常样本（前 20）:")
        for c, r in _bad[:20]:
            print("  ", c, r)
        (ROOT / "logs" / "em_update_bad.json").write_text(
            json.dumps(_bad, ensure_ascii=False, indent=2), encoding="utf-8")

    # 自动对齐成功的不再进清单；真修不了的才留档（系统下次自动重试，无需人工执行）
    if _healed and not dry:
        print(f"自动对齐复权基准 {len(_healed)} 只：")
        for c, n in _healed[:20]:
            print(f"   {c} {n}")
    if _pending and not dry:
        PENDING_PATH.parent.mkdir(parents=True, exist_ok=True)
        PENDING_PATH.write_text(json.dumps(_pending, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n" + "!" * 78)
        print(f"!! 有 {len(_pending)} 只复权基准无法自动对齐，本次未并入（数据停在上一个交易日）")
        for p in _pending:
            print(f"!!   {p['code']}  本地末日 {p['local_last']}  {p['reason']}")
        print("!! 无需手工处理：下次更新会自动重试，baostock 恢复后也会自动全量重拉")
        print("!" * 78 + "\n")
    elif not dry and PENDING_PATH.exists() and not _pending:
        PENDING_PATH.unlink()
    return _diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    codes = [c.strip().zfill(6) for c in a.codes.split(",")] if a.codes else None
    update_all_em(dry=a.dry_run, codes=codes, workers=a.workers)


if __name__ == "__main__":
    sys.exit(main())
