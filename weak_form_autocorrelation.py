"""Write one Excel report on weekly autocorrelation and random walks in the local cache."""

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy.stats import chi2, f, false_discovery_control, pearsonr

from weak_form_efficiency import (
    BOARDS, INPUT_DIR, MARKETS, NO_BOARD, NO_PRICE, RESULT_HEADERS, RIGHT, analyze,
    is_right, load_cache, longest_weekly_run, trading_sessions, trading_weeks, write_sheet,
)


LAGS = (1, 2, 3, 4)
HAC_BANDWIDTH = 4
MIN_RETURNS = 104
ALPHA = 0.05
INDEX_NAME = "شاخص کل بورس تهران (TEDPIX)"
RHO_COLUMNS = [f"rho_{lag}w" for lag in LAGS]
SUPPLEMENT_ORDERS = ((4, 52), (1, 20))
WEEKLY = "هفتگی"
DAILY = "روزانه در پنجرهٔ پنج‌ساله"
HISTORICAL = "روزانه با سابقهٔ قدیمی‌تر"
SUPPLEMENT_TYPES = (WEEKLY, DAILY, HISTORICAL)


def return_statistics(returns):
    """Pearson correlations and HAC Wald tests of AR(1) and AR(4)."""
    result = {"n_returns": len(returns)}
    for lag in LAGS:
        later, earlier = returns[lag:], returns[:-lag]
        if len(later) >= 3 and np.ptp(later) > 0 and np.ptp(earlier) > 0:
            result[f"rho_{lag}w"] = pearsonr(later, earlier).statistic
    if len(returns) >= MIN_RETURNS:
        result["p_lag1_hac"] = ar_wald_p(returns, 1)
        result["p_joint_hac"] = ar_wald_p(returns, max(LAGS))
    return result


def ar_wald_p(returns, order):
    return ar_test(returns, order, order + 2)[0]


def ar_test(returns, order, minimum, *, small_sample=False):
    if len(returns) <= order:
        return np.nan, np.array([], dtype=int)
    windows = np.lib.stride_tricks.sliding_window_view(returns, order + 1)
    valid = np.flatnonzero(np.isfinite(windows).all(axis=1))
    if len(valid) < minimum:
        return np.nan, valid + order
    observed = windows[valid]
    y = observed[:, -1]
    x = np.column_stack((np.ones(len(y)), observed[:, -2::-1]))
    if np.ptp(y) <= np.finfo(float).eps:
        return np.nan, valid + order
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < x.shape[1]:
        return np.nan, valid + order
    # Zero scores on the original grid omit missing rows without shortening HAC lags.
    scores = np.zeros((len(windows), x.shape[1]))
    scores[valid] = x * (y - x @ coef)[:, None]
    meat = scores.T @ scores
    for lag in range(1, HAC_BANDWIDTH + 1):
        cross = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (HAC_BANDWIDTH + 1)) * (cross + cross.T)
    bread = np.linalg.inv(x.T @ x)
    cov = (bread @ meat @ bread) * (len(y) / (len(y) - x.shape[1]))
    cov = cov[1:, 1:]
    if np.linalg.matrix_rank(cov) < order:
        return np.nan, valid + order
    wald = coef[1:] @ np.linalg.solve(cov, coef[1:])
    if small_sample:
        p_value = f.sf(wald / order, order, len(y) - x.shape[1])
    else:
        p_value = chi2.sf(wald, df=order)
    return p_value, valid + order


def holm(pvalues):
    valid = pvalues.dropna().sort_values()
    scaled = valid.to_numpy() * np.arange(len(valid), 0, -1)
    adjusted = pd.Series(np.maximum.accumulate(scaled).clip(0, 1), index=valid.index)
    return adjusted.reindex(pvalues.index)


def weekly_equities(universe, histories, weeks):
    market_names = MARKETS[:-1]
    sums = pd.DataFrame(0.0, index=weeks, columns=market_names)
    counts = pd.DataFrame(0, index=weeks, columns=market_names)
    first_day = weeks[0] - pd.Timedelta(days=6)
    rows = []
    for row in universe.to_dict("records"):
        symbol = row["symbol"]
        history = histories.get(symbol)
        row.update({"market": MARKETS[-1], "board": "", "n_returns": 0})
        if history is None or history.empty:
            rows.append(row)
            continue
        board = history["board"].iat[-1]
        row.update({"board": board, "market": BOARDS.get(board, MARKETS[-1])})
        if board in BOARDS:
            changes = history["board"].ne(history["board"].shift())
            current_start = history.index[changes][-1]
            run, _ = longest_weekly_run(history.loc[max(current_start, first_day):weeks[-1], "price"], weeks)
            row.update(return_statistics(np.diff(np.log(run.to_numpy()))))
            if len(run):
                row.update({"sample_start": run.index[0].date(), "sample_end": run.index[-1].date()})
        rows.append(row)

        # Assign the return to the contemporaneous board at both endpoints.
        trades = history.loc[first_day:weeks[-1]].dropna(subset=["price"])
        ends = trades.resample("W-WED").last().reindex(weeks)
        same_board = ends["board"].eq(ends["board"].shift()).fillna(False)
        returns = ends["price"].pct_change(fill_method=None).where(same_board)
        groups = ends["board"].map(BOARDS)
        for market in market_names:
            market_returns = returns.where(groups.eq(market))
            sums[market] += market_returns.fillna(0)
            counts[market] += market_returns.notna().astype(int)
    weekly_returns = sums.div(counts.where(counts.gt(0)))
    return pd.DataFrame(rows), weekly_returns, counts


def index_weekly(path, weeks):
    if not path.is_file():
        return None
    frame = pd.read_csv(path, parse_dates=["Date"])
    prices = pd.to_numeric(frame.set_index("Date")["Adj Close"], errors="coerce").sort_index()
    return prices.where(prices.gt(0)).resample("W-WED").last().reindex(weeks).pct_change(fill_method=None)


def market_statistics(weekly, counts):
    rows = []
    for market, simple_returns in weekly.items():
        # Do not bridge a missing market return in an otherwise observed week.
        runs = simple_returns.notna().ne(simple_returns.notna().shift()).cumsum()
        groups = list(simple_returns.dropna().groupby(runs))
        if not groups:
            continue
        _, sample = max(groups, key=lambda group: (len(group[1]), group[0]))
        row = {"market": market, "first_return": sample.index[0].date(), "last_return": sample.index[-1].date()}
        if market in counts:
            coverage = counts.loc[sample.index, market]
            row.update({"min_stocks": int(coverage.min()), "median_stocks": float(coverage.median())})
        row.update(return_statistics(np.log1p(sample.to_numpy())))
        rows.append(row)
    if not rows:
        raise ValueError("No consecutive weekly market returns found")
    result = pd.DataFrame(rows)
    for column in ("p_lag1_hac", "p_joint_hac"):
        if column not in result:
            result[column] = np.nan
        result[f"{column}_holm"] = holm(result[column])
    return result


SUPPLEMENT_COLUMNS = ["primary_gap", "weeks_with_price", "week_span", "extra_method", "extra_order",
                      "extra_rows", "extra_rho", "extra_start", "extra_end", "extra_p", "extra_p_by",
                      "available_daily_pairs", "board_prices", "price_changes", "extra_status"]


def session_returns(prices, sessions):
    if prices.empty:
        return pd.Series(dtype=float, index=sessions[:0])
    grid = sessions[(sessions >= prices.index[0]) & (sessions <= prices.index[-1])]
    return np.log(prices.reindex(grid)).diff()


def supplemental_test(row, history, weeks, sessions):
    gap = row["decision"]
    if gap == NO_PRICE or history is None or history.empty:
        return {"primary_gap": NO_PRICE, "extra_status": "قیمت معتبر در کش موجود نیست"}
    changes = history["board"].ne(history["board"].shift())
    latest_start = history.index[changes][-1]
    prices = history.loc[latest_start:weeks[-1], "price"].dropna()
    first_day = weeks[0] - pd.Timedelta(days=6)
    recent = prices.loc[first_day:]
    weekly_prices = recent.resample("W-WED").last().reindex(weeks)
    observed = np.flatnonzero(weekly_prices.notna().to_numpy())
    span = int(observed[-1] - observed[0] + 1) if len(observed) else 0
    if gap != NO_BOARD and row["n_returns"] < MIN_RETURNS:
        if not len(observed):
            gap = "بدون قیمت در پنجرهٔ پنج‌ساله"
        elif span < MIN_RETURNS + 1:
            gap = "بازهٔ معاملاتی کوتاه در آخرین تابلو"
        else:
            gap = "گسست بین هفته‌های دارای قیمت"
    result = {"primary_gap": gap, "weeks_with_price": len(observed), "week_span": span,
              "board_prices": len(prices), "price_changes": int(prices.diff().dropna().ne(0).sum())}
    weekly = np.log(weekly_prices).diff()
    daily = session_returns(recent, sessions)
    candidates = [(WEEKLY, weekly), (DAILY, daily)]
    if not prices.empty and prices.index[0] < first_day:
        candidates.append((HISTORICAL, session_returns(prices, sessions)))
    daily_full = candidates[-1][1]
    result["available_daily_pairs"] = int((daily_full.notna() & daily_full.shift().notna()).sum())
    enough_rows = False
    for method, series in candidates:
        values = series.to_numpy()
        for order, minimum in SUPPLEMENT_ORDERS:
            p, positions = ar_test(values, order, minimum, small_sample=True)
            enough_rows |= len(positions) >= minimum
            if np.isfinite(p):
                rho = pearsonr(values[positions], values[positions - 1]).statistic
                return {**result, "extra_method": method, "extra_order": order, "extra_rows": len(positions),
                        "extra_rho": rho, "extra_start": series.index[positions[0]].date(),
                        "extra_end": series.index[positions[-1]].date(), "extra_p": p,
                        "extra_status": "آزمون تکمیلی انجام شد"}
    if not enough_rows:
        result["extra_status"] = "جفت بازده کافی در کش موجود نیست"
    elif prices.nunique() == 1:
        result["extra_status"] = "قیمت تعدیل‌شده در کش ثابت است"
    else:
        result["extra_status"] = "تغییر قیمت برای برآورد آزمون کافی نیست"
    return result


def supplement(symbols, histories, weeks, sessions):
    eligible = symbols["decision"].ne(RIGHT)
    missing_primary = symbols["p_fdr"].isna() | symbols["p_joint_hac_by"].isna()
    rows = []
    for row in symbols.loc[eligible & missing_primary].to_dict("records"):
        symbol = row["symbol"]
        rows.append({"symbol": symbol, **supplemental_test(row, histories.get(symbol), weeks, sessions)})
    extra = pd.DataFrame(rows).reindex(columns=["symbol", *SUPPLEMENT_COLUMNS])
    tested = extra["extra_p"].notna()
    if tested.any():
        extra.loc[tested, "extra_p_by"] = false_discovery_control(extra.loc[tested, "extra_p"], method="by")
        extra.loc[tested, "extra_status"] = "عدم رد در آزمون تکمیلی"
        extra.loc[extra["extra_p_by"].le(ALPHA), "extra_status"] = "رد فرض صفر در آزمون تکمیلی"
    return symbols.merge(extra, on="symbol", how="left", validate="one_to_one")


HEADERS = {
    **RESULT_HEADERS,
    **{f"rho_{lag}w": f"همبستگی وقفهٔ {lag} هفته" for lag in LAGS},
    "decision": "وضعیت آزمون گشت تصادفی",
    "p_joint_hac_by": "مقدار p اصلاح‌شدهٔ خودهمبستگی",
    "p_fdr": "مقدار p اصلاح‌شدهٔ گشت تصادفی، حداقل ۱۰۴ بازده",
    "p_vr_52": "مقدار p اصلاح‌شدهٔ گشت تصادفی، حداقل ۵۲ بازده",
    "primary_gap": "علت پوشش ندادن آزمون اصلی", "weeks_with_price": "هفته‌های دارای قیمت معتبر",
    "week_span": "هفته‌های معاملاتی بین نخستین و آخرین قیمت", "extra_method": "تناوب و دورهٔ آزمون تکمیلی",
    "extra_order": "تعداد وقفه‌های آزمون تکمیلی", "extra_rows": "تعداد ردیف‌های آزمون تکمیلی",
    "extra_rho": "همبستگی وقفهٔ اول در آزمون تکمیلی", "extra_start": "شروع بازده‌های آزمون تکمیلی",
    "extra_end": "پایان بازده‌های آزمون تکمیلی", "extra_p_by": "مقدار p اصلاح‌شدهٔ آزمون تکمیلی",
    "available_daily_pairs": "جفت بازده روزانهٔ پیوسته در کش", "extra_status": "وضعیت آزمون تکمیلی",
    "board_prices": "تعداد قیمت معتبر در آخرین تابلو", "price_changes": "دفعات تغییر قیمت در آخرین تابلو",
}


def write_cover(sheet, markets, early, symbols, sensitivity, cache_name):
    sheet.sheet_view.rightToLeft = True
    sheet.sheet_view.showGridLines = False
    for column, width in enumerate((34, 15, 15, 15, 15, 20, 20, 22), start=1):
        sheet.column_dimensions[get_column_letter(column)].width = width

    def paragraph(row, text, *, height=33, title=False):
        sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=8)
        cell = sheet.cell(row, 1, text)
        cell.alignment = Alignment(horizontal="right", vertical="center", wrap_text=True, readingOrder=2)
        cell.font = Font(name="Arial", size=16 if title else 12, bold=title, color="FFFFFF" if title else "16324C")
        if title:
            cell.fill = PatternFill("solid", fgColor="234260")
        sheet.row_dimensions[row].height = height

    def table(start, headings, records, formats):
        sheet.row_dimensions[start].height = 34
        for column, heading in enumerate(headings, start=1):
            cell = sheet.cell(start, column, heading)
            cell.fill = PatternFill("solid", fgColor="234260")
            cell.font = Font(name="Arial", color="FFFFFF", bold=True)
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True, readingOrder=2)
        for row, record in enumerate(records, start=start + 1):
            sheet.row_dimensions[row].height = 28
            for column, (value, number_format) in enumerate(zip(record, formats), start=1):
                cell = sheet.cell(row, column, None if pd.isna(value) else value)
                cell.alignment = Alignment(horizontal="right" if column == 1 else "center", vertical="center")
                cell.font = Font(name="Arial", color="16324C")
                cell.number_format = number_format
                if row % 2 == 0:
                    cell.fill = PatternFill("solid", fgColor="EEF3F8")

    paragraph(1, "گزارش نهایی کارایی ضعیف بورس تهران و فرابورس", height=37, title=True)
    base = markets.iloc[0]
    paragraph(2, f"نمونهٔ اصلی بازار از {base.first_return} تا {base.last_return} میلادی | "
              f"{base.n_returns} بازده هفتگی | کش محلی {cache_name}")
    p_market = markets.set_index("market")["p_joint_hac_holm"]
    significant = p_market[p_market.le(ALPHA)].index.tolist()
    if significant:
        conclusion = "در نمونهٔ کامل، وابستگی خطی بازده هفتگی به بازده گذشته در این سری‌ها معنادار است و شواهدی علیه کارایی ضعیف به دست می‌دهد. "
        conclusion += "، ".join(significant)
    else:
        conclusion = "آزمون مشترک در نمونهٔ کامل شواهد کافی علیه کارایی ضعیف در افق‌های بررسی‌شده نداد."
    paragraph(3, conclusion, height=44)
    paragraph(4, "همبستگی بازده بازار با بازده هفته‌های قبل", title=True)
    market_table = markets[["market", *RHO_COLUMNS, "p_joint_hac_holm"]].copy()
    market_table["p_early"] = market_table["market"].map(early.set_index("market")["p_joint_hac_holm"])
    table(5, ("بازار یا شاخص", "وقفهٔ ۱ هفته", "وقفهٔ ۲ هفته", "وقفهٔ ۳ هفته", "وقفهٔ ۴ هفته",
              "مقدار p کل نمونه", "مقدار p زیرنمونه"),
          market_table.itertuples(index=False, name=None),
          ("General", "0.000", "0.000", "0.000", "0.000", "0.00E+00", "0.00E+00"))
    if not early.empty:
        earlier = early.loc[early["p_joint_hac_holm"].le(ALPHA), "market"]
        earlier_result = "رد فرض در " + " و ".join(earlier) if len(earlier) else "شواهد کافی برای رد فرض به دست نیامد."
        paragraph(10, f"زیرنمونه تا {early['last_return'].max()}، پیش از اولین وقفهٔ سراسری کش | {earlier_result}")
    paragraph(11, "همبستگی مثبت یعنی بازده بالاتر معمولاً با بازده بالاتر هفتهٔ بعد همراه بوده است. مقدار p مربوط به آزمون مشترک چهار وقفه با خطای نیوی–وست و اصلاح Holm است. آستانهٔ معناداری ۵٪ است.", height=43)
    paragraph(12, "تطبیق نتایج تک‌نمادها", title=True)
    known_equities = symbols["market"].isin(MARKETS[:-1]) & symbols["decision"].ne(RIGHT)
    stocks = symbols.loc[known_equities].assign(
        tested=lambda d: d["p_fdr"].notna() & d["p_joint_hac_by"].notna(),
        vr=lambda d: d["p_fdr"].le(ALPHA), ar=lambda d: d["p_joint_hac_by"].le(ALPHA),
        both=lambda d: d["vr"] & d["ar"],
    )
    stock_table = stocks.groupby("market").agg(listed=("symbol", "size"), tested=("tested", "sum"),
                                                 vr=("vr", "sum"), ar=("ar", "sum"), both=("both", "sum"))
    stock_table = stock_table.reindex(MARKETS[:-1], fill_value=0)
    known_sensitivity = sensitivity["market"].isin(MARKETS[:-1]) & sensitivity["decision"].ne(RIGHT)
    extra = sensitivity.loc[known_sensitivity].assign(
        tested_52=lambda d: d["p_fdr"].notna(), vr_52=lambda d: d["p_fdr"].le(ALPHA),
    ).groupby("market")[["tested_52", "vr_52"]].sum()
    stock_table = stock_table.join(extra).fillna(0).astype(int)
    stock_table.loc["جمع"] = stock_table.sum()
    table(13, ("بازار", "تعداد سهام", "آزمون‌شده در هر دو", "رد گشت تصادفی", "خودهمبستگی معنادار",
               "معنادار در هر دو", "آزمون گشت تصادفی با حداقل ۵۲ بازده", "رد گشت تصادفی با حداقل ۵۲ بازده"),
          stock_table.reset_index().itertuples(index=False, name=None), ("General", *(["0"] * 7)))
    sheet.row_dimensions[13].height = 46
    paragraph(18, "پوشش تکمیلی نمادهای جا‌مانده از آزمون اصلی", title=True)
    targets = symbols.loc[symbols["primary_gap"].notna()].assign(
        weekly=lambda d: d["extra_method"].eq(WEEKLY), daily=lambda d: d["extra_method"].eq(DAILY),
        historical=lambda d: d["extra_method"].eq(HISTORICAL), missing=lambda d: d["extra_p_by"].isna(),
        rejected=lambda d: d["extra_p_by"].le(ALPHA),
    )
    coverage = targets.groupby("market").agg(
        targets=("symbol", "size"), weekly=("weekly", "sum"), daily=("daily", "sum"),
        historical=("historical", "sum"), missing=("missing", "sum"), rejected=("rejected", "sum"),
    ).reindex(MARKETS, fill_value=0)
    coverage["tested"] = coverage["targets"] - coverage["missing"]
    coverage = coverage[["targets", "tested", "weekly", "daily", "historical", "missing", "rejected"]]
    coverage.loc["جمع"] = coverage.sum()
    table(19, ("بازار", "جا‌مانده از آزمون اصلی", "آزمون تکمیلی‌شده", "هفتگی", "روزانه در پنجرهٔ اصلی",
               "روزانه با سابقهٔ قدیمی‌تر", "با دادهٔ ناکافی", "رد فرض صفر پس از اصلاح"),
          coverage.reset_index().itertuples(index=False, name=None), ("General", *(["0"] * 7)))
    sheet.row_dimensions[19].height = 46
    tse = targets.loc[targets["market"].eq(MARKETS[0])]
    reasons = [f"{count} نماد {reason}" for reason, count in tse["primary_gap"].value_counts().items()]
    if reasons:
        paragraph(25, "علت جا‌ماندن نمادهای بورس تهران | " + "، ".join(reasons), height=42)
    paragraph(26, "آزمون تکمیلی، خودهمبستگی را در قطعه‌های دارای داده می‌سنجد. ترتیب انتخاب، هفتگی پنج‌ساله، روزانهٔ همان بازه و سپس روزانه با سابقهٔ قدیمی‌تر در آخرین تابلو است. هر قطعه به تقویم اصلی وصل می‌ماند و فاصله‌های بدون قیمت، بازده و جفت بازده ایجاد نمی‌کنند.", height=49)
    paragraph(27, "حداقل نمونهٔ تکمیلی ۵۲ ردیف کامل برای آزمون چهار وقفه یا ۲۰ جفت بازده برای یک وقفه است. نتیجه با نیوی–وست، تقریب F و اصلاح BY بین نمادها گزارش شده است. نتیجهٔ روزانه در افق روزانه تفسیر می‌شود و تاریخ هر آزمون در جزئیات آمده است.", height=49)
    paragraph(28, "آزمون اصلی تک‌نمادها حداقل ۱۰۴ بازده پیوسته می‌خواهد. آزمون Lo–MacKinlay نسبت واریانس را در افق‌های ۲، ۴ و ۸ هفته می‌سنجد. آزمون خودهمبستگی وقفه‌های ۱ تا ۴ را مشترک می‌سنجد. مقادیر p تک‌نمادها برای چندآزمونی اصلاح شده‌اند.", height=43)
    paragraph(29, "سبدهای بازار از میانگین هم‌وزن سهام دارای قیمت معتبر در هر دو هفته و در یک تابلو ساخته شده‌اند. نتیجه‌ها به نمونه و افق گزارش‌شده مربوط‌اند. ارزش معاملاتی الگو به عملکرد خارج از نمونه و هزینهٔ معامله بستگی دارد.", height=43)
    paragraph(30, "شیت جزئیات نمادها بر اساس بازار، تابلو، علت جا‌ماندن و وضعیت آزمون تکمیلی قابل‌فیلتر است. شمارش بازارهای مشخص شامل سهام عادی با تابلوی معتبر است.", height=38)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-date", type=date.fromisoformat, default=date(2026, 11, 28))
    args = parser.parse_args()
    output = args.output_dir or args.input_dir / "weak_form_efficiency"
    cache = args.input_dir / "price_cache" / args.cache_date.isoformat()
    universe = pd.read_csv(args.input_dir / "universe.csv", dtype=str, keep_default_na=False)
    universe = universe.loc[universe["symbol"].ne(""), ["symbol", "name"]].drop_duplicates("symbol")
    histories = load_cache(universe, cache)
    sessions = trading_sessions(histories)
    weeks, closures, _, _ = trading_weeks(histories, 5, sessions=sessions)
    if weeks.empty:
        parser.error("No complete trading weeks in the sample window.")

    rights = [is_right(symbol, name) for symbol, name in universe.itertuples(index=False, name=None)]
    equities = universe.loc[~np.asarray(rights, dtype=bool)]
    autocorr, weekly, counts = weekly_equities(equities, histories, weeks)
    autocorr = autocorr.reindex(columns=["symbol", *RHO_COLUMNS, "p_joint_hac", "p_joint_hac_by"])
    tested = autocorr["p_joint_hac"].notna()
    if tested.any():
        autocorr.loc[tested, "p_joint_hac_by"] = false_discovery_control(autocorr.loc[tested, "p_joint_hac"], method="by")

    index = index_weekly(args.input_dir / "market_index_tedpix.csv", weeks)
    if index is not None:
        weekly[INDEX_NAME] = index
    markets = market_statistics(weekly, counts)
    early = pd.DataFrame(columns=markets.columns)
    if len(closures):
        early_weeks = weekly.index < closures[0]
        if weekly.loc[early_weeks].notna().any().any():
            early = market_statistics(weekly.loc[early_weeks], counts.loc[early_weeks])

    vr = analyze(universe, histories, weeks, MIN_RETURNS, ALPHA)
    sensitivity = analyze(universe, histories, weeks, 52, ALPHA)
    symbols = vr.merge(autocorr.drop(columns="p_joint_hac"), on="symbol", how="left", validate="one_to_one")
    symbols["p_vr_52"] = symbols["symbol"].map(sensitivity.set_index("symbol")["p_fdr"])
    symbols = supplement(symbols, histories, weeks, sessions)
    symbols = symbols[["symbol", "name", "market", "board", "primary_gap", "extra_status", "extra_method",
                       "extra_order", "extra_rows", "extra_rho", "extra_p_by", "extra_start", "extra_end",
                       "available_daily_pairs", "board_prices", "price_changes", "weeks_with_price", "week_span",
                       "decision", "n_returns",
                       *RHO_COLUMNS, "p_joint_hac_by", "vr_2w", "vr_4w", "vr_8w", "p_fdr", "p_vr_52"]]

    output.mkdir(parents=True, exist_ok=True)
    # Keep the tables readable on GitHub and usable without opening Excel.
    markets.to_csv(output / "autocorrelation_markets.csv", index=False, encoding="utf-8-sig")
    early.to_csv(output / "autocorrelation_early_sample.csv", index=False, encoding="utf-8-sig")
    symbols.to_csv(output / "autocorrelation_symbols.csv", index=False, encoding="utf-8-sig")
    sensitivity.to_csv(output / "variance_ratio_sensitivity_52.csv", index=False, encoding="utf-8-sig")
    destination = output / "weak_form_final_report.xlsx"
    with TemporaryDirectory(dir=output) as temp_dir:
        temporary = Path(temp_dir) / destination.name
        with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
            cover = writer.book.create_sheet("گزارش نهایی")
            write_cover(cover, markets, early, symbols, sensitivity, cache.name)
            detail = write_sheet(writer, "جزئیات نمادها", symbols, HEADERS)
            for column, name in enumerate(symbols.columns, start=1):
                if name.startswith("rho_") or name == "extra_rho":
                    for row in range(2, detail.max_row + 1):
                        detail.cell(row, column).number_format = "0.000"
                if name == "extra_p_by":
                    for row in range(2, detail.max_row + 1):
                        detail.cell(row, column).number_format = "0.000E+00"
        temporary.replace(destination)
    print(destination.resolve())


if __name__ == "__main__":
    main()
