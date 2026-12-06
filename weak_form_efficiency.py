"""Test weekly random walks in the local Tehran stock-price cache (offline).

Run from this directory with python weak_form_efficiency.py.
Run with --help to change the sample window or the input and output paths.
"""

import argparse
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy.stats import false_discovery_control, norm


INPUT_DIR = Path(__file__).resolve().parent / "portfolio_results" / "live"
HORIZONS = (2, 4, 8)
TSE, IFB, BASE, UNKNOWN = "بورس تهران", "فرابورس", "بازار پایه", "نامشخص"
NO_PRICE = "بدون سابقهٔ قیمت"
NO_BOARD = "بازار نامشخص"
RIGHT = "حق تقدم"
SHORT = "نمونهٔ پیوستهٔ کوتاه"
DEGENERATE = "واریانس آزمون ناکافی"
REJECTED = "رد گشت تصادفی"
NOT_REJECTED = "عدم رد گشت تصادفی"
BOARDS = {
    "بورس": TSE,
    "فرابورس": IFB,
    "کوچک و متوسط فرابورس": IFB,
    "پایه زرد": BASE,
    "پایه نارنجی": BASE,
    "پایه قرمز": BASE,
}
MARKETS = (TSE, IFB, BASE, UNKNOWN)
LO_MACKINLAY = "https://doi.org/10.1093/rfs/1.1.41"
BENJAMINI_YEKUTIELI = "https://doi.org/10.1214/aos/1013699998"


def read_history(path):
    columns = {"Date", "Adj Final", "Market", "No", "Volume"}
    raw = pd.read_csv(path, usecols=lambda name: name in columns, dtype={"Date": str})
    dates = pd.to_datetime(raw["Date"], format="%Y-%m-%d", errors="coerce")
    dates = dates.fillna(pd.to_datetime(raw["Date"], format="%Y%m%d", errors="coerce"))
    prices = pd.to_numeric(raw["Adj Final"], errors="coerce")
    valid = np.isfinite(prices) & prices.gt(0)
    for column in ("No", "Volume"):
        if column in raw:
            valid &= pd.to_numeric(raw[column], errors="coerce").gt(0)
    board = raw.get("Market", pd.Series("", index=raw.index)).fillna("").str.strip()
    history = pd.DataFrame({"date": dates, "price": prices.where(valid), "board": board})
    return (history.dropna(subset=["date"]).sort_values("date", kind="stable")
            .drop_duplicates("date", keep="last").set_index("date"))


def load_cache(universe, cache_dir):
    histories = {}
    for symbol in universe["symbol"]:
        key = sha256(symbol.encode("utf-8")).hexdigest()
        path = cache_dir / f"{key}.csv"
        if path.is_file():
            histories[symbol] = read_history(path)
    if not any(history["price"].notna().any() for history in histories.values()):
        raise ValueError(f"No usable cached prices found in {cache_dir}")
    return histories


def trading_sessions(histories):
    sessions = set()
    for history in histories.values():
        eligible = history["board"].isin(BOARDS) & history["price"].notna()
        sessions.update(history.index[eligible])
    if not sessions:
        raise ValueError("No trading dates with a recognized market label in the cache")
    return pd.DatetimeIndex(sorted(sessions))


def trading_weeks(histories, years, *, sessions=None):
    if sessions is None:
        sessions = trading_sessions(histories)
    wednesday = pd.offsets.Week(weekday=2)
    end = wednesday.rollback(max(sessions))
    start = end - pd.DateOffset(years=years)
    # Include only full calendar weeks contained in the window.
    first_week_end = wednesday.rollforward(start + pd.Timedelta(days=6))
    calendar = pd.date_range(first_week_end, end, freq="W-WED")
    observed = sessions.to_period("W-WED").end_time.normalize()
    return calendar.intersection(observed), calendar.difference(observed), start, end


def longest_weekly_run(prices, weeks):
    weekly = prices.resample("W-WED").last().reindex(weeks)
    observed = weekly.notna().to_numpy()
    boundaries = np.flatnonzero(np.diff(np.r_[False, observed, False]))
    runs = list(zip(boundaries[::2], boundaries[1::2]))
    if not runs:
        return weekly.iloc[:0], 0
    # Equal-length runs prefer the later dates.
    first, stop = max(runs, key=lambda run: (run[1] - run[0], run[1]))
    return weekly.iloc[first:stop], int(observed.sum())


def variance_ratios(returns):
    """Lo–MacKinlay with overlapping windows and heteroskedasticity-robust Z."""
    n = len(returns)
    centered = returns - returns.mean()
    squared = centered ** 2
    total = squared.sum()
    if np.ptp(returns) <= np.finfo(float).eps or total == 0:
        return {}

    weights = squared / total
    deltas = np.array([weights[lag:] @ weights[:-lag] for lag in range(1, max(HORIZONS))])
    estimates = {}
    for q in HORIZONS:
        overlapping = np.convolve(centered, np.ones(q), mode="valid")
        scale = q * (n - q + 1) * (1 - q / n)
        vr = (overlapping @ overlapping / scale) / (total / (n - 1))
        lag_weights = 2 * (1 - np.arange(1, q) / q)
        robust_variance = lag_weights ** 2 @ deltas[:q - 1]
        if robust_variance <= 0:
            return {}
        z = (vr - 1) / np.sqrt(robust_variance)
        estimates.update({f"vr_{q}w": vr, f"z_{q}w": z, f"p_{q}w": 2 * norm.sf(abs(z))})
    return estimates


def is_right(symbol, name):
    name = name.replace("\u200c", " ")
    return ((symbol.endswith("ح") and name.startswith(("ح ", "ح."))) or "حق تقدم" in name)


def test_symbol(symbol_data, history, weeks, minimum):
    row = dict(symbol_data)
    row.update({"market": UNKNOWN, "board": "", "cache_present": history is not None,
                "decision": NO_PRICE, "observed_weeks": 0, "n_returns": 0})
    if history is not None and not history.empty:
        last_board = history["board"].iat[-1]
        board_changes = history["board"].ne(history["board"].shift())
        market_start = history.index[board_changes][-1]
        row.update({"market": BOARDS.get(last_board, UNKNOWN), "board": last_board,
                    "last_board_date": history.index[-1].date(), "board_start": market_start.date(),
                    "prior_boards": " | ".join(dict.fromkeys(history.loc[history.index < market_start, "board"]))})
        valid_prices = history["price"].dropna()
        if not valid_prices.empty:
            row["last_price_date"] = valid_prices.index[-1].date()
    if is_right(row["symbol"], row["name"]):
        row["decision"] = RIGHT
        return row
    if "last_price_date" not in row:
        return row
    if row["market"] == UNKNOWN:
        row["decision"] = NO_BOARD
        return row

    # The first week begins six days before the first Wednesday label.
    first_day = weeks[0] - pd.Timedelta(days=6)
    prices = valid_prices.loc[max(market_start, first_day):weeks[-1]]
    run, observed = longest_weekly_run(prices, weeks)
    n_returns = max(0, len(run) - 1)
    row.update({"observed_weeks": observed, "n_returns": n_returns, "decision": SHORT})
    if not run.empty:
        row.update({"sample_start": run.index[0].date(), "sample_end": run.index[-1].date()})
    if n_returns < minimum:
        return row
    returns = np.diff(np.log(run.to_numpy()))
    estimates = variance_ratios(returns)
    if not estimates:
        row["decision"] = DEGENERATE
        return row
    row.update(estimates)
    row.update({"decision": NOT_REJECTED, "zero_return_share": np.mean(returns == 0),
                "p_symbol": min(1.0, len(HORIZONS) * min(estimates[f"p_{q}w"] for q in HORIZONS))})
    return row


VR_COLUMNS = [f"{metric}_{q}w" for q in HORIZONS for metric in ("vr", "z", "p")]
RESULT_COLUMNS = ["symbol", "name", "market", "board", "decision", "n_returns", "p_symbol", "p_fdr",
                  *VR_COLUMNS, "sample_start", "sample_end", "observed_weeks", "zero_return_share",
                  "last_price_date", "last_board_date", "board_start", "prior_boards", "cache_present",
                  "id", "industry"]


def analyze(universe, histories, weeks, minimum, alpha):
    rows = [test_symbol(row, histories.get(row["symbol"]), weeks, minimum)
            for row in universe.to_dict("records")]
    results = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    tested = results["p_symbol"].notna()
    if tested.any():
        results.loc[tested, "p_fdr"] = false_discovery_control(results.loc[tested, "p_symbol"], method="by")
        results.loc[results["p_fdr"].le(alpha), "decision"] = REJECTED
    return results


def summarize(results, group, labels, alpha):
    rows = []
    for label in labels:
        data = results.loc[results[group].eq(label)]
        n_tested = int(data["p_symbol"].notna().sum())
        n_rejected = int(data["p_fdr"].le(alpha).sum())
        rows.append({group: label, "stocks": len(data), "tested": n_tested,
                     "not_tested": len(data) - n_tested, "rejected_before_fdr": int(data["p_symbol"].le(alpha).sum()),
                     "rejected_fdr": n_rejected, "not_rejected_fdr": n_tested - n_rejected,
                     "rejected_fraction": n_rejected / n_tested if n_tested else np.nan})
    return pd.DataFrame(rows)


RESULT_HEADERS = {
    "symbol": "نماد", "name": "شرکت", "market": "بازار", "board": "تابلوی ثبت‌شده",
    "decision": "نتیجه در سطح تعیین‌شده", "n_returns": "تعداد بازده‌های پیوسته",
    "p_symbol": "سطح احتمال نماد (بونفرونی)", "p_fdr": "سطح احتمال اصلاح‌شده بین نمادها (BY)",
    "sample_start": "شروع قطعهٔ پیوسته", "sample_end": "پایان قطعهٔ پیوسته",
    "observed_weeks": "هفته‌های دارای قیمت در پنجره", "zero_return_share": "سهم بازده صفر",
    "last_price_date": "آخرین قیمت معتبر در کش", "last_board_date": "تاریخ آخرین برچسب در کش",
    "board_start": "شروع آخرین دورهٔ تابلو در کش", "prior_boards": "تابلوهای قبلی در کش",
    "cache_present": "فایل کش موجود است", "id": "شناسهٔ TSETMC", "industry": "صنعت",
}
for horizon in HORIZONS:
    RESULT_HEADERS.update({f"vr_{horizon}w": f"نسبت واریانس {horizon} هفته",
                           f"z_{horizon}w": f"آمارهٔ Z در {horizon} هفته",
                           f"p_{horizon}w": f"سطح احتمال خام {horizon} هفته"})

SUMMARY_HEADERS = {
    "market": "بازار", "board": "تابلو", "stocks": "تعداد نماد سهام در فهرست",
    "tested": "تعداد آزمون‌شده", "not_tested": "تعداد آزمون‌نشده",
    "rejected_before_fdr": "تعداد رد پیش از اصلاح بین نمادها",
    "rejected_fdr": "تعداد رد پس از اصلاح BY", "not_rejected_fdr": "تعداد عدم رد پس از اصلاح BY",
    "rejected_fraction": "نرخ رد پس از اصلاح BY از آزمون‌شده‌ها",
}


def write_sheet(writer, name, table, labels):
    table.rename(columns=labels).to_excel(writer, sheet_name=name, index=False)
    sheet = writer.sheets[name]
    sheet.sheet_view.rightToLeft = True
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.row_dimensions[1].height = 34
    for index, column in enumerate(table.columns, start=1):
        heading = sheet.cell(1, index)
        heading.font = Font(bold=True, color="FFFFFF")
        heading.fill = PatternFill("solid", fgColor="234260")
        heading.alignment = Alignment(vertical="center", wrap_text=True)
        width = max(17, min(36, len(str(heading.value)) + 2))
        if column in {"name", "industry", "prior_boards"}:
            width = 36
        sheet.column_dimensions[get_column_letter(index)].width = width
        if column in {"zero_return_share", "rejected_fraction"}:
            number_format = "0.0%"
        elif column.startswith("p_"):
            number_format = "0.000E+00"
        elif column.startswith(("vr_", "z_")):
            number_format = "0.000"
        else:
            continue
        for row in range(2, sheet.max_row + 1):
            sheet.cell(row, index).number_format = number_format
    return sheet


def write_outputs(output, results, markets, boards, notes):
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "symbol_results.csv", index=False, encoding="utf-8-sig")
    markets.to_csv(output / "market_summary.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(output / "random_walk_results.xlsx", engine="openpyxl") as writer:
        write_sheet(writer, "خلاصه بازارها", markets, SUMMARY_HEADERS)
        write_sheet(writer, "خلاصه تابلوها", boards, SUMMARY_HEADERS)
        stocks = results.loc[results["decision"].ne(RIGHT)]
        for market in MARKETS:
            sheet_name = "بازار نامشخص" if market == UNKNOWN else market
            write_sheet(writer, sheet_name, stocks.loc[stocks["market"].eq(market)], RESULT_HEADERS)
        write_sheet(writer, RIGHT, results.loc[results["decision"].eq(RIGHT)], RESULT_HEADERS)
        sheet = write_sheet(writer, "روش و داده", pd.DataFrame(notes, columns=["موضوع", "شرح"]), {})
        sheet.column_dimensions["A"].width = 31
        sheet.column_dimensions["B"].width = 108
        for row in range(2, sheet.max_row + 1):
            cell = sheet.cell(row, 2)
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            sheet.row_dimensions[row].height = 38
            if cell.value.startswith("https://"):
                cell.hyperlink = cell.value
                cell.style = "Hyperlink"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-date", type=date.fromisoformat, help="Select a cache snapshot (YYYY-MM-DD).")
    parser.add_argument("--years", type=int, default=5, help="Sample window in calendar years (default 5).")
    parser.add_argument("--min-weeks", type=int, default=104, help="Minimum weekly returns (default 104).")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level (default 0.05).")
    args = parser.parse_args()
    if args.years < 1 or args.min_weeks <= max(HORIZONS) or not 0 < args.alpha < 1:
        parser.error(f"Use years >= 1, min-weeks > {max(HORIZONS)}, and 0 < alpha < 1.")

    cache_root = args.input_dir / "price_cache"
    if args.cache_date:
        cache = cache_root / args.cache_date.isoformat()
    else:
        snapshots = sorted(path for path in cache_root.glob("????-??-??") if list(path.glob("*.csv")))
        if not snapshots:
            parser.error(f"No dated price caches found in {cache_root}.")
        cache = snapshots[-1]
    if not cache.is_dir():
        parser.error(f"Price cache directory does not exist: {cache}")
    output = args.output_dir or args.input_dir / "weak_form_efficiency"
    universe = pd.read_csv(args.input_dir / "universe.csv", dtype=str, keep_default_na=False)
    universe = universe.loc[universe["symbol"].ne(""), ["symbol", "name", "id", "industry"]]
    universe = universe.drop_duplicates("symbol").sort_values("symbol", kind="stable")
    histories = load_cache(universe, cache)
    weeks, closed_weeks, start, end = trading_weeks(histories, args.years)
    if weeks.empty:
        parser.error("No complete trading weeks in the sample window.")
    results = analyze(universe, histories, weeks, args.min_weeks, args.alpha)
    stocks = results.loc[results["decision"].ne(RIGHT)]
    markets = summarize(stocks, "market", MARKETS, args.alpha)
    boards = summarize(stocks, "board", BOARDS, args.alpha)
    notes = [
        ("ورودی", f"universe.csv و پوشهٔ price_cache/{cache.name} از {args.input_dir}"),
        ("دورهٔ زمانی", f"{start.date()} تا {end.date()} میلادی | {args.years} سال | چهارشنبهٔ آخرین هفتهٔ کامل در کش"),
        ("تقویم معاملاتی", f"{len(weeks)} هفته با معاملهٔ ثبت‌شده در دست‌کم یک تابلوی شناخته‌شده. "
         f"{len(closed_weeks)} هفتهٔ فاقد معامله در کل کش از تقویم آزمون حذف شد."),
        ("هفته‌های حذف‌شده برای همه", "، ".join(closed_weeks.strftime("%Y-%m-%d")) or "صفر"),
        ("طبقه‌بندی", "بر اساس آخرین برچسب بازار در تاریخچهٔ کش. فرابورس شامل تابلوی کوچک و متوسط است. "
         "بازار پایه به تفکیک زرد، نارنجی و قرمز در خلاصهٔ تابلوها آمده است."),
        ("ساخت نمونه", "آخرین قیمت پایانی تعدیل‌شدهٔ معتبر هر هفتهٔ منتهی به چهارشنبه، در آخرین دورهٔ همان تابلو. "
         "طولانی‌ترین قطعهٔ پیوسته بین هفته‌های دارای معامله استفاده شد. در صورت تساوی، قطعهٔ جدیدتر انتخاب شد."),
        ("وقفهٔ نماد", "هفته‌ای که بازار در کش معامله دارد ولی نماد قیمت معتبر ندارد، قطعهٔ نماد را می‌شکند. "
         "بازده‌ها از تفاضل لگاریتم قیمت‌ها در قطعه به دست آمدند."),
        ("حداقل مشاهده و افق‌ها", f"{args.min_weeks} بازده هفتگی پیوسته | {', '.join(map(str, HORIZONS))} هفته | سطح معناداری {args.alpha:.1%}"),
        ("فرض صفر", "نسبت واریانس در افق‌های آزمون برابر یک است. آزمون Lo–MacKinlay از پنجره‌های هم‌پوشان، "
         "تعدیل اندازهٔ نمونه و آمارهٔ مقاوم به ناهمسانی واریانس استفاده می‌کند."),
        ("خواندن نسبت واریانس", "مقدار بزرگ‌تر از یک نشان‌دهندهٔ غلبهٔ خودهمبستگی مثبت و مقدار کوچک‌تر از یک نشان‌دهندهٔ غلبهٔ "
         "خودهمبستگی منفی در افق مربوط است. برای استنباط آماری به p اصلاح‌شده مراجعه کنید."),
        ("اصلاح چندآزمونی", "برای هر نماد، کوچک‌ترین p خام در سه افق با بونفرونی اصلاح شد. تصمیم نهایی با اصلاح "
         "Benjamini–Yekutieli در کل نمادهای آزمون‌شده، با لحاظ امکان وابستگی میان آن‌ها، گزارش شده است."),
        ("پوشش", "نماد بدون کش، نماد با بازار نامشخص و حق تقدم در فهرست ثبت شده‌اند. نسبت‌های خلاصه فقط میان سهام آزمون‌شده محاسبه شده‌اند."),
        ("تفسیر", "عدم رد یعنی در افق‌ها و نمونهٔ گزارش‌شده شواهد کافی برای رد وجود ندارد. نرخ رد، سهمی از سهام آزمون‌شده است. "
         "وقفه‌های معاملاتی، دامنهٔ نوسان و تفاوت پوشش بازارها می‌توانند روی نتایج اثر بگذارند."),
        ("Lo–MacKinlay (1988)", LO_MACKINLAY),
        ("Benjamini–Yekutieli (2001)", BENJAMINI_YEKUTIELI),
    ]
    write_outputs(output, results, markets, boards, notes)
    print(f"Cache {cache.name} | {len(histories)} cached symbols | {start.date()} to {end.date()}")
    print(markets.to_string(index=False))
    print(output.resolve())


if __name__ == "__main__":
    main()
