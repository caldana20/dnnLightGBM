"""Rebuild both examples from the original UCI archives. See README.md."""

import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def source(path, sha256, member):
    with urlopen("https://archive.ics.uci.edu/static/public/" + path, timeout=120) as r:
        content = r.read()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError(f"UCI archive changed for {path}. Verify the new release first.")
    with ZipFile(io.BytesIO(content)) as archive:
        return io.BytesIO(archive.read(member))


def write_splits(df, name, valid_start, test_start):
    out = ROOT / name
    out.mkdir(exist_ok=True)
    assert df.query_id.is_monotonic_increasing and not df.isna().any().any()
    for split, subset in (
        ("train", df[df.query_id < valid_start]),
        ("valid", df[(df.query_id >= valid_start) & (df.query_id < test_start)]),
        ("test", df[df.query_id >= test_start]),
    ):
        subset.to_csv(out / f"{split}.csv", index=False, float_format="%.6g", lineterminator="\n")
        print(name, split, subset.query_id.nunique(), "queries,", len(subset), "rows")


def bikes():
    data = pd.read_csv(
        source(
            "275/bike+sharing+dataset.zip",
            "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
            "hour.csv",
        )
    )
    out = pd.DataFrame(
        {
            "query_id": data.dteday,
            "label": np.digitize(data.registered, [10, 50, 100, 200]),
            "label2": np.digitize(data.casual, [3, 10, 25, 60]),
            "hour": data.hr,
            "working_day": data.workingday,
            "holiday": data.holiday,
            "temperature": data.temp,
            "humidity": data.hum,
            "wind": data.windspeed,
            "weather": data.weathersit,
        }
    )
    for col, values, period in (("month", data.mnth, 12), ("hour", data.hr, 24)):
        for wave in (np.sin, np.cos):
            out[f"{col}_{wave.__name__}"] = wave(values * (2 * np.pi / period))
    write_splits(out, "bike_sharing", "2012-05-01", "2012-09-01")


def retail():
    data = pd.read_excel(
        source(
            "352/online+retail.zip",
            "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b",
            "Online Retail.xlsx",
        ),
        dtype={"StockCode": str, "InvoiceNo": str},
    )
    data = data[
        data.Country.eq("United Kingdom")
        & data.StockCode.str.fullmatch(r"\d{5}[A-Za-z]*")
        & data.InvoiceNo.str.fullmatch(r"\d+")
        & data.Quantity.gt(0)
        & data.UnitPrice.gt(0)
    ].copy()
    data["day"] = data.InvoiceDate.dt.normalize()
    data["amount"] = data.Quantity * data.UnitPrice
    daily = data.groupby(["day", "StockCode"]).agg(
        orders=("InvoiceNo", "nunique"), revenue=("amount", "sum"), units=("Quantity", "sum")
    )
    # Exclude the final partial day. Missing calendar dates contribute zero history.
    days = pd.date_range(data.day.min(), data.day.max(), inclusive="left")
    orders, revenue, units = [
        daily[col].unstack(fill_value=0).reindex(days, fill_value=0).to_numpy()
        for col in ("orders", "revenue", "units")
    ]
    examples = []
    for i in range(28, len(days)):
        if not orders[i].any():
            continue
        history = orders[i - 28 : i]
        count = history.sum(axis=0)
        # Select candidates by historical popularity, then restore stock-code order.
        ids = np.sort(np.argsort(-count, kind="stable")[:60])
        sales = revenue[i - 28 : i, ids].sum(axis=0)
        volume = units[i - 28 : i, ids].sum(axis=0)
        examples.append(
            pd.DataFrame(
                {
                    "query_id": days[i].date().isoformat(),
                    "label": np.minimum(orders[i, ids], 4),
                    "label2": np.digitize(revenue[i, ids], [5, 15, 35, 75]),
                    "orders_28d": count[ids],
                    "orders_7d": history[-7:, ids].sum(axis=0),
                    "orders_yesterday": history[-1, ids],
                    "orders_same_weekday": history[::7, ids].sum(axis=0),
                    "days_active": (history[:, ids] > 0).sum(axis=0),
                    "days_since_sale": 1 + np.argmax(history[::-1, ids] > 0, axis=0),
                    "log_unit_price": np.log1p(sales / volume),
                    "log_revenue_per_order": np.log1p(sales / count[ids]),
                    "weekday": days[i].weekday(),
                }
            )
        )
    write_splits(pd.concat(examples), "online_retail", "2011-08-01", "2011-10-01")


if __name__ == "__main__":
    bikes()
    retail()
