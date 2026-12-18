from datetime import date

import pandas as pd


def to_frame(dates, values, start: date, end: date) -> pd.DataFrame:
    """Normaliza para DataFrame[date, value] ordenado, sem nulos, no intervalo."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(pd.Series(list(dates), dtype="object")),
            "value": pd.to_numeric(
                pd.Series(list(values), dtype="object"), errors="coerce"
            ),
        }
    ).dropna()
    keep = df["date"].between(pd.Timestamp(start), pd.Timestamp(end))
    return (
        df[keep]
        .drop_duplicates("date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
