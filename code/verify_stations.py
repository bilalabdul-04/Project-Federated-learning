"""Frivillig kontroll av gränsen mellan basstationerna mot originalens BTS-filer."""
import argparse
import json
from pathlib import Path
import pandas as pd


def verify(combined, stations):
    # Nio gemensamma kolumner kontrolleras i identisk radordning. Detaljer som
    # skiljer mellan exportformaten (t.ex. exportindex och Flgs) jämförs inte.
    columns = ["Label", "Attack Type", "Offset", "Seq", "Dur", "SrcPkts",
               "DstPkts", "SrcBytes", "DstBytes"]
    frame = pd.read_csv(combined, usecols=columns, low_memory=False)[columns]
    start = 0
    rows = []
    for station, filename in enumerate(stations, start=1):
        separate = pd.read_csv(filename, usecols=columns, low_memory=False)[columns]
        stop = start + len(separate)
        expected = frame.iloc[start:stop].reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, separate, check_dtype=False,
                                      check_exact=True)
        rows.append(dict(station=station, n=len(separate), first_row_zero_indexed=start,
                         tested_columns=columns, matched_all_values=True))
        start = stop
    if start != len(frame):
        raise ValueError("Stationsfilerna täcker inte hela den sammanslagna filen.")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("combined", type=Path)
    parser.add_argument("station1", type=Path)
    parser.add_argument("station2", type=Path)
    args = parser.parse_args()
    result = verify(args.combined, [args.station1, args.station2])
    out = Path(__file__).resolve().parents[1] / "results/station_validation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Kontrollerade {sum(r['n'] for r in result)} rader.")
