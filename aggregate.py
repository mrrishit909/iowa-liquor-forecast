"""Step 2: reduce the raw Iowa Liquor Sales files (about 30 million invoice lines) to small aggregate tables in data/agg/.

Whole-row duplicates are removed first: from 2020 on the export repeats many rows exactly (e.g. 2020: 3.36 million raw lines, 2.61 million distinct;
every repeated invoice id is an exact copy), which would inflate sales by up to 80 percent in 2025. Nothing row-level is kept. For every year zip in data/raw/ the CSV parts are unpacked to a scratch directory, read by
DuckDB (memory capped at 2 GB), aggregated and deleted. Outputs (all sums of invoice lines):
  daily_total.csv   date, dollars, bottles, lines, stores            (all stores, one row per ordering date)
  store_week.csv    store_no, week (the Monday), dollars, bottles, lines, order_days
  store_month.csv   store_no, month, dollars, bottles, lines, order_days
  item_month.csv    item_no, month, dollars, bottles, lines, stores  (stores = distinct stores that bought the item that month)
  item_info.csv     item_no, description, category, volume_ml, pack  (the latest listing of each item)
  store_info.csv    store_no, city, county                           (the latest listing of each store)
  year_audit.csv    per year: raw lines, lines after removing repeated whole rows, distinct invoice ids, first and last date, rows with a date outside the year,
                    rows with dollars <= 0, rows with bottles <= 0, rows with no store or item number, dollars
A date belongs to one year file only, so sums of the per-year tables are exact; stores/order_days are distinct counts
within a week or month that never straddles two yearly files for months, and order_days is exact for weeks (dates are
disjoint). The distinct store count of a daily row is within that day.
Run: ./venv/bin/python aggregate.py   (about 10 to 20 minutes, one pass over 6 to 8 GB of CSV)
"""
import csv, glob, os, shutil, sys, zipfile
import duckdb

HERE = os.path.dirname(os.path.abspath(__file__))
RAW, AGG, TMP = (os.path.join(HERE, "data", p) for p in ("raw", "agg", "scratch"))
YEARS = range(2012, 2026)

PER_YEAR = {
    "daily_total": """SELECT d AS date, SUM(dollars) dollars, SUM(bottles) bottles, COUNT(*) lines, COUNT(DISTINCT store_no) stores FROM t GROUP BY 1""",
    "store_week": """SELECT store_no, date_trunc('week', d)::DATE AS week, SUM(dollars) dollars, SUM(bottles) bottles, COUNT(*) lines, COUNT(DISTINCT d) order_days FROM t GROUP BY 1, 2""",
    "store_month": """SELECT store_no, strftime(d, '%Y-%m') AS month, SUM(dollars) dollars, SUM(bottles) bottles, COUNT(*) lines, COUNT(DISTINCT d) order_days FROM t GROUP BY 1, 2""",
    "item_month": """SELECT item_no, strftime(d, '%Y-%m') AS month, SUM(dollars) dollars, SUM(bottles) bottles, COUNT(*) lines, COUNT(DISTINCT store_no) stores FROM t GROUP BY 1, 2""",
    "item_info": """SELECT item_no, max(d) AS last_date, arg_max(im_desc, d) description, arg_max(category_name, d) category, arg_max(bottle_volume_ml, d) volume_ml, arg_max(pack, d) pack FROM t GROUP BY 1""",
    "store_info": """SELECT store_no, max(d) AS last_date, arg_max(store_city, d) city, arg_max(county_name, d) county FROM t GROUP BY 1""",
}


def main():
    os.makedirs(AGG, exist_ok=True)
    parts = {k: [] for k in PER_YEAR}
    audit = []
    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'; SET threads=4;")
    for y in YEARS:
        shutil.rmtree(TMP, ignore_errors=True); os.makedirs(TMP)
        with zipfile.ZipFile(os.path.join(RAW, f"liquor_{y}.zip")) as z:
            z.extractall(TMP)
        files = sorted(glob.glob(TMP + "/*.csv"))
        cols = "invoice_id, ordered_on, store_no, store_city, county_name, item_no, im_desc, category_name, bottle_volume_ml, pack, sales_bottles, sales_dollars"
        if files:
            con.execute(f"CREATE OR REPLACE TABLE raw AS SELECT {cols} FROM read_csv({files!r}, all_varchar=true, union_by_name=true)")
        else:  # 2021 and 2024 come as json lines (see download.py)
            files = sorted(glob.glob(TMP + "/*.json"))
            spec = "{" + ", ".join(f"'{c.strip()}': 'VARCHAR'" for c in cols.split(",")) + "}"
            con.execute(f"CREATE OR REPLACE TABLE raw AS SELECT {cols} FROM read_json({files!r}, format='newline_delimited', columns={spec})")
        n_raw = con.execute("SELECT COUNT(*) FROM raw").fetchone()[0]
        con.execute("CREATE OR REPLACE TABLE raw AS SELECT DISTINCT * FROM raw")  # the export repeats whole rows in some years (see year_audit.csv)
        con.execute("""CREATE OR REPLACE TABLE t AS SELECT TRY_CAST(ordered_on AS DATE) d, NULLIF(trim(store_no), '') store_no, NULLIF(trim(item_no), '') item_no, store_city, county_name,
            im_desc, category_name, bottle_volume_ml, pack, COALESCE(TRY_CAST(sales_bottles AS DOUBLE), 0) bottles, COALESCE(TRY_CAST(sales_dollars AS DOUBLE), 0) dollars, invoice_id FROM raw""")
        a = con.execute(f"""SELECT {y} y, {n_raw} raw_lines, COUNT(*) n, COUNT(DISTINCT invoice_id) ids, MIN(d) first_date, MAX(d) last_date, SUM((d IS NULL OR year(d) <> {y})::INT) off_year,
            SUM((dollars <= 0)::INT) dollars_le0, SUM((bottles <= 0)::INT) bottles_le0, SUM((store_no IS NULL OR item_no IS NULL)::INT) no_store_or_item, SUM(dollars) dollars FROM t""").fetchone()
        audit.append(a)
        con.execute("DELETE FROM t WHERE d IS NULL OR store_no IS NULL OR item_no IS NULL")
        for k, sql in PER_YEAR.items():
            p = os.path.join(TMP, f"{k}_{y}.csv")
            con.execute(f"COPY ({sql} ORDER BY 1, 2) TO '{p}' (HEADER, DELIMITER ',')" if k not in ("daily_total",) else f"COPY ({sql} ORDER BY 1) TO '{p}' (HEADER, DELIMITER ',')")
            keep = os.path.join(AGG, f"_{k}_{y}.csv"); shutil.move(p, keep); parts[k].append(keep)
        print(y, a, flush=True)
        shutil.rmtree(TMP, ignore_errors=True)
    with open(os.path.join(AGG, "year_audit.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["year", "raw_lines", "lines", "distinct_invoice_ids", "first_date", "last_date", "rows_off_year", "dollars_le0", "bottles_le0", "no_store_or_item", "dollars"])
        w.writerows(audit)
    # combine the yearly parts (all keys are disjoint across years, except the *_info tables, where the latest wins)
    for k, ps in parts.items():
        out = os.path.join(AGG, k + ".csv")
        if k.endswith("_info"):
            con.execute(f"""COPY (SELECT * EXCLUDE (rn, last_date) FROM (SELECT *, row_number() OVER (PARTITION BY {k.split('_')[0]}_no ORDER BY last_date DESC) rn
                FROM read_csv({ps!r}, all_varchar=true)) WHERE rn = 1 ORDER BY TRY_CAST({k.split('_')[0]}_no AS INT), {k.split('_')[0]}_no) TO '{out}' (HEADER)""")
        elif k in ("store_week",):
            con.execute(f"""COPY (SELECT store_no, week, SUM(dollars::DOUBLE) dollars, SUM(bottles::DOUBLE) bottles, SUM(lines::INT) lines, SUM(order_days::INT) order_days
                FROM read_csv({ps!r}, all_varchar=true) GROUP BY 1, 2 ORDER BY store_no::INT, week) TO '{out}' (HEADER)""")
        else:
            order = {"daily_total": "date", "item_month": "item_no, month", "store_month": "store_no::INT, month"}[k]
            con.execute(f"COPY (SELECT * FROM read_csv({ps!r}, all_varchar=true) ORDER BY {order}) TO '{out}' (HEADER)")
        for p in ps:
            os.remove(p)
        print(k, os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main()
