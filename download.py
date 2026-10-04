"""Step 1: download the Iowa Liquor Sales bulk files (one zip of CSV parts per year, 2012-2025).

Source: State of Iowa, Iowa Data Hub (https://data.iowa.gov, API host idh-be.iowa.gov). The old Socrata
resource m3tr-qhgy has moved; the data is now split in one dataset per year (ids 1249..1262 = 2012..2025;
catalog pages https://catalog.data.gov/dataset/iowa-liquor-sales-<year>). Each dataset's rows.csv endpoint
returns a zip of CSV parts. No login or key is needed.
Licence: Creative Commons Attribution 4.0 (CC BY 4.0), as stated in each dataset's metadata
(https://creativecommons.org/licenses/by/4.0/); publisher: Alcohol Operations Bureau. 2021 and 2024 are taken from the rows.json endpoint
(json lines) because their rows.csv endpoint answers 200 with an empty body; the rows are the same. Citation: State of Iowa, "Iowa Liquor Sales", Iowa Data Hub,
accessed 2026-10-04. The data are the spirits purchases of Iowa Class E liquor licensees (grocery, liquor and convenience
stores selling for off-premises use) from the state, by product and date, not what shoppers paid at the till.
Committed to git: this script and small aggregate result tables only. Raw files go to data/ (gitignored).
"""
import hashlib, json, os, ssl, sys, time, urllib.request, datetime, zipfile
import certifi

UA = "research-portfolio (Rishit Raj Mathur)"
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw")
CTX = ssl.create_default_context(cafile=certifi.where())
YEARS = range(2012, 2026)
URL = "https://idh-be.iowa.gov/api/v1/datasets/{id}/rows.{ext}"


def fetch(url, dest, tries=2):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=600, context=CTX) as r, open(dest + ".part", "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            if not zipfile.is_zipfile(dest + ".part"):
                raise ValueError("not a zip")
            os.replace(dest + ".part", dest)
            return
        except Exception as e:
            print("retry", url, e, file=sys.stderr)
            time.sleep(10 * (k + 1))
    raise SystemExit("failed " + url)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    files = {}
    for y in YEARS:
        name = f"liquor_{y}.zip"
        dest = os.path.join(RAW, name)
        did = 1249 + (y - 2012)
        if not (os.path.exists(dest) and zipfile.is_zipfile(dest)):  # an empty answer is retried
            try:
                fetch(URL.format(id=did, ext="csv"), dest)
            except SystemExit:  # 2021 and 2024: the csv endpoint answers 200 with an empty body, so use the json one (same rows, json lines)
                fetch(URL.format(id=did, ext="json"), dest)
            time.sleep(3)  # polite
        ext = "csv" if zipfile.ZipFile(dest).namelist()[0].endswith(".csv") else "json"
        url = URL.format(id=did, ext=ext)
        files[name] = {"url": url, "bytes": os.path.getsize(dest), "sha256": sha(dest)}
        print(name, files[name]["bytes"])
    json.dump({"pulled": datetime.date.today().isoformat(), "files": files},
              open(os.path.join(HERE, "results", "pull.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
