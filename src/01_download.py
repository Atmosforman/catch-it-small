"""Step 01: download all raw data into data/raw/.

WHAT THIS SCRIPT DOES
    It downloads every public data source the project uses and keeps a record
    (the "manifest") of exactly what was downloaded, from where, and when.
    It does not change, filter or clean any data. That happens in later steps.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/01_download.py core      # small files needed for labels (~1 GB, minutes)
    .venv/bin/python -I src/01_download.py other     # roads, fuel, census blocks (~8.5 GB)
    .venv/bin/python -I src/01_download.py gridmet   # weather, 140 files (~14 GB, several hours)
    .venv/bin/python -I src/01_download.py all       # everything
    .venv/bin/python -I src/01_download.py verify    # recheck every downloaded file

    It is safe to run a group again. Files that are already complete are skipped.

WHAT IT PRODUCES
    data/raw/<source>/...      the downloaded files, never edited afterwards
    data/raw/manifest.csv      one line per file: source, URL, size in bytes,
                               SHA-256 checksum, row count where known, and time

SAFETY RULES (these implement the project rule "no synthetic or invented data")
    1. A download is written to "<name>.part" first. It gets its real name only
       after its size matches what the server announced. A broken download can
       therefore never be mistaken for a complete file.
    2. If the connection drops, the script resumes from the bytes it already
       has. If a file is still incomplete after 5 attempts, the script stops
       with an error. It never skips a source silently and never fills a gap.
    3. Every zip file must pass a content test (a CRC-32 check of each file
       inside it) before it is accepted. A size match alone is not enough.
    4. Every file is recorded in the manifest with a checksum, so anyone can
       confirm later that they hold the identical file. The "verify" command
       rechecks size, checksum and content for every file at any time.

DATA SOURCES (sizes measured on 2026-11-12)
    core     NASA FIRMS VIIRS S-NPP fire detections, US, one CSV per year 2012-2025
             USFS fire occurrence database (FPA FOD), 6th edition, 1992-2020
             US Census state boundaries (used to outline California)
             CAL FIRE facilities (fire stations) and State Responsibility Area polygons
             CAL FIRE prescribed fire outlines ("rxburn"), all agencies, to flag planned burns
             CAL FIRE administrative unit boundaries (the regions a duty chief works in)
    other    US Census 2020 blocks for California (housing unit counts)
             OpenStreetMap roads for California (from Geofabrik)
             LANDFIRE 2016 fuel model (FBFM40) and vegetation type (EVT), national
    gridmet  gridMET daily weather and fire danger, 10 variables x 14 years

    Why LANDFIRE 2016 and not the newest version: a newer fuel map already shows
    the burn scars of the 2024-2025 fires we test on. Using it would leak
    test-period outcomes into the model's inputs.
"""
import calendar
import csv
import hashlib
import json
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import netCDF4
import requests

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent   # the project folder
RAW = ROOT / "data" / "raw"                     # where downloads go
MANIFEST = RAW / "manifest.csv"                 # the record of every download

# Some servers reject requests that do not name a client. This is a generic
# label. It holds no personal information.
HEADERS = {"User-Agent": "Mozilla/5.0 (research data download script)"}

# Study period. range(2012, 2026) means 2012 through 2025.
# 2012 is the first year of S-NPP satellite data (it starts on 2012-01-20).
YEARS = range(2012, 2026)

# gridMET variable codes:
#   vs = wind speed, th = wind direction, tmmx = maximum temperature,
#   rmin = minimum relative humidity, vpd = vapor pressure deficit,
#   pr = precipitation, fm100 / fm1000 = dead fuel moisture (100-hour, 1000-hour),
#   erc = energy release component, bi = burning index
GRIDMET_VARS = ["vs", "th", "tmmx", "rmin", "vpd", "pr", "fm100", "fm1000", "erc", "bi"]

# How many gridMET files to download at the same time.
GRIDMET_PARALLEL = 6

# How many times to try one file before the script stops with an error.
MAX_ATTEMPTS = 5

# CAL FIRE's public map server. All CAL FIRE layers come from here.
ARCGIS = "https://services1.arcgis.com/jUJYIo9tSA7EHvfZ/arcgis/rest/services"

# Several downloads can run at once. The lock makes sure two of them never
# write to the screen or to the manifest at the same moment.
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def log(msg):
    """Print one progress line with the current time."""
    with _lock:
        print(f"{datetime.now():%H:%M:%S}  {msg}", flush=True)


def fail(msg):
    """Report an error and stop the whole script."""
    log(f"FAILED: {msg}")
    raise SystemExit(1)


def record(source, path, url, nbytes, sha256, rows=""):
    """Add one line to the manifest for a file that downloaded correctly."""
    with _lock:
        is_new_manifest = not MANIFEST.exists()
        with MANIFEST.open("a", newline="") as f:
            w = csv.writer(f)
            if is_new_manifest:
                w.writerow(["source", "file", "url", "bytes", "sha256", "rows", "downloaded_utc"])
            w.writerow([source, str(path.relative_to(RAW)), url, nbytes, sha256, rows,
                        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")])


def in_manifest(path):
    """Return True if this file already has a line in the manifest."""
    if not MANIFEST.exists():
        return False
    rel = str(path.relative_to(RAW))
    with MANIFEST.open() as f:
        return any(row["file"] == rel for row in csv.DictReader(f))


def zip_problem(path):
    """Test the content of a zip file. Returns "" if it is intact, or a message.

    A zip stores a checksum (CRC-32) for every file inside it. This test
    unpacks each inner file in memory and compares it with its checksum. It
    proves the content is intact from the first byte to the last, which a size
    check cannot do. It matters most for files that were resumed after a drop.

    Python cannot read one rare zip compression type ("Deflate64"). For that
    case the macOS "unzip -t" command runs the same test.
    """
    try:
        with zipfile.ZipFile(path) as z:
            bad_member = z.testzip()            # name of the first damaged inner file, or None
        return f"damaged inner file {bad_member}" if bad_member else ""
    except NotImplementedError:
        result = subprocess.run(["unzip", "-tqq", str(path)], capture_output=True, text=True)
        return "" if result.returncode == 0 else f"unzip -t reported: {result.stdout[-200:]}{result.stderr[-200:]}"
    except zipfile.BadZipFile as e:
        return f"not a valid zip file: {e}"


def netcdf_problem(path):
    """Test the content of a gridMET weather file. Returns "" if it is complete.

    A complete file opens without error and holds one layer per day of its
    year (365, or 366 in a leap year) on the full US grid of 585 rows by
    1,386 columns. A file that was cut short does not open. A file with
    missing days fails the day count. The year is read from the file name,
    for example "erc_2020.nc".
    """
    year = int(path.stem.split("_")[-1])
    expected_days = 366 if calendar.isleap(year) else 365
    try:
        with netCDF4.Dataset(path) as nc:
            shape = {name: len(dim) for name, dim in nc.dimensions.items()}
    except OSError as e:
        return f"cannot be opened: {e}"
    if shape.get("lat") != 585 or shape.get("lon") != 1386:
        return f"unexpected grid size {shape}"
    if shape.get("day") != expected_days:
        return f"holds {shape.get('day')} days, expected {expected_days}"
    return ""


def sha256_of(path):
    """Compute the SHA-256 checksum of a file on disk."""
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            checksum.update(chunk)
    return checksum.hexdigest()


# ---------------------------------------------------------------------------
# Download one ordinary file
# ---------------------------------------------------------------------------
def fetch(source, url, folder, name=None, count_rows=False):
    """Download one file into data/raw/<folder>/ and check its size.

    source      short label for the manifest, for example "gridmet"
    url         where the file is
    folder      subfolder of data/raw/ to save into
    name        file name to save as. Default: the name in the final URL.
                (Geofabrik redirects "california-latest" to a dated file name.
                Keeping the dated name records which road snapshot we hold.)
    count_rows  for CSV files: count the data rows

    If the connection drops, the next attempt RESUMES from the bytes already
    saved in the ".part" file. It does not start again from zero. This matters
    for the multi-GB files. A ".part" file left by an earlier run is resumed
    in the same way.

    Returns the path of the saved file. Stops the script on failure.
    """
    dest_dir = RAW / folder
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Try up to MAX_ATTEMPTS times, because long downloads sometimes drop.
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            # 1. Ask the server for the file's final address and size.
            #    (A HEAD request returns this information without the file.)
            head = requests.head(url, headers=HEADERS, allow_redirects=True, timeout=120)
            if head.status_code != 200:
                fail(f"{url} returned status {head.status_code}")
            final_url = head.url
            expected = int(head.headers.get("content-length", -1))   # -1 means "not stated"
            dest = dest_dir / (name or final_url.split("/")[-1].split("?")[0])
            part = dest.with_name(dest.name + ".part")

            # 2. Skip the file if we already hold a complete, recorded copy.
            if dest.exists() and in_manifest(dest) and dest.stat().st_size == expected:
                log(f"skip   {dest.relative_to(RAW)} (already complete)")
                return dest

            # 3. How many bytes do we already have from an earlier attempt?
            have = part.stat().st_size if part.exists() else 0
            if expected >= 0 and have > expected:   # a leftover that cannot be this file
                part.unlink()
                have = 0

            # 4. Request the file. With bytes in hand, ask only for the rest
            #    ("Range" header). stream=True reads the file piece by piece,
            #    so a 3 GB file never has to fit in memory.
            if have < expected or expected < 0:
                request_headers = dict(HEADERS)
                if have:
                    request_headers["Range"] = f"bytes={have}-"
                with requests.get(final_url, headers=request_headers, stream=True, timeout=120) as r:
                    if have and r.status_code == 206:        # 206 = "here is the rest"
                        # Check the join point. The server states which bytes it
                        # sends, as "bytes <start>-<end>/<total>". The start must
                        # be exactly the number of bytes we hold, and the total
                        # must be the expected size. If not, the pieces would not
                        # fit together, so we discard the partial file.
                        stated = r.headers.get("content-range", "")
                        if stated.split("-")[0] != f"bytes {have}" or not stated.endswith(f"/{expected}"):
                            part.unlink()
                            raise IOError(f"resume refused: have {have} bytes, server answered '{stated}'")
                        log(f"resume {dest.relative_to(RAW)} from {have / 1e6:,.1f} MB")
                        mode = "ab"                           # add to the end of the .part file
                    elif r.status_code == 200:                # 200 = "here is the whole file"
                        mode = "wb"                           # start the .part file again
                    else:
                        fail(f"{final_url} returned status {r.status_code}")
                    with part.open(mode) as f:
                        for chunk in r.iter_content(chunk_size=1 << 20):   # 1 MB pieces
                            f.write(chunk)

            # 5. Size check: a mismatch means the download is not complete.
            #    The .part file stays in place so the next attempt can resume.
            nbytes = part.stat().st_size
            if expected >= 0 and nbytes != expected:
                raise IOError(f"incomplete: have {nbytes} bytes, server said {expected}")

            # 6. Read the finished file once from disk to compute its checksum
            #    and (optionally) count its lines. Reading from disk means the
            #    checksum covers the whole file, including resumed parts.
            checksum, newlines = hashlib.sha256(), 0
            with part.open("rb") as f:
                while chunk := f.read(1 << 22):
                    checksum.update(chunk)
                    if count_rows:
                        newlines += chunk.count(b"\n")

            # 7. Content check for zip files (see zip_problem below). A size
            #    match alone does not prove the bytes are right.
            if dest.suffix == ".zip":
                problem = zip_problem(part)
                if problem:
                    part.unlink()   # the content is damaged: start this file again
                    raise IOError(f"zip content check failed: {problem}")

            # 8. The file is complete. Give it its real name and record it.
            part.replace(dest)
            data_rows = newlines - 1 if count_rows else ""   # minus 1 for the header line
            record(source, dest, final_url, nbytes, checksum.hexdigest(), data_rows)
            extra = f", {data_rows:,} data rows" if count_rows else ""
            log(f"done   {dest.relative_to(RAW)}  {nbytes / 1e6:,.1f} MB{extra}")
            return dest

        except (requests.RequestException, IOError) as e:
            log(f"retry {attempt}/{MAX_ATTEMPTS} for {url}: {str(e)[:150]}")
            time.sleep(10 * attempt)   # wait a little longer before each new try

    fail(f"{url} did not download after {MAX_ATTEMPTS} attempts")


# ---------------------------------------------------------------------------
# Download one map layer from CAL FIRE's map server
# ---------------------------------------------------------------------------
def fetch_arcgis_layer(source, layer_url, folder, name, page=1000):
    """Download every record of a map layer and save it as one GeoJSON file.

    A map server does not offer a single file. It answers queries, at most
    `page` records per query. So this function:
      1. asks the server how many records the layer has,
      2. requests the records page by page, in a fixed order,
      3. stops with an error if the number received differs from step 1.

    Coordinates are requested as latitude / longitude (WGS84, code 4326).
    """
    dest_dir = RAW / folder
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name
    query_url = layer_url + "/query"

    # 1. How many records does the server hold?
    r = requests.get(query_url, params={"where": "1=1", "returnCountOnly": "true", "f": "json"},
                     headers=HEADERS, timeout=120)
    total = r.json().get("count")
    if total is None:
        fail(f"{layer_url} did not return a record count: {r.text[:200]}")

    if dest.exists() and in_manifest(dest):
        log(f"skip   {dest.relative_to(RAW)} (already complete)")
        return dest

    # 2. Request the records page by page. Sorting by OBJECTID keeps the order
    #    stable, so no record is skipped or repeated between pages.
    features, offset = [], 0
    while offset < total:
        r = requests.get(query_url, headers=HEADERS, timeout=300, params={
            "where": "1=1",            # no filter: all records
            "outFields": "*",          # all columns
            "outSR": 4326,             # latitude / longitude
            "f": "geojson",
            "orderByFields": "OBJECTID",
            "resultOffset": offset,
            "resultRecordCount": page})
        got = r.json().get("features") if r.status_code == 200 else None
        if not got:
            fail(f"{layer_url} returned no features at offset {offset}: {r.text[:200]}")
        features.extend(got)
        offset += len(got)
        log(f"       {name}: {offset:,} of {total:,} records")

    # 3. Completeness check.
    if len(features) != total:
        fail(f"{name}: got {len(features)} records, server said {total}")

    data = json.dumps({"type": "FeatureCollection", "features": features}).encode()
    dest.write_bytes(data)
    record(source, dest, layer_url, len(data), hashlib.sha256(data).hexdigest(), total)
    log(f"done   {dest.relative_to(RAW)}  {len(data) / 1e6:,.1f} MB, {total:,} records")
    return dest


# ---------------------------------------------------------------------------
# The three download groups
# ---------------------------------------------------------------------------
def core():
    """Small files that the label work (phase 2) needs first."""
    # Satellite fire detections. These yearly files hold S-NPP detections only,
    # which is what the project requires: later satellites (NOAA-20, NOAA-21)
    # would add detections in recent years for reasons unrelated to fire.
    # The files cover the whole US. Later steps keep California only.
    for y in YEARS:
        fetch("firms_viirs_snpp",
              f"https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{y}/viirs-snpp_{y}_United_States.csv",
              "firms", count_rows=True)

    # Official fire records, used to validate the satellite labels (2012-2020).
    fetch("fpa_fod",
          "https://www.fs.usda.gov/rds/archive/products/RDS-2013-0009.6/RDS-2013-0009.6_Data_Format4_SQLITE.zip",
          "fpa_fod")

    # State outlines. Step 02 uses California's outline to choose grid cells.
    fetch("census_state", "https://www2.census.gov/geo/tiger/TIGER2020/STATE/tl_2020_us_state.zip", "census")

    # Fire stations (fixed coverage) and the State Responsibility Area polygons
    # (which land CAL FIRE is responsible for).
    fetch_arcgis_layer("calfire_facilities",
                       f"{ARCGIS}/CAL_FIRE_Facilities_for_Wildland_Fire_Protection_-_Public_View/FeatureServer/0",
                       "calfire", "facilities.geojson")
    fetch_arcgis_layer("calfire_sra", f"{ARCGIS}/State_Responsibility_Area/FeatureServer/0",
                       "calfire", "sra.geojson")

    # Outlines of prescribed fires and pile burns, with start and end dates.
    # Step 06 uses them to flag satellite events that are planned burns.
    # The publisher states that this layer is NOT complete for all agencies.
    # It holds no private burn permits. See docs/Known Limitations - Labels.md.
    # Smaller pages than the default, because each record carries a detailed outline.
    fetch_arcgis_layer("calfire_rxburn", f"{ARCGIS}/California_Prescribed_Fire_Perimeters_Public/FeatureServer/0",
                       "calfire", "prescribed_fires.geojson", page=500)

    # CAL FIRE administrative units: 21 units and 6 contract counties. They
    # cover the whole state. The project builds and tests its pilot in one
    # unit before it runs statewide (teaching team feedback, 2026-11-13).
    fetch_arcgis_layer("calfire_units", f"{ARCGIS}/cdfadmin19_1/FeatureServer/0",
                       "calfire", "admin_units.geojson", page=10)


def other():
    """Large single files: housing, roads and fuel."""
    # Census blocks with 2020 housing unit counts (the "homes at risk" weights).
    fetch("census_blocks", "https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20/tl_2020_06_tabblock20.zip", "census")
    # Road network, used to compute drive times from staging sites to cells.
    fetch("osm_roads", "https://download.geofabrik.de/north-america/us/california-latest.osm.pbf", "osm")
    # Fuel model and vegetation type at 30 m. National files. See the note on
    # the 2016 version at the top of this script.
    fetch("landfire_fbfm40", "https://landfire.gov/data-downloads/CONUS_LF2016/LF2016_FBFM40_CONUS.zip", "landfire")
    fetch("landfire_evt", "https://landfire.gov/data-downloads/CONUS_LF2016/LF2016_EVT_CONUS.zip", "landfire")


def gridmet():
    """Daily weather: one file per variable and year (10 x 14 = 140 files).

    The files cover the whole continental US. Later steps cut out California
    when they read each file.

    The gridMET server is slow (about 1 MB per second in total on 2026-11-12),
    so this group takes several hours. Several files download at the same time.
    "erc" goes first because step 02 needs one erc file to build the grid.
    """
    variables_in_order = ["erc"] + [v for v in GRIDMET_VARS if v != "erc"]
    jobs = [(v, y) for v in variables_in_order for y in YEARS]
    with ThreadPoolExecutor(max_workers=GRIDMET_PARALLEL) as pool:
        futures = [pool.submit(fetch, "gridmet",
                               f"https://www.northwestknowledge.net/metdata/data/{v}_{y}.nc", f"gridmet/{v}")
                   for v, y in jobs]
        # Wait for every download. If one failed, this raises its error here.
        for future in futures:
            future.result()


# ---------------------------------------------------------------------------
# Verify: recheck every downloaded file
# ---------------------------------------------------------------------------
def verify():
    """Recheck every file in the manifest. Downloads nothing. Changes nothing.

    For each file, up to five checks:
      1. on disk     the file exists
      2. size        its size equals the size recorded in the manifest
      3. server      its size equals the size the server reports today
                     (skipped for map layers, which have no fixed file size)
      4. checksum    its SHA-256 equals the one recorded at download time,
                     so the file has not changed since
      5. content     for zip files: every inner file passes its CRC-32 test
                     for the road file: its MD5 equals the one Geofabrik publishes
                     for weather files: the file opens and holds every day of
                     its year on the full grid

    Checks 2 and 3 answer "is anything missing?". Check 5 answers "is the
    content right?", and it does not depend on anything this script recorded.
    Stops with an error if any file fails.
    """
    with MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    failures = 0
    for row in rows:
        path, problems, content = RAW / row["file"], [], "-"
        if not path.exists():
            problems.append("missing from disk")
        else:
            size = path.stat().st_size
            if size != int(row["bytes"]):
                problems.append(f"size {size} differs from manifest {row['bytes']}")
            if "/arcgis/" not in row["url"]:
                head = requests.head(row["url"], headers=HEADERS, allow_redirects=True, timeout=120)
                server_size = int(head.headers.get("content-length", -1))
                if head.status_code != 200 or server_size != size:
                    problems.append(f"size {size} differs from server {server_size} (status {head.status_code})")
            if sha256_of(path) != row["sha256"]:
                problems.append("checksum differs from manifest")
            if path.suffix == ".zip":
                problem = zip_problem(path)
                content = "zip CRC ok" if not problem else "zip CRC FAILED"
                if problem:
                    problems.append(problem)
            elif path.suffix == ".nc":
                problem = netcdf_problem(path)
                content = "all days present" if not problem else "netCDF FAILED"
                if problem:
                    problems.append(problem)
            elif "geofabrik" in row["url"]:
                published = requests.get(row["url"] + ".md5", headers=HEADERS, timeout=120)
                md5 = hashlib.md5()
                with path.open("rb") as f:
                    while chunk := f.read(1 << 22):
                        md5.update(chunk)
                same = published.status_code == 200 and published.text.split()[0] == md5.hexdigest()
                content = "publisher MD5 ok" if same else "publisher MD5 FAILED"
                if not same:
                    problems.append("MD5 differs from the one Geofabrik publishes")
        failures += bool(problems)
        status = "OK    " if not problems else "FAILED"
        log(f"{status} {row['file']:<52s} {int(row['bytes']) / 1e6:>9,.1f} MB  {content}"
            + ("  <-- " + "; ".join(problems) if problems else ""))
    log(f"Verified {len(rows)} files: {len(rows) - failures} OK, {failures} failed.")
    if failures:
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Entry point: read the group name from the command line and run it
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    group = sys.argv[1] if len(sys.argv) > 1 else ""
    if group == "verify":
        verify()
        raise SystemExit(0)
    if group not in ("core", "other", "gridmet", "all"):
        raise SystemExit(__doc__)   # no valid group given: print the help text above

    RAW.mkdir(parents=True, exist_ok=True)
    start = time.time()
    if group in ("core", "all"):
        core()
    if group in ("other", "all"):
        other()
    if group in ("gridmet", "all"):
        gridmet()

    # Closing summary: total files and size recorded so far.
    with MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    total_bytes = sum(int(row["bytes"]) for row in rows)
    log(f"Manifest now lists {len(rows)} files, {total_bytes / 1e9:,.2f} GB. "
        f"This run took {(time.time() - start) / 60:,.1f} minutes.")
