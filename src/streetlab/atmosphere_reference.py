"""Small CAMS EAC4 subsets, with provenance and resumable, sequential acquisition.

Planning, setup checks and cached reads are offline. This module does not set sky
parameters: optical depth / total column ozone are not Blender density multipliers.
"""
import argparse
from contextlib import closing
from datetime import date as Date, datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import secrets
import sqlite3
import sys
import threading
import time
import zipfile

from streetlab.paths import ROOT
from streetlab.solar_math import get_zone, validate_coordinates
from streetlab.time_selection import _local_time

ENDPOINT = "https://ads.atmosphere.copernicus.eu/api"
DATASET = "cams-global-reanalysis-eac4"
VARIABLES = ("total_aerosol_optical_depth_550nm", "total_column_ozone")
UTC = timezone.utc
# Mass of an O3 column of one Dobson unit, kg/m² (NASA/ECMWF convention).
KG_M2_PER_DU = 2.1415e-5
DATA_URL = "https://ads.atmosphere.copernicus.eu/datasets/" + DATASET
ATTRIBUTION = {
    "source": "Copernicus Atmosphere Monitoring Service (CAMS), ECMWF, EAC4",
    "url": DATA_URL + "?tab=overview", "doi": "10.24381/d58bbf47",
    "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "data_type": "reanalysis; observations assimilated into a numerical model",
    "processing": "nearest 0.75 degree grid point and nearest 3-hour UTC analysis; ozone mass column converted to DU",
}


HPC_DATASET = "hpc-llm-estimate"
DEFAULT_HPC_FALLBACK_MINUTES = 4
# Plausible physical bounds for a single-site estimate; replies outside are rejected.
AOD_RANGE = (0.01, 3.0)
OZONE_DU_RANGE = (180.0, 550.0)
HPC_INSTRUCTIONS = """You estimate two atmospheric column values for a sky renderer, standing in for the
CAMS EAC4 reanalysis when it is unavailable. Given a location, elevation and a UTC analysis time, return
your best estimate of what EAC4 would report at that grid point and time:
- aod550: total aerosol optical depth at 550 nm (dimensionless). Consider season, region, typical
  urban/industrial, dust, smoke and marine aerosol, and elevation.
- total_column_ozone_du: total column ozone in Dobson units. Consider latitude and season.
Return ONLY one JSON object: {"aod550": number, "total_column_ozone_du": number, "basis": "one short sentence"}"""


class AtmosphereError(ValueError):
    """A user-facing, locally generated error safe to display without secrets."""


def _settings(path=None):
    config = json.loads(Path(path or ROOT / "config/atmosphere_reference.json").read_text(encoding="utf-8-sig"))
    if config.get("endpoint") != ENDPOINT or config.get("dataset") != DATASET:
        raise AtmosphereError("Only the official ADS endpoint and CAMS EAC4 dataset are supported")
    start, end = (Date.fromisoformat(config[key]) for key in ("available_start_date", "available_end_date"))
    if start < Date(2003, 1, 1) or end < start or end >= Date.today():
        raise AtmosphereError("Invalid published EAC4 availability dates")
    return config, start, end


def _grid_point(latitude, longitude):
    # Longitude is canonicalised so +180 and -180 reuse the same subset.
    lat = max(-90.0, min(90.0, math.floor(latitude / .75 + .5) * .75))
    lon = (math.floor(longitude / .75 + .5) * .75 + 180) % 360 - 180
    return lat, lon


def _request_key(request):
    payload = json.dumps({"dataset": DATASET, "request": request}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def plan_atmosphere(location, selected_datetime, *, reference_year=None, past_years=1, config_path=None):
    """Return a serialisable acquisition plan; no imports of SDKs, writes or network."""
    config, start, end = _settings(config_path)
    latitude, longitude = location["latitude"], location["longitude"]
    validate_coordinates(latitude, longitude)
    zone = get_zone(location["timezone"])
    when = datetime.fromisoformat(selected_datetime.replace("Z", "+00:00")) if isinstance(selected_datetime, str) else selected_datetime
    if not isinstance(when, datetime) or when.utcoffset() is None:
        raise AtmosphereError("A timezone-aware render datetime is required")
    local = when.astimezone(zone)
    year = config["default_reference_year"] if reference_year is None else reference_year
    if type(year) is not int or not start.year <= year <= end.year:
        raise AtmosphereError(f"Reference year must be in published EAC4 coverage: {start.year}..{end.year}")
    if type(past_years) is not int or not 1 <= past_years <= 20 or year - past_years + 1 < start.year:
        raise AtmosphereError("past_years must be 1..20 within published EAC4 coverage")
    lat, lon = _grid_point(latitude, longitude)
    # A narrow box enclosing a native grid point; no regridding is requested.
    area = [round(min(90, lat + .05), 6), round(max(-180, lon - .05), 6),
            round(max(-90, lat - .05), 6), round(min(180, lon + .05), 6)]
    items, skipped = [], []
    for source_year in range(year - past_years + 1, year + 1):
        try:
            day = Date(source_year, local.month, local.day)
            reference = _local_time(day, local.strftime("%H:%M:%S"), zone, local.fold) + timedelta(microseconds=local.microsecond)
            utc = reference.astimezone(UTC)
            base = utc.replace(hour=utc.hour // 3 * 3, minute=0, second=0, microsecond=0)
            source = base + timedelta(hours=3) if utc - base > timedelta(minutes=90) else base
            if not start <= source.date() <= end:
                raise AtmosphereError("Nearest UTC analysis falls outside published EAC4 coverage")
        except ValueError as error:
            if past_years == 1:
                raise AtmosphereError(f"Invalid reference date/time in {source_year}: {error}") from error
            skipped.append({"year": source_year, "reason": str(error)})
            continue
        request = {"variable": list(VARIABLES), "date": [source.date().isoformat()],
                   "time": [source.strftime("%H:%M")], "area": area, "data_format": "netcdf_zip"}
        items.append({"reference_year": source_year, "reference_local_datetime": reference.isoformat(),
                      "source_utc_datetime": source.isoformat(), "source_local_datetime": source.astimezone(zone).isoformat(),
                      "sample_offset_seconds": (source - utc).total_seconds(),
                      "expected_grid": {"latitude": lat, "longitude": lon},
                      "request": request, "cache_key": _request_key(request)})
    if not items:
        raise AtmosphereError("No valid reference dates in the requested years")
    return {"schema": "streetlab/atmosphere-plan/v1", "dataset": DATASET, "endpoint": ENDPOINT,
            "render_local_datetime": local.isoformat(), "location": dict(location),
            "reference_year": year, "past_years": past_years, "requests": items, "skipped_years": skipped,
            "maximum_new_data_requests": len(items), "availability": {"start": str(start), "end": str(end)},
            "sampling": "nearest native grid; nearest 3-hour UTC analysis, earlier at a time tie; no interpolation"}


def _env_values(path):
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, separator, value = line.strip().partition("=")
            if separator and name.strip() in {"CDSAPI_KEY", "CAMS_EAC4_LICENSE_ACCEPTED"}:
                values[name.strip()] = value.strip().strip("\"'")
    return values


def _credentials():
    values = _env_values(ROOT / ".env")
    key = os.environ.get("CDSAPI_KEY", "").strip() or values.get("CDSAPI_KEY", "").strip()
    if not key:
        path = Path(os.environ.get("CDSAPI_RC", str(Path.home() / ".cdsapirc")))
        if path.is_file():
            rc = {}
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                name, sep, value = line.partition(":")
                if sep:
                    rc[name.strip()] = value.strip().strip("\"'")
            if rc.get("url", "").rstrip("/") == ENDPOINT:
                key = rc.get("key", "")
    accepted = (os.environ.get("CAMS_EAC4_LICENSE_ACCEPTED") or values.get("CAMS_EAC4_LICENSE_ACCEPTED", "")).lower() == "true"
    return key, accepted


def setup_status():
    """Report booleans only, never tokens; do not call any remote endpoint."""
    import importlib.util
    key, accepted = _credentials()
    return {"api_key_present": bool(key), "manual_license_confirmation_present": accepted,
            "cdsapi_installed": importlib.util.find_spec("cdsapi") is not None,
            "netcdf4_installed": importlib.util.find_spec("netCDF4") is not None,
            "license_page": DATA_URL + "?tab=download",
            "note": "Local confirmation only; the service verifies actual account acceptance when retrieving data"}


def _new_client():
    key, accepted = _credentials()
    if not key or not accepted:
        raise AtmosphereError("ADSでEAC4の利用条件に手動同意し、.envにCDSAPI_KEYとCAMS_EAC4_LICENSE_ACCEPTED=trueを設定してください")
    if ":" in key:
        raise AtmosphereError("Use the current ADS personal access token, not a legacy uid:key")
    try:
        import cdsapi
        import netCDF4  # noqa: F401 -- fail before submission if the reader is absent
    except ImportError as error:
        raise AtmosphereError('Install the atmosphere extra: python -m pip install -e ".[atmosphere]"') from error
    # One HTTP attempt, sequential jobs, no automatic HTTP-error retry.
    # delete=False keeps server jobs available for resuming after interruption.
    return cdsapi.Client(url=ENDPOINT, key=key, quiet=True, debug=False, progress=False,
                         retry_max=1, sleep_max=30, timeout=60, delete=False, wait_until_complete=False,
                         info_callback=lambda *a, **k: None, warning_callback=lambda *a, **k: None,
                         error_callback=lambda *a, **k: None, debug_callback=lambda *a, **k: None)


def _netcdf_rows(payload, expected):
    """Read classic/NetCDF4 bytes; validate units, coordinates and exact UTC time."""
    import netCDF4
    import numpy as np
    out = {}
    with netCDF4.Dataset("eac4-memory.nc", memory=payload) as dataset:
        variables = dataset.variables
        def coordinate(names):
            matches = [variables[name] for name in names if name in variables]
            if not matches:
                raise AtmosphereError(f"Missing NetCDF coordinate: {names[0]}")
            result = matches[0]
            if result.ndim != 1 or result.size == 0 or np.ma.getmaskarray(result[:]).any():
                raise AtmosphereError("Invalid NetCDF coordinate")
            return result
        latitude = coordinate(("latitude", "lat"))
        longitude = coordinate(("longitude", "lon"))
        clock = coordinate(("valid_time", "time"))
        if getattr(clock, "calendar", "standard") not in {"standard", "gregorian", "proleptic_gregorian"}:
            raise AtmosphereError("Unsupported NetCDF calendar")
        dates = netCDF4.num2date(clock[:], units=clock.units, calendar=getattr(clock, "calendar", "standard"),
                                only_use_cftime_datetimes=False, only_use_python_datetimes=True)
        target = datetime.fromisoformat(expected["source_utc_datetime"])
        time_indices = [index for index, value in enumerate(dates) if value.replace(tzinfo=UTC) == target]
        if len(time_indices) != 1:
            raise AtmosphereError("NetCDF does not contain exactly one requested UTC analysis")
        latitudes = np.asarray(latitude[:], dtype=float)
        longitudes = (np.asarray(longitude[:], dtype=float) + 180) % 360 - 180
        if not np.isfinite(latitudes).all() or not np.isfinite(longitudes).all():
            raise AtmosphereError("Non-finite NetCDF coordinates")
        grid = expected["expected_grid"]
        ilat = int(np.argmin(abs(latitudes - grid["latitude"])))
        ilon = int(np.argmin(abs((longitudes - grid["longitude"] + 180) % 360 - 180)))
        if abs(latitudes[ilat] - grid["latitude"]) > 1e-4 or abs((longitudes[ilon] - grid["longitude"] + 180) % 360 - 180) > 1e-4:
            raise AtmosphereError("Returned coordinates do not match the requested native EAC4 grid point")
        axes = {latitude.dimensions[0]: ilat, longitude.dimensions[0]: ilon, clock.dimensions[0]: time_indices[0]}
        for name, aliases in {"aod550": ("aod550", VARIABLES[0]), "total_column_ozone": ("gtco3", "tco3", VARIABLES[1])}.items():
            present = [alias for alias in aliases if alias in variables]
            if not present:
                continue  # ZIP can separate the two variables into different files.
            var = variables[present[0]]
            if not set(axes) <= set(var.dimensions):
                raise AtmosphereError("Atmospheric variable is missing time/latitude/longitude dimensions")
            indices = []
            for dimension in var.dimensions:
                if dimension in axes:
                    indices.append(axes[dimension])
                elif len(dataset.dimensions[dimension]) == 1:
                    indices.append(0)
                else:
                    raise AtmosphereError("Unexpected non-singleton dimension in EAC4 response")
            raw = var[tuple(indices)]
            if np.ma.is_masked(raw) or not math.isfinite(float(raw)) or float(raw) < 0:
                raise AtmosphereError(f"Missing or invalid EAC4 value: {name}")
            value = float(raw)
            units = getattr(var, "units", "").lower().replace(" ", "").replace("**", "^")
            if name == "aod550":
                if units not in {"1", "dimensionless", "~", "(0-1)"}:
                    raise AtmosphereError("Unexpected AOD units")
                out["aod550"] = value
            else:
                if units not in {"kgm^-2", "kgm-2", "kg/m^2", "kg/m2"}:
                    raise AtmosphereError("Expected ozone total-column mass in kg/m²")
                out["total_column_ozone_kg_m2"] = value
                out["total_column_ozone_du"] = value / KG_M2_PER_DU
        out["api_grid"] = {"latitude": float(latitudes[ilat]), "longitude": float(longitudes[ilon])}
    return out


def read_subset(path, expected):
    """Handle ADS ZIP with split variables, or a direct NetCDF, without extracting paths."""
    path = Path(path)
    if path.stat().st_size > 32 * 1024 * 1024:
        raise AtmosphereError("Subset exceeds this application's 32 MiB download bound")
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            members = [member for member in archive.infolist() if not member.is_dir()]
            if not members or len(members) > 8 or sum(member.file_size for member in members) > 32 * 1024 * 1024:
                raise AtmosphereError("Unexpected or oversized EAC4 archive")
            if any(not member.filename.lower().endswith((".nc", ".nc4", ".netcdf")) for member in members):
                raise AtmosphereError("Expected only NetCDF members in the EAC4 archive")
            rows = [_netcdf_rows(archive.read(member), expected) for member in members]
    else:
        rows = [_netcdf_rows(path.read_bytes(), expected)]
    merged = {}
    for row in rows:
        for key, value in row.items():
            if key in merged and merged[key] != value:
                raise AtmosphereError("Conflicting EAC4 values or coordinates across archive members")
            merged[key] = value
    if not {"aod550", "total_column_ozone_kg_m2", "total_column_ozone_du", "api_grid"} <= merged.keys():
        raise AtmosphereError("Both AOD550 and total column ozone are required")
    return {"source_utc_datetime": expected["source_utc_datetime"], **merged,
            "units": {"aod550": "1", "total_column_ozone_kg_m2": "kg/m²", "total_column_ozone_du": "DU"}}


def _atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _fetch_subset(item, cache_dir):
    """Serialize cache access and persist remote IDs before waiting/downloading.

    The SQLite write transaction also prevents two local processes from submitting
    the same request. A row with no remote ID after interruption requires review;
    do not resubmit an uncertain POST automatically.
    """
    folder = Path(cache_dir)
    folder.mkdir(parents=True, exist_ok=True)
    key = item["cache_key"]
    path = folder / (key + ".zip")
    manifest = folder / (key + ".json")
    with closing(sqlite3.connect(folder / "requests.sqlite3", timeout=5)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS jobs (key TEXT PRIMARY KEY, submitted REAL NOT NULL, remote_id TEXT)")
        db.execute("BEGIN IMMEDIATE")
        try:
            if path.is_file() and manifest.is_file():
                meta = json.loads(manifest.read_text(encoding="utf-8"))
                if meta["request"] != item["request"] or hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
                    raise AtmosphereError("EAC4 cache integrity check failed; original files retained for inspection")
                data = read_subset(path, item)
                return {"from_cache": True, "raw_file": str(path.resolve()), "fetched_at": meta["fetched_at"],
                        "remote_id": meta["remote_id"], "selected_sample": data}
            # Client construction verifies local credentials/dependencies before a submission.
            client = _new_client()
            stored = db.execute("SELECT remote_id FROM jobs WHERE key=?", (key,)).fetchone()
            if stored:
                if not stored[0]:
                    raise AtmosphereError("Previous submission outcome is uncertain. Check ADS Your requests and the local job ledger before resubmitting")
                remote = client.client.get_remote(stored[0])
            else:
                now = time.time()
                if db.execute("SELECT COUNT(*) FROM jobs WHERE submitted>?", (now - 86400,)).fetchone()[0] >= 20:
                    raise AtmosphereError("Local conservative limit: 20 new EAC4 submissions in 24 hours; use existing cache or wait")
                # Reserve durably before POST, so an interruption cannot silently duplicate it.
                db.execute("INSERT INTO jobs VALUES (?,?,NULL)", (key, now))
                db.commit()
                db.execute("BEGIN IMMEDIATE")
                remote = client.retrieve(DATASET, item["request"])
                db.execute("UPDATE jobs SET remote_id=? WHERE key=?", (remote.request_id, key))
                db.commit()
                db.execute("BEGIN IMMEDIATE")
            temporary = folder / (key + ".download.part")
            print(f"EAC4: {item['source_utc_datetime']}（処理待ち・ダウンロード）", file=sys.stderr)
            remote.download(str(temporary))
            data = read_subset(temporary, item)
            fetched = datetime.now(UTC).isoformat()
            temporary.replace(path)
            _atomic_json(manifest, {"dataset": DATASET, "request": item["request"], "remote_id": remote.request_id,
                                   "fetched_at": fetched, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                   "attribution": ATTRIBUTION})
            return {"from_cache": False, "raw_file": str(path.resolve()), "fetched_at": fetched,
                    "remote_id": remote.request_id, "selected_sample": data}
        finally:
            db.rollback()


def _fallback_minutes(config_path, override):
    config, _, _ = _settings(config_path)
    value = config.get("hpc_fallback_after_minutes", DEFAULT_HPC_FALLBACK_MINUTES) if override is None else override
    if value is None:
        return 0
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise AtmosphereError("hpc_fallback_after_minutes must be a nonnegative number (0 disables the HPC fallback)")
    return value


def _run_with_deadline(work, seconds):
    """Run work in a daemon thread; return (True, result) or (False, None) at the deadline.

    A timed-out ADS job keeps running in the background. If it finishes while the
    process is still alive, it fills the cache for the next run; if the process
    exits, the stored remote ID lets the next run resume the same job.
    """
    box = {}

    def target():
        try:
            box["result"] = work()
        except BaseException as error:  # re-raised in the caller's thread
            box["error"] = error

    thread = threading.Thread(target=target, name="eac4-fetch", daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        return False, None
    if "error" in box:
        raise box["error"]
    return True, box["result"]


def _parse_hpc_estimate(text):
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("Reply was not a JSON object") from error
    if not isinstance(data, dict):
        raise ValueError("Reply was not a JSON object")
    values = {}
    for name, (low, high) in (("aod550", AOD_RANGE), ("total_column_ozone_du", OZONE_DU_RANGE)):
        value = data.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be a number in {low}..{high}")
        values[name] = float(value)
    basis = data.get("basis")
    return values, basis if isinstance(basis, str) else None


def estimate_with_hpc(location, plan, *, env_file=None, model=None):
    """Ask the HPC LLM for AOD550 and total column ozone at the planned analysis."""
    from openai import OpenAI
    from streetlab.sky_cleanup import hpc_settings
    from streetlab.conversation import _complete

    item = next((row for row in plan["requests"] if row["reference_year"] == plan["reference_year"]), plan["requests"][-1])
    key, base, model = hpc_settings(env_file, model)
    question = {"location": {name: location.get(name) for name in ("name", "display_name", "country", "latitude",
                                                                    "longitude", "elevation", "timezone") if location.get(name) is not None},
                "render_local_datetime": plan["render_local_datetime"], "reference_year": item["reference_year"],
                "analysis_utc_datetime": item["source_utc_datetime"], "analysis_local_datetime": item["source_local_datetime"],
                "eac4_grid_point": item["expected_grid"]}
    request = [{"role": "system", "content": HPC_INSTRUCTIONS},
               {"role": "user", "content": json.dumps(question, ensure_ascii=False)}]
    with OpenAI(api_key=key, base_url=base, timeout=600, max_retries=2,
                default_headers={"User-Agent": "curl/8.5.0"}) as client:
        text = _complete(client, model, request)
        try:
            values, basis = _parse_hpc_estimate(text)
        except ValueError as problem:
            # Ask once to correct an out-of-range or malformed reply, then stop.
            request += [{"role": "assistant", "content": text},
                        {"role": "user", "content": f"Your JSON was rejected: {problem}. Return the corrected JSON object only."}]
            try:
                values, basis = _parse_hpc_estimate(_complete(client, model, request))
            except ValueError as again:
                raise AtmosphereError(f"HPCの大気推定値が不正です: {again}") from None
    sample = {"source_utc_datetime": item["source_utc_datetime"], "aod550": values["aod550"],
              "total_column_ozone_kg_m2": values["total_column_ozone_du"] * KG_M2_PER_DU,
              "total_column_ozone_du": values["total_column_ozone_du"], "api_grid": None,
              "units": {"aod550": "1", "total_column_ozone_kg_m2": "kg/m²", "total_column_ozone_du": "DU"}}
    return {**item, "from_cache": False, "estimated": True, "estimated_at": datetime.now(UTC).isoformat(),
            "basis": basis, "selected_sample": sample}, {"backend": "hpc", "model": model, "base_url": base}


def fetch_atmosphere(location, selected_datetime, *, reference_year=None, past_years=1,
                     sample_year=False, seed=None, config_path=None, cache_dir=None,
                     hpc_fallback_minutes=None, env_file=None):
    """Fetch one matched sample per year; retain both fields from the same analysis.

    If ADS has not delivered within hpc_fallback_minutes (config default 20; 0
    disables), the HPC LLM estimates both values and the result is recorded as an
    estimate (dataset "hpc-llm-estimate"), never as EAC4 data.
    """
    plan = plan_atmosphere(location, selected_datetime, reference_year=reference_year, past_years=past_years, config_path=config_path)
    if type(sample_year) is not bool or (seed is not None and type(seed) is not int):
        raise AtmosphereError("sample_year must be boolean and seed must be integer")
    minutes = _fallback_minutes(config_path, hpc_fallback_minutes)
    seed = seed if seed is not None else secrets.randbits(64) if sample_year else None
    cache = cache_dir or ROOT / "outputs/atmosphere_reference/cache"

    def collect():
        return [{**item, **_fetch_subset(item, cache)} for item in plan["requests"]]

    if minutes:
        finished, records = _run_with_deadline(collect, minutes * 60)
        if not finished:
            print(f"EAC4: {minutes:g}分以内に取得できなかったため、HPCでAOD550とオゾン全量を推定します", file=sys.stderr, flush=True)
            record, backend = estimate_with_hpc(location, plan, env_file=env_file)
            return {"schema": "streetlab/atmosphere-reference/v1", "dataset": HPC_DATASET, "location": dict(location),
                    "render_local_datetime": plan["render_local_datetime"], "reference_year": plan["reference_year"],
                    "past_years": past_years, "seed": None, "selection_method": "hpc_estimate_after_ads_timeout",
                    "selected_reference_year": record["reference_year"], "selected_sample": record["selected_sample"],
                    "selection_note": f"CAMS EAC4 (ADS) did not deliver within {minutes:g} minutes; values are an HPC LLM estimate, not reanalysis data",
                    "records": [record], "skipped_years": plan["skipped_years"], "estimator": backend,
                    "attribution": {"source": "HPC LLM estimate standing in for CAMS EAC4", "data_type": "model-generated estimate; not observations or reanalysis",
                                    "model": backend["model"]},
                    "blender_mapping": "not_calibrated; do not assign AOD or DU directly to sky density multipliers"}
    else:
        records = collect()
    selected = random.Random(seed).choice(records) if sample_year else next((row for row in records if row["reference_year"] == plan["reference_year"]), None)
    return {"schema": "streetlab/atmosphere-reference/v1", "dataset": DATASET, "location": dict(location),
            "render_local_datetime": plan["render_local_datetime"], "reference_year": plan["reference_year"],
            "past_years": past_years, "seed": seed,
            "selection_method": "random_reference_year" if sample_year else "fixed_reference_year",
            "selected_reference_year": selected["reference_year"] if selected else None,
            "selected_sample": selected["selected_sample"] if selected else None,
            "selection_note": None if selected else "Configured reference year has no valid matching analysis; choose another year explicitly",
            "records": records, "skipped_years": plan["skipped_years"], "attribution": ATTRIBUTION,
            "blender_mapping": "not_calibrated; do not assign AOD or DU directly to sky density multipliers"}


def main(argv=None):
    parser = argparse.ArgumentParser(description="CAMS EAC4のAOD550・オゾン全量を取得。既定2025年。")
    parser.add_argument("--date", help="描画日付 YYYY-MM-DD")
    parser.add_argument("--time", help="描画の現地時刻 HH:MM[:SS]")
    parser.add_argument("--fold", type=int, choices=(0, 1))
    parser.add_argument("--from-time", type=Path, help="保存済みtime結果JSON")
    parser.add_argument("--from-weather", type=Path, help="weather結果JSONの採用年・日時・地点を引き継ぐ")
    parser.add_argument("--reference-year", type=int)
    parser.add_argument("--past-years", type=int, default=1, help="同じ月日の1〜20年")
    parser.add_argument("--sample-year", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--latitude", type=float)
    parser.add_argument("--longitude", type=float)
    parser.add_argument("--timezone")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--hpc-fallback-minutes", type=float, help="ADSがこの分数で返らなければHPCで推定（既定は設定の4分、0で無効）")
    parser.add_argument("--dry-run", action="store_true", help="計画のみ。API呼び出し・ファイル作成なし")
    parser.add_argument("--check-setup", action="store_true", help="認証・依存関係の有無のみ確認。通信なし")
    args = parser.parse_args(argv)
    try:
        if args.check_setup:
            print(json.dumps(setup_status(), ensure_ascii=False, indent=2))
            return 0
        if args.from_time and args.from_weather:
            raise AtmosphereError("Choose either --from-time or --from-weather")
        if args.from_time or args.from_weather:
            if any(value is not None for value in (args.date, args.time, args.latitude, args.longitude, args.timezone, args.fold)):
                raise AtmosphereError("Saved input cannot be combined with date/time/location overrides")
            saved = json.loads((args.from_time or args.from_weather).read_text(encoding="utf-8-sig"))
            location = saved["location"]
            when = datetime.fromisoformat(saved["local_datetime"] if args.from_time else saved["render_local_datetime"])
            if args.from_weather:
                if args.reference_year is not None or args.past_years != 1 or args.sample_year or args.seed is not None:
                    raise AtmosphereError("--from-weather uses the weather result's selected year; do not override year selection")
                if type(saved.get("selected_reference_year")) is not int:
                    raise AtmosphereError("Weather result has no selected reference year")
                args.reference_year = saved["selected_reference_year"]
        else:
            if not args.date or not args.time:
                raise AtmosphereError("Specify --date and --time, --from-time, or --from-weather")
            overrides = {key: getattr(args, key) for key in ("latitude", "longitude", "timezone") if getattr(args, key) is not None}
            if overrides and len(overrides) != 3:
                raise AtmosphereError("Specify latitude, longitude and timezone together")
            location = overrides or json.loads((ROOT / "config/time_selection.json").read_text(encoding="utf-8-sig"))["default_location"]
            when = _local_time(Date.fromisoformat(args.date), args.time, get_zone(location["timezone"]), args.fold)
        options = {"reference_year": args.reference_year, "past_years": args.past_years, "config_path": args.config}
        if args.dry_run:
            print(json.dumps(plan_atmosphere(location, when, **options), ensure_ascii=False, indent=2))
            return 0
        output = args.output or ROOT / "outputs/atmosphere_reference" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ") + ".json")
        if output.exists():
            raise AtmosphereError("Output already exists; choose a new filename")
        result = fetch_atmosphere(location, when, sample_year=args.sample_year, seed=args.seed, cache_dir=args.cache_dir,
                                  hpc_fallback_minutes=args.hpc_fallback_minutes, **options)
        output.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        with output.open("x", encoding="utf-8") as handle:
            handle.write(text + "\n")
        print(text)
        print(f"保存先: {output.resolve()}", file=sys.stderr)
        return 0
    except Exception as error:
        # SDK exceptions may contain a token or signed download URL. Report no raw SDK errors.
        if isinstance(error, AtmosphereError):
            message = str(error)
        else:
            message = "入出力・データ形式・接続を確認してください。認証情報は表示しません。"
        print(f"大気データ取得を停止しました: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
