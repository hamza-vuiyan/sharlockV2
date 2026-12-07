"""Download the manifest's PNGs from the Stanford CheXpert Plus v1.0 file index."""

import base64
import csv
import hashlib
import json
import os
import re
import secrets
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "data/processed/chexpert_plus_pilot_manifest.csv"
DEST = PROJECT_ROOT / "dataset/pilot_png"
HOST = "https://redivis.com"
API = HOST + "/api/v1"
TABLE = "aimi.chexpert_plus:5yyj:v1_0.png_train:s6cj"
JPG = re.compile(r"train/(patient[0-9]+)/(study[0-9]+)/(view[0-9]+_frontal)\.jpg")
# Match whole identifier components in directory paths or flattened PNG names.
PNG = re.compile(
    r"(?:^|[/_\\-])(patient[0-9]+)[/_\\-](study[0-9]+)[/_\\-]"
    r"(view[0-9]+_(?:frontal|lateral))\.png$", re.IGNORECASE
)


def authenticate(session):
    token = os.environ.get("REDIVIS_API_TOKEN")
    if not token:
        verifier = secrets.token_urlsafe(48)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        response = session.post(HOST + "/oauth/device_authorization", json={
            "scope": "data.data", "code_challenge": challenge.rstrip(b"=").decode(),
            "code_challenge_method": "S256",
        }, timeout=30)
        response.raise_for_status()
        device = response.json()
        print("Sign in locally at", device["verification_uri_complete"], flush=True)
        interval = device.get("interval") or 5
        deadline = time.monotonic() + (device.get("expires_in") or 600)
        while time.monotonic() < deadline:
            time.sleep(interval)
            response = session.post(HOST + "/oauth/token", data={
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                "device_code": device["device_code"], "code_verifier": verifier,
            }, timeout=30)
            if response.ok:
                token = response.json()["access_token"]
                break
            error = response.json().get("error")
            if error == "slow_down":
                interval += 5
            elif error != "authorization_pending":
                raise RuntimeError(f"Redivis sign-in ended: {error}")
        if not token:
            raise RuntimeError("Sign-in expired. Rerun to get a fresh local sign-in link.")
    session.headers.update({"Authorization": f"Bearer {token}"})


def read_manifest():
    rows = Counter()
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            path = row["path_to_image"]
            match = JPG.fullmatch(path)
            if (not match or row["split"] != "train"
                    or match.groups()[:2] != (row["patient_id"], row["study_id"])):
                raise ValueError(f"Unexpected manifest identifiers: {path}")
            rows[path] += 1
    if (len(rows), rows.total()) != (594, 600):
        raise ValueError("Expected the audited 594 paths and 600 manifest rows.")
    return rows


def match_index(session, paths):
    wanted = {JPG.fullmatch(path).groups(): path for path in paths}
    matches = defaultdict(list)
    table_url = f"{API}/tables/{TABLE}"
    metadata = session.get(table_url, timeout=30)
    metadata.raise_for_status()
    expected = metadata.json()["numRows"]
    count = recognized = 0
    params = {"format": "jsonl", "selectedVariables": "file_name,file_id,size,md5_hash"}
    with session.get(table_url + "/rows", params=params, stream=True, timeout=90) as res:
        res.raise_for_status()
        for line in res.iter_lines(chunk_size=65536):
            if not line:
                continue
            record = json.loads(line)
            count += 1
            match = PNG.search(record["file_name"])
            if match:
                recognized += 1
                key = tuple(part.lower() for part in match.groups())
                if key in wanted:
                    matches[wanted[key]].append(record)
    if count != expected:
        raise RuntimeError(f"Incomplete PNG index: read {count} of {expected} entries.")
    if recognized != count:
        print(f"Recognized patient/study/view names for {recognized}/{count} index entries.")
        raise RuntimeError("Index contains unrecognized names. Inspect their layout before matching.")
    return matches


def verify_file(path, record):
    if path.stat().st_size != int(record["size"]):
        raise ValueError("size differs from the Redivis index")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").digest()
    if base64.b64encode(digest).decode() != record["md5_hash"]:
        raise ValueError("checksum differs from the Redivis index")
    with Image.open(path, formats=["PNG"]) as image:
        image.verify()
    with Image.open(path, formats=["PNG"]) as image:
        image.load()
        return image.size


def fetch(session, jpg, record):
    local = DEST / Path(jpg).with_suffix(".png")
    if local.is_file():
        try:
            return verify_file(local, record)
        except (OSError, ValueError, SyntaxError):
            pass
    local.parent.mkdir(parents=True, exist_ok=True)
    url = f"{API}/rawFiles/{quote(record['file_id'], safe='')}"
    with NamedTemporaryFile(dir=local.parent, suffix=".part", delete=False) as stream:
        temp = Path(stream.name)
    try:
        with session.get(url, stream=True, timeout=90) as res:
            res.raise_for_status()
            with temp.open("wb") as stream:
                for chunk in res.iter_content(chunk_size=262144):
                    stream.write(chunk)
        dimensions = verify_file(temp, record)
        temp.replace(local)
        return dimensions
    finally:
        temp.unlink(missing_ok=True)


def main():
    rows = read_manifest()
    with requests.Session() as session:
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods={"GET"})
        session.mount("https://", HTTPAdapter(max_retries=retry))
        authenticate(session)
        matches = match_index(session, rows)
        first = next(iter(rows))
        for path in rows:
            candidates = matches[path]
            if not candidates:
                print("Missing:", path)
            elif len(candidates) > 1:
                print("Ambiguous:", path, [r["file_name"] for r in candidates])
        if len(matches[first]) != 1:
            raise RuntimeError(f"First image has {len(matches[first])} matches: {first}")
        record = matches[first][0]
        print(f"First unique match: {first} -> {record['file_name']}", flush=True)
        dimensions = fetch(session, first, record)
        print(f"First PNG decoded: {dimensions[0]} x {dimensions[1]}", flush=True)
        for path in rows:
            if path == first or len(matches[path]) != 1:
                continue
            try:
                fetch(session, path, matches[path][0])
            except requests.HTTPError as error:
                if error.response.status_code in (401, 403):
                    raise
                print(f"Download failed: {path} (HTTP {error.response.status_code})")
            except (OSError, ValueError, SyntaxError) as error:
                print(f"Download failed: {path} ({type(error).__name__})")

    verified = set()
    for path in rows:
        if len(matches[path]) == 1:
            try:
                verify_file(DEST / Path(path).with_suffix(".png"), matches[path][0])
                verified.add(path)
            except (OSError, ValueError, SyntaxError) as error:
                print(f"Unverified local image: {path} ({type(error).__name__})")
    print(f"Verified PNGs: {len(verified)}/{len(rows)}")
    print(f"Resolved manifest rows: {sum(rows[path] for path in verified)}/{rows.total()}")
    return int(len(verified) != len(rows))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except requests.HTTPError as error:
        sys.exit(f"Redivis returned HTTP {error.response.status_code}: {error.response.reason}")
    except RuntimeError as error:
        sys.exit(str(error))
