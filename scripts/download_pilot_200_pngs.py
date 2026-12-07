"""Download and verify the final SHARLOCK 200-image CheXpert Plus pilot."""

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
MANIFEST = PROJECT_ROOT / "data/processed/pilot_200_manifest.csv"
DOWNLOAD_LIST = PROJECT_ROOT / "data/processed/pilot_200_download_list.csv"
DESTINATION = PROJECT_ROOT / "dataset/pilot_png"

HOST = "https://redivis.com"
API = f"{HOST}/api/v1"
TABLE = "aimi.chexpert_plus:5yyj:v1_0.png_train:s6cj"

JPG_PATH = re.compile(
    r"train/(patient[0-9]+)/(study[0-9]+)/(view[0-9]+_frontal)\.jpg"
)
PNG_INDEX_PATH = re.compile(
    r"(?:^|[/_\\-])(patient[0-9]+)[/_\\-](study[0-9]+)[/_\\-]"
    r"(view[0-9]+_(?:frontal|lateral))\.png$",
    re.IGNORECASE,
)


def authenticate(session):
    token = os.environ.get("REDIVIS_API_TOKEN")
    if not token:
        verifier = secrets.token_urlsafe(48)
        challenge = base64.urlsafe_b64encode(
            hashlib.sha256(verifier.encode()).digest()
        ).rstrip(b"=").decode()

        response = session.post(
            f"{HOST}/oauth/device_authorization",
            json={
                "scope": "data.data",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            },
            timeout=30,
        )
        response.raise_for_status()
        device = response.json()

        print("Sign in locally at:", device["verification_uri_complete"], flush=True)

        interval = device.get("interval", 5)
        deadline = time.monotonic() + device.get("expires_in", 600)
        token = None

        while time.monotonic() < deadline:
            time.sleep(interval)
            response = session.post(
                f"{HOST}/oauth/token",
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "device_code": device["device_code"],
                    "code_verifier": verifier,
                },
                timeout=30,
            )

            if response.ok:
                token = response.json()["access_token"]
                break

            error = response.json().get("error")
            if error == "slow_down":
                interval += 5
            elif error != "authorization_pending":
                raise RuntimeError(f"Redivis sign-in ended: {error}")

        if not token:
            raise RuntimeError(
                "Redivis sign-in expired. Run the script again for a new link."
            )

    session.headers.update({"Authorization": f"Bearer {token}"})


def read_paths(csv_path):
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "path_to_image" not in reader.fieldnames:
            raise ValueError(f"{csv_path.name} must contain a path_to_image column.")

        return [row["path_to_image"].strip() for row in reader if row["path_to_image"]]


def read_manifest():
    with MANIFEST.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))

    if len(rows) != 200:
        raise ValueError(f"Expected 200 manifest rows, found {len(rows)}.")

    paths = []
    for row in rows:
        path = row["path_to_image"].strip()
        match = JPG_PATH.fullmatch(path)
        if not match:
            raise ValueError(f"Unexpected manifest path: {path}")
        if row.get("patient_id") != match.group(1):
            raise ValueError(f"Patient ID does not match path: {path}")
        if row.get("study_id") != match.group(2):
            raise ValueError(f"Study ID does not match path: {path}")

        paths.append(path)

    if len(set(paths)) != 200:
        raise ValueError("Manifest must contain exactly 200 unique image paths.")

    return rows, paths


def read_download_list(manifest_paths):
    paths = read_paths(DOWNLOAD_LIST)
    if len(paths) != 110 or len(set(paths)) != 110:
        raise ValueError(
            f"Expected 110 unique paths in download list, found {len(set(paths))}."
        )

    outside_manifest = set(paths) - set(manifest_paths)
    if outside_manifest:
        raise ValueError(
            f"{len(outside_manifest)} download-list paths are absent from the manifest."
        )

    return set(paths)


def match_index(session, wanted_paths):
    wanted = {
        tuple(part.lower() for part in JPG_PATH.fullmatch(path).groups()): path
        for path in wanted_paths
    }
    matches = defaultdict(list)

    table_url = f"{API}/tables/{TABLE}"
    metadata_response = session.get(table_url, timeout=30)
    metadata_response.raise_for_status()
    expected_rows = metadata_response.json()["numRows"]

    params = {
        "format": "jsonl",
        "selectedVariables": "file_name,file_id,size,md5_hash",
    }

    count = 0
    recognized = 0
    with session.get(
        f"{table_url}/rows", params=params, stream=True, timeout=90
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=65536):
            if not line:
                continue

            record = json.loads(line)
            count += 1
            match = PNG_INDEX_PATH.search(record["file_name"])
            if not match:
                continue

            recognized += 1
            key = tuple(part.lower() for part in match.groups())
            if key in wanted:
                matches[wanted[key]].append(record)

    if count != expected_rows:
        raise RuntimeError(
            f"Incomplete PNG index: read {count} of {expected_rows} entries."
        )
    if recognized != count:
        raise RuntimeError(
            f"Could identify paths for only {recognized}/{count} PNG index entries."
        )

    return matches


def verify_png(path, record):
    if path.stat().st_size != int(record["size"]):
        raise ValueError("File size differs from the Redivis index.")

    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").digest()

    if base64.b64encode(digest).decode() != record["md5_hash"]:
        raise ValueError("MD5 checksum differs from the Redivis index.")

    with Image.open(path, formats=["PNG"]) as image:
        image.verify()

    with Image.open(path, formats=["PNG"]) as image:
        image.load()
        return image.size


def download_png(session, image_path, record):
    local_path = DESTINATION / Path(image_path).with_suffix(".png")

    if local_path.is_file():
        try:
            return verify_png(local_path, record), False
        except (OSError, ValueError, SyntaxError):
            pass

    local_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{API}/rawFiles/{quote(record['file_id'], safe='')}"

    with NamedTemporaryFile(
        dir=local_path.parent, suffix=".part", delete=False
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

    try:
        with session.get(url, stream=True, timeout=90) as response:
            response.raise_for_status()
            with temporary_path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=262144):
                    output.write(chunk)

        dimensions = verify_png(temporary_path, record)
        temporary_path.replace(local_path)
        return dimensions, True
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    manifest_rows, manifest_paths = read_manifest()
    listed_missing_paths = read_download_list(manifest_paths)

    manifest_counts = Counter(manifest_paths)
    print(f"Manifest images: {len(manifest_paths)}")
    print(f"Paths on download list: {len(listed_missing_paths)}")

    with requests.Session() as session:
        retry = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods={"GET"},
        )
        session.mount("https://", HTTPAdapter(max_retries=retry))
        authenticate(session)

        matches = match_index(session, manifest_paths)

        missing_matches = [
            path for path in manifest_paths if not matches.get(path)
        ]
        ambiguous_matches = [
            path for path in manifest_paths if len(matches.get(path, [])) > 1
        ]
        if missing_matches or ambiguous_matches:
            raise RuntimeError(
                f"Index match problems: {len(missing_matches)} missing, "
                f"{len(ambiguous_matches)} ambiguous."
            )

        downloaded = 0
        already_valid = 0
        failures = []

        for index, image_path in enumerate(manifest_paths, start=1):
            try:
                _, was_downloaded = download_png(
                    session, image_path, matches[image_path][0]
                )
                if was_downloaded:
                    downloaded += 1
                else:
                    already_valid += 1

                print(
                    f"[{index}/{len(manifest_paths)}] "
                    f"{'Downloaded' if was_downloaded else 'Verified'} {image_path}",
                    flush=True,
                )
            except (requests.RequestException, OSError, ValueError, SyntaxError) as error:
                failures.append((image_path, str(error)))
                print(f"Failed: {image_path} ({error})", flush=True)

    verified_paths = set()
    for image_path in manifest_paths:
        if len(matches.get(image_path, [])) != 1:
            continue
        try:
            verify_png(
                DESTINATION / Path(image_path).with_suffix(".png"),
                matches[image_path][0],
            )
            verified_paths.add(image_path)
        except (OSError, ValueError, SyntaxError):
            pass

    print("\nSummary")
    print(f"Downloaded now: {downloaded}")
    print(f"Already valid: {already_valid}")
    print(f"Verified pilot images: {len(verified_paths)}/200")
    print(f"Verified manifest rows: {sum(manifest_counts[p] for p in verified_paths)}/200")
    print(f"Missing index matches: {len(missing_matches)}")
    print(f"Ambiguous index matches: {len(ambiguous_matches)}")
    print(f"Download failures: {len(failures)}")
    print(f"Download-list paths already verified locally: "
          f"{len(listed_missing_paths & verified_paths)}")

    if failures:
        print("\nFailed paths:")
        for path, error in failures:
            print(f"{path}: {error}")

    return int(len(verified_paths) != 200)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except requests.HTTPError as error:
        status = error.response.status_code if error.response else "unknown"
        sys.exit(f"Redivis returned HTTP {status}.")
    except (RuntimeError, ValueError, KeyError) as error:
        sys.exit(str(error))