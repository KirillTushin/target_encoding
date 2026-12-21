"""Fetch the fixed OpenML selection and official row assignments. No model evaluation."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "v2"
TASKS = json.loads(Path(__file__).with_name("tasks.json").read_text())
SURVIVAL = {
    46131: "gbsg",
    46142: "metabric",
    46144: "support",
    46162: "lung",
    46166: "veteran",
    47177: "check_times",
}


def download(name, urls, prefix):
    """Resume validated byte ranges after interrupted large transfers."""
    path = CACHE / name
    if path.exists():
        return path
    tmp = path.with_suffix(path.suffix + ".tmp")
    for url in urls:
        for attempt in range(3):
            start = tmp.stat().st_size if tmp.exists() else 0
            headers = {"Accept-Encoding": "identity"}
            if start:
                headers["Range"] = f"bytes={start}-"
            try:
                with requests.get(url, timeout=(20, 120), headers=headers, stream=True) as response:
                    response.raise_for_status()
                    resumed = response.status_code == 206
                    if resumed and not response.headers.get("Content-Range", "").startswith(
                        f"bytes {start}-"
                    ):
                        raise ValueError(f"Bad resume offset for {name}")
                    with tmp.open("ab" if resumed else "wb") as stream:
                        for chunk in response.iter_content(64 * 1024):
                            stream.write(chunk)
                with tmp.open("rb") as stream:
                    if not stream.read(1024).lstrip().lower().startswith(prefix):
                        raise ValueError(f"Unexpected file for {name}")
                tmp.replace(path)
                return path
            except (ValueError, requests.RequestException) as exc:
                print(name, attempt + 1, str(exc)[:155], flush=True)
                if isinstance(exc, ValueError) or isinstance(exc, requests.HTTPError):
                    if tmp.exists():
                        tmp.unlink()
                    break
    raise OSError(name)


def get_item(row):
    task, data, name, *_ = row
    try:
        hosts = ["https://www.openml.org", "https://api.openml.org", "https://openml.org"]
        desc = download(f"{data}.json", [f"{h}/api/v1/json/data/{data}" for h in hosts], b"{")
        meta = json.loads(desc.read_bytes())["data_set_description"]
        assert int(meta["id"]) == data
        if task:
            taskfile = download(
                f"t{task}.json", [f"{h}/api/v1/json/task/{task}" for h in hosts], b"{"
            )
            fields = {i["name"]: i for i in json.loads(taskfile.read_bytes())["task"]["input"]}
            assert int(fields["source_data"]["data_set"]["data_set_id"]) == data
            url = fields["estimation_procedure"]["estimation_procedure"]["data_splits_url"]
            download(
                f"{task}.arff",
                list(
                    dict.fromkeys(
                        [url]
                        + [f"{h}/api_splits/get/{task}/Task_{task}_splits.arff" for h in hosts]
                    )
                ),
                (b"@", b"%"),
            )
        download(f"{data}.pq", [meta["parquet_url"]], b"par1")
        print("ok", name, flush=True)
    except Exception as exc:
        print("FAILED", name, str(exc)[:180], flush=True)
        return name


def zenodo():
    archive = download(
        "survival.zip",
        [
            "https://zenodo.org/records/19486864/files/slds-lmu/paper_2023_survival_benchmark-v2.2.zip?download=1",
            "https://zenodo.org/api/records/19486864/files/slds-lmu%2Fpaper_2023_survival_benchmark-v2.2.zip/content",
        ],
        b"pk",
    )
    if (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        != "7e417d6c605e9c86e72441bd9373aa0f2eb316b93d7e0f30d9dd2855ae7d57be"
    ):
        raise ValueError("Unexpected checksum for the survival benchmark v2.2 archive.")


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(6) as pool:
        future = pool.submit(zenodo)
        failed = list(
            filter(
                None,
                pool.map(
                    get_item, TASKS[:12] + [[None, k, v] for k, v in SURVIVAL.items()] + TASKS[12:]
                ),
            )
        )
        future.result()
        if failed:
            raise SystemExit(f"Missing data for {failed}")
