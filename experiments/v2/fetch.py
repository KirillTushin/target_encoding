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
    path = CACHE / name
    if not path.exists():
        for url in urls:
            try:
                r = requests.get(url, timeout=(10, 90))
                r.raise_for_status()
                if not r.content.lstrip().lower().startswith(prefix):
                    raise ValueError(f"Unexpected file for {name}")
                tmp = path.with_suffix(path.suffix + ".tmp")
                tmp.write_bytes(r.content)
                tmp.replace(path)
                break
            except (ValueError, requests.RequestException) as exc:
                print(name, str(exc)[:155], flush=True)
        else:
            raise OSError(name)
    return path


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
    meta = requests.get("https://zenodo.org/api/records/19486864", timeout=30).json()["files"][0]
    archive = download(
        "survival.zip",
        [
            meta["links"]["self"],
            "https://zenodo.org/records/19486864/files/slds-lmu/paper_2023_survival_benchmark-v2.2.zip?download=1",
        ],
        b"pk",
    )
    assert "md5:" + hashlib.md5(archive.read_bytes()).hexdigest() == meta["checksum"]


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
