"""Import official QASPER v0.3 archives locally. Network access is opt-in."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent / "datasets" / "qasper"
SOURCE = "https://qasper-dataset.s3.us-west-2.amazonaws.com/"
ARCHIVES = {
    "qasper-train-dev-v0.3.tgz": (
        "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a",
        ("train", "dev"),
    ),
    "qasper-test-and-evaluator-v0.3.tgz": (
        "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72",
        ("test",),
    ),
}
COUNTS = {"train": (888, 2593), "dev": (281, 1005), "test": (416, 1451)}


def load_split(split):
    """Return the official paper ID to paper mapping without transformations."""
    if split not in COUNTS:
        raise ValueError(split)
    return json.loads((ROOT / f"qasper-{split}-v0.3.json").read_bytes())


def summarize(split, papers):
    questions = [q for paper in papers.values() for q in paper["qas"]]
    ids = {q["question_id"] for q in questions}
    if (len(papers), len(questions)) != COUNTS[split] or len(ids) != len(questions):
        raise ValueError(f"Unexpected counts or duplicate question IDs in {split}")
    if any(not q["question"] or not q["answers"] for q in questions):
        raise ValueError(f"Missing question or annotations in {split}")
    return dict(papers=len(papers), questions=len(questions),
                annotations=sum(len(q["answers"]) for q in questions),
                empty_full_text=[k for k, p in papers.items() if not p["full_text"]])


def prepare(download=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, (digest, splits) in ARCHIVES.items():
        path = ROOT / name
        if not path.exists() and download:
            with urlopen(SOURCE + name, timeout=60) as response:
                data = response.read()
        else:
            data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
        if not path.exists():
            path.write_bytes(data)
        with tarfile.open(path) as archive:
            for split in splits:
                filename = f"qasper-{split}-v0.3.json"
                raw = archive.extractfile(filename).read()
                target = ROOT / filename
                if target.exists() and target.read_bytes() != raw:
                    raise ValueError(f"Local file differs from archive: {target}")
                if not target.exists():
                    target.write_bytes(raw)
                report[split] = summarize(split, load_split(split))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing archives")
    print(json.dumps(prepare(parser.parse_args().download), indent=2))
