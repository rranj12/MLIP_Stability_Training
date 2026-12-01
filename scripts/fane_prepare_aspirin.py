"""Prepare the authors' original-MD17 aspirin 10k release in the pinned image."""

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

ARCHIVE = "https://zenodo.org/records/7196767/files/mdsim_data.tar.gz?download=1"
ARCHIVE_MD5 = "2f895e74a32793e37da43b961ce8edb2"
DATA = Path("/vol/data/forces_not_enough/md17/aspirin/10k")


def prepare(data=DATA):
    import lmdb
    import numpy as np
    import pickle
    from mdsim.datasets.lmdb_dataset import LmdbDataset

    marker = data / "provenance.json"
    if not marker.exists():
        # Verify the complete archive before publishing any extracted files.
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "mdsim_data.tar.gz"
            digest = hashlib.md5()
            received = 0
            print("Downloading authors' MDsim archive (7.28 GB)", flush=True)
            with urllib.request.urlopen(ARCHIVE, timeout=300) as response, archive.open("wb") as out:
                while chunk := response.read(8 * 1024 * 1024):
                    digest.update(chunk)
                    out.write(chunk)
                    received += len(chunk)
                    if received % (256 * 1024 * 1024) < len(chunk):
                        print(f"Downloaded {received / 1e9:.2f} GB", flush=True)
            if digest.hexdigest() != ARCHIVE_MD5:
                raise ValueError("Authors' archive checksum mismatch")
            print("Archive checksum verified; extracting aspirin", flush=True)
            members = []
            with tarfile.open(archive, "r:gz") as source:
                for member in source:
                    parts = Path(member.name).parts
                    if (not member.isfile() or len(parts) < 5
                            or parts[1:4] != ("md17", "aspirin", "10k")
                            or ".." in parts):
                        continue
                    destination = data.joinpath(*parts[4:])
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with source.extractfile(member) as inp, destination.open("wb") as out:
                        shutil.copyfileobj(inp, out)
                    members.append(member.name)
            if not members:
                raise ValueError("No aspirin/10k data found in authors' archive")
            marker.write_text(json.dumps({"url": ARCHIVE, "md5": digest.hexdigest(),
                                          "members": members}, indent=2) + "\n")
    provenance = json.loads(marker.read_text())
    if provenance["md5"] != ARCHIVE_MD5 or provenance["url"] != ARCHIVE:
        raise ValueError("Unexpected aspirin data provenance")
    report = {"provenance": provenance, "splits": {}}
    for split, expected in (("train", 9500), ("val", 500), ("test", 10000)):
        path = data / split
        with np.load(path / "nequip_npz.npz") as arrays:
            assert arrays["R"].shape == (expected, 21, 3)
            assert arrays["F"].shape == arrays["R"].shape
            for field in ("R", "E", "F"):
                assert np.isfinite(arrays[field]).all(), (split, field)
            env = lmdb.open(str(path / "data.lmdb"), subdir=False, readonly=True, lock=False)
            try:
                with env.begin() as txn:
                    count = env.stat()["entries"] - 1
                    header = pickle.loads(txn.get(b"length"))
                    assert count == expected and header == expected - 1
                    for index in (0, expected // 2, expected - 1):
                        sample = pickle.loads(txn.get(str(index).encode()))
                        assert sorted(sample.atomic_numbers.tolist()) == [1] * 8 + [6] * 9 + [8] * 4
                        for field, value in (("R", sample.pos), ("F", sample.force), ("E", sample.y)):
                            np.testing.assert_allclose(value.numpy().ravel(), arrays[field][index].ravel(),
                                                       rtol=1e-5, atol=1e-5)
            finally:
                env.close()
        dataset = LmdbDataset({"src": str(path)})
        try:
            assert len(dataset) == expected - 1
        finally:
            dataset.close_db()
        report["splits"][split] = {"stored": count, "upstream_loader": header}
    assert np.isfinite(list(np.load(data / "metadata.npy", allow_pickle=True).item().values())).all()
    (data / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    prepare()
