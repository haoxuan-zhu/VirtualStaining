from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
import stat
import zipfile

from .contracts import expected_outputs, inside, read_json, require, safe_relative, sha256
from .image_io import check_encoded
from .plans import read_plan

MIB = 1024**2
MAX_ZIP = 2048 * MIB
MAX_EXPANDED = 8192 * MIB
MAX_FILE = 200 * MIB
MAX_MEMBERS = 20000
IGNORABLE = {".DS_Store", "Thumbs.db", "desktop.ini"}


def allowed_directories(expected):
    return {str(parent) + "/" for name in expected for parent in PurePosixPath(name).parents if str(parent) != "."}


def verify_zip(package, manifest_path, plan_path):
    plan, manifest = read_plan(plan_path, manifest_path)
    expected = expected_outputs(manifest, plan["markers"], plan["output"])
    require(Path(package).stat().st_size <= MAX_ZIP, "ZIP exceeds 2048 MiB")
    hashes = {}
    with zipfile.ZipFile(package) as archive:
        infos = archive.infolist()
        require(len(infos) <= MAX_MEMBERS, "ZIP exceeds 20000 members, including directories")
        require(sum(item.file_size for item in infos) <= MAX_EXPANDED, "Expanded ZIP exceeds 8192 MiB")
        names = set()
        directories = allowed_directories(expected)
        for item in infos:
            name = item.filename
            safe_relative(name[:-1] if item.is_dir() else name)
            require(name.casefold() not in names, "Duplicate ZIP member")
            names.add(name.casefold())
            require(not item.flag_bits & 1, "Encrypted ZIP is forbidden")
            mode = (item.external_attr >> 16) & 0xFFFF
            require(stat.S_IFMT(mode) in (0, stat.S_IFDIR if item.is_dir() else stat.S_IFREG), "ZIP links/special files are forbidden")
            require(item.file_size <= MAX_FILE, "ZIP member exceeds 200 MiB")
            if item.is_dir():
                require(name in directories and item.file_size == 0, "Unexpected/empty marker directory")
                continue
            if PurePosixPath(name).name in IGNORABLE:
                # Even ignorable metadata must be readable and pass its CRC.
                with archive.open(item) as stream:
                    while stream.read(1024 * 1024):
                        pass
                continue
            require(name in expected, f"Unexpected prediction/member: {name}")
            # Bounded read also verifies the CRC for every prediction.
            with archive.open(item) as stream:
                raw = stream.read(MAX_FILE + 1)
            require(len(raw) == item.file_size and len(raw) <= MAX_FILE, "Invalid ZIP member size")
            check_encoded(raw, expected[name], plan["output"]["format"])
            hashes[name] = hashlib.sha256(raw).hexdigest()
        require(set(hashes) == set(expected), "Missing prediction(s) in ZIP")
    return dict(passed=True, count=len(hashes), package_sha256=sha256(package), image_sha256=hashes)


def package_run(run_dir, manifest_path, plan_path, destination):
    plan, manifest = read_plan(plan_path, manifest_path)
    expected = expected_outputs(manifest, plan["markers"], plan["output"])
    run_dir, destination = Path(run_dir), Path(destination)
    require(not destination.exists(), "Refusing to overwrite a submission ZIP")
    receipt = read_json(run_dir / "inference-receipt.json")
    require(receipt.get("stage") == plan["stage"] and receipt.get("batch_size") == 1 and
            receipt.get("seed_per_task") == plan["seed"] and receipt.get("tta") is False and
            receipt.get("postprocessing") is False and receipt.get("calls") == len(expected),
            "Inference receipt has an incompatible execution contract")
    require(receipt["plan_sha256"] == sha256(plan_path) and receipt["checkpoint_sha256"] == plan["checkpoint_sha256"] and
            receipt["manifest_sha256"] == plan["manifest_sha256"] and receipt["code_sha256"] == plan["code_sha256"],
            "Inference receipt does not match frozen execution plan")
    require(set(receipt["image_sha256"]) == set(expected), "Inference receipt is incomplete")
    results = run_dir / "results"
    require(results.is_dir(), "No results directory")
    actual = set()
    dirs = allowed_directories(expected)
    for path in results.rglob("*"):
        name = path.relative_to(run_dir).as_posix()
        inside(run_dir, name)
        if path.is_dir():
            require(name + "/" in dirs, f"Unexpected result directory: {name}")
        else:
            require(path.is_file(), "Special result file")
            actual.add(name)
    require(actual == set(expected), "Results contain missing or extra files")
    require(len(expected) <= MAX_MEMBERS, "Too many predictions")
    total = 0
    for name in sorted(expected):
        path = inside(run_dir, name)
        size = path.stat().st_size
        require(size <= MAX_FILE, "Prediction exceeds 200 MiB")
        total += size
        require(sha256(path) == receipt["image_sha256"][name], f"Prediction changed after inference: {name}")
    require(total <= MAX_EXPANDED, "Results exceed 8192 MiB")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    require(not temporary.exists(), "An unfinished ZIP already exists")
    try:
        with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in sorted(expected):
                archive.write(inside(run_dir, name), arcname=name)
        report = verify_zip(temporary, manifest_path, plan_path)
        require(report["image_sha256"] == receipt["image_sha256"], "Predictions changed while packing")
        temporary.rename(destination)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise
    return report
