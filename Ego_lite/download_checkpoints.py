"""Install the Ego-lite policy checkpoint and pinned Wan inference assets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parent
BUNDLE = "Ego-lite"
WAN = "Wan2.1-I2V-14B-480P"
WAN_REV = "6b73f84e66371cdfe870c72acd6826e1d61cf279"
MS_REPO = "egolite123/Ego-lite"
BLOCK = 4 * 1024**2


def read_sums(name):
    return {path.lstrip("*"): digest for digest, path in
            (line.split(maxsplit=1) for line in (ROOT / name).read_text().splitlines())}


def matches(path, expected):
    if not path.is_file():
        return False
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest() == expected


def fetch(url, path, digest, token=None):
    if matches(path, digest):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    cmd = ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "4",
           "--connect-timeout", "30", "--output", str(partial)]
    header = None
    if token:
        cmd += ["--header", "@-"]
        header = ("Authorization: Bearer " + token + "\n").encode()
    print("Downloading", path.name, flush=True)
    if partial.exists():
        resume = subprocess.run(cmd + ["--continue-at", "-", url], input=header)
        if resume.returncode == 0 and matches(partial, digest):
            partial.replace(path)
            return
    subprocess.run(cmd + [url], input=header, check=True)
    if not matches(partial, digest):
        partial.unlink()
        raise ValueError(f"SHA-256 mismatch for {path.name} from {url}")
    partial.replace(path)


def restore_bundle(parts, volume_names, directory, expected):
    """Stream the five outer tar members into the inner tar and check each payload."""
    def join_slices(writer):
        with os.fdopen(writer, "wb", buffering=0) as dest:
            for i, name in enumerate(volume_names, 1):
                member = f"{BUNDLE}.tar.part-{i:02d}"
                subprocess.run(["tar", "-xOf", str(parts / name), member], stdout=dest, check=True)

    seen = set()
    reader, writer = os.pipe()
    with ThreadPoolExecutor(max_workers=1) as pool:
        producer = pool.submit(join_slices, writer)
        with os.fdopen(reader, "rb") as stream:
            with tarfile.open(fileobj=stream, mode="r|", bufsize=BLOCK) as archive:
                for entry in archive:
                    if entry.name not in expected or entry.name in seen or not entry.isfile():
                        raise ValueError(f"Unexpected checkpoint member: {entry.name}")
                    digest = hashlib.sha256()
                    target = directory / Path(entry.name).name
                    with archive.extractfile(entry) as source, target.open("xb") as dest:
                        for data in iter(lambda: source.read(BLOCK), b""):
                            dest.write(data)
                            digest.update(data)
                    if digest.hexdigest() != expected[entry.name]:
                        raise ValueError(f"Checkpoint SHA-256 mismatch: {entry.name}")
                    seen.add(entry.name)
            # Consume end padding before collecting the decompressor's exit status.
            while stream.read(BLOCK):
                pass
        producer.result()
    if seen != set(expected):
        raise ValueError(f"Missing checkpoint members: {sorted(set(expected) - seen)}")


def install(args):
    volume_hash = read_sums("VOLUME_SHA256SUMS")
    files = read_sums("SHA256SUMS")
    groups = {group: {name: h for name, h in files.items() if name.startswith(group + "/")}
              for group in (BUNDLE, WAN)}
    weights = args.weights_dir.expanduser().resolve()
    weights.mkdir(parents=True, exist_ok=True)
    if not os.access(weights, os.W_OK):
        for required in groups.values():
            for name, digest in required.items():
                if not matches(weights/name, digest):
                    raise ValueError(f"Missing or incorrect file in read-only weight cache: {weights/name}")
        print("Verified read-only weight cache:", weights, flush=True)
        return
    with (weights/".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for group, required in groups.items():
            if all(matches(weights/n, h) for n, h in required.items()):
                print("Verified installed files:", group, flush=True)
                continue
            with tempfile.TemporaryDirectory(dir=weights, prefix=".staging-") as work:
                directory = Path(work) / group
                directory.mkdir()
                if group == BUNDLE:
                    parts = args.parts_dir or (weights/".downloads")
                    if not args.parts_dir:
                        print(f"ModelScope {MS_REPO} → {parts} → {weights / BUNDLE}", flush=True)
                    def get_part(name):
                        if args.parts_dir:
                            if not matches(parts/name, volume_hash[name]):
                                raise ValueError(f"Incomplete or incorrect volume: {parts/name}")
                        else:
                            query = urlencode({"Revision": args.revision, "FilePath": name})
                            url = f"https://modelscope.cn/api/v1/models/{MS_REPO}/repo?{query}"
                            fetch(url, parts/name, volume_hash[name], os.getenv("MODELSCOPE_API_TOKEN"))
                    names = sorted(volume_hash)
                    with ThreadPoolExecutor(max_workers=5) as pool:
                        list(pool.map(get_part, names))
                    restore_bundle(parts, names, directory, required)
                else:
                    if not args.wan_dir:
                        print(f"Hugging Face Wan-AI/{WAN} @ {WAN_REV} → {weights / WAN}", flush=True)
                    def get_wan(name):
                        rel = Path(name).relative_to(WAN)
                        out = directory/rel
                        out.parent.mkdir(parents=True, exist_ok=True)
                        if args.wan_dir:
                            src = args.wan_dir/rel
                            if not matches(src, required[name]):
                                raise ValueError(f"Incorrect official Wan asset: {src}")
                            shutil.copyfile(src, out)
                        else:
                            url = f"https://huggingface.co/Wan-AI/{WAN}/resolve/{WAN_REV}/{rel.as_posix()}"
                            cached = weights/".downloads"/WAN/rel
                            fetch(url, cached, required[name])
                            os.link(cached, out)
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        list(pool.map(get_wan, required))
                target = weights/group
                if not target.exists():
                    directory.rename(target)
                else:
                    for name in required:
                        (weights/name).parent.mkdir(parents=True, exist_ok=True)
                        (Path(work)/name).replace(weights/name)
                print("Installed and verified", target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=os.getenv("EGO_LITE_MODEL_REVISION", "master"),
                        help="ModelScope revision; payload SHA-256 is checked for every revision")
    parser.add_argument("--weights-dir", type=Path, default=os.getenv("EGO_LITE_WEIGHTS_DIR") or ROOT/"weights",
                        help="Install both groups here (default: EGO_LITE_WEIGHTS_DIR or policy/Ego_lite/weights)")
    parser.add_argument("--parts-dir", type=Path, help="Use five previously downloaded volumes")
    parser.add_argument("--wan-dir", type=Path, help="Use a local copy of the official Wan assets")
    install(parser.parse_args())
