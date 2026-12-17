"""
Fetch and integrity-verify Stage 4 offline vendor assets for Hakimi Live2D Studio.

Downloads official packages & models ONCE into `studio/vendor/` so the Live2D
workbench runs 100% offline with ZERO runtime CDN calls:
  1. @mediapipe/tasks-vision@1.4.0 (Apache-2.0, Google official npm package)
  2. 1eurofilter@1.3.0 (BSD-3-Clause, Gery Casiez official npm package)
  3. face_landmarker.task (3.58 MB, Google official MediaPipe models bucket)
  4. gesture_recognizer.task (7.98 MB, Google official MediaPipe models bucket)
  5. pose_landmarker_lite.task (5.51 MB, Google official MediaPipe models bucket — Option 1B upper-body arm/elbow fusion)

Also normalizes `vision_bundle.mjs` -> `vision_bundle.js` so Python's built-in
`http.server` on Windows serves it as JavaScript instead of `text/plain`.

Usage:
    python scripts/fetch_stage4_vendor.py
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR_DIR = ROOT / "studio" / "vendor"
MP_DIR = VENDOR_DIR / "mediapipe"
MP_WASM_DIR = MP_DIR / "wasm"
MP_MODELS_DIR = MP_DIR / "models"
ONE_EURO_DIR = VENDOR_DIR / "one_euro"

ARTIFACTS = {
    "tasks_vision": {
        "url": "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-1.4.0.tgz",
        "sha512_sri": "sha512-XWynWyK9Zv9b7EjFt9gIRLe9GYUubpi0r7y8Tsr/4uoharaPxG1SpntU8l0XT47QenylzuvXnjQBzgnuAamc/g==",
    },
    "one_euro": {
        "url": "https://registry.npmjs.org/1eurofilter/-/1eurofilter-1.3.0.tgz",
        "sha512_sri": "sha512-3t57UlTR7J2Uyq7kwfzgQg+auO6Yb3G09GKFeBVJQvaK/Otn0dcW20RNMt4d05G0/XcEQoORW87rGo3RFiyHYg==",
    },
    "face_landmarker": {
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        "dest": MP_MODELS_DIR / "face_landmarker.task",
    },
    "gesture_recognizer": {
        "url": "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
        "sha256": "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482",
        "dest": MP_MODELS_DIR / "gesture_recognizer.task",
    },
    "pose_landmarker_lite": {
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "sha256": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
        "dest": MP_MODELS_DIR / "pose_landmarker_lite.task",
    },
}


def download_bytes(url: str) -> bytes:
    print(f"Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "HakimiLive2DStudio/Stage4"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    print(f"  -> {len(data):,} bytes")
    return data


def verify_sha512_sri(data: bytes, expected_sri: str, label: str) -> None:
    digest = base64.b64encode(hashlib.sha512(data).digest()).decode("ascii")
    actual = f"sha512-{digest}"
    if actual != expected_sri:
        raise RuntimeError(
            f"Integrity check FAILED for {label}!\n"
            f"  Expected: {expected_sri}\n"
            f"  Actual:   {actual}"
        )
    print(f"  [OK] Verified npm SHA-512 integrity for {label}")


def verify_sha256(data: bytes, expected_hex: str | None, label: str) -> str:
    actual = hashlib.sha256(data).hexdigest()
    if expected_hex and actual != expected_hex:
        raise RuntimeError(
            f"SHA-256 mismatch for {label}!\n"
            f"  Expected: {expected_hex}\n"
            f"  Actual:   {actual}"
        )
    print(f"  [OK] SHA-256 ({label}): {actual}")
    return actual


def extract_tasks_vision(tgz_bytes: bytes) -> None:
    MP_WASM_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tgz_bytes), mode="r:gz") as tf:
        names = tf.getnames()
        print("  tasks-vision entries:", names)
        for member in tf.getmembers():
            if not member.isfile():
                continue
            rel = member.name
            if rel.startswith("package/"):
                rel = rel[len("package/"):]
            # Extract ESM bundle (as .js to avoid Windows Python .mjs -> text/plain MIME issue),
            # WASM runtime files, package.json, and README/LICENSE if present.
            if rel == "vision_bundle.mjs":
                raw = tf.extractfile(member).read()
                (MP_DIR / "vision_bundle.js").write_bytes(raw)
                print(f"  [OK] Wrote studio/vendor/mediapipe/vision_bundle.js ({len(raw):,} bytes)")
            elif rel.startswith("wasm/") and (rel.endswith(".js") or rel.endswith(".wasm")):
                raw = tf.extractfile(member).read()
                out = MP_WASM_DIR / Path(rel).name
                out.write_bytes(raw)
                print(f"  [OK] Wrote studio/vendor/mediapipe/wasm/{out.name} ({len(raw):,} bytes)")
            elif rel in ("package.json", "LICENSE", "README.md", "vision.d.ts"):
                raw = tf.extractfile(member).read()
                (MP_DIR / Path(rel).name).write_bytes(raw)


def extract_one_euro(tgz_bytes: bytes) -> None:
    ONE_EURO_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tgz_bytes), mode="r:gz") as tf:
        names = tf.getnames()
        print("  1eurofilter entries:", names)
        for member in tf.getmembers():
            if not member.isfile():
                continue
            rel = member.name
            if rel.startswith("package/"):
                rel = rel[len("package/"):]
            out = ONE_EURO_DIR / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(tf.extractfile(member).read())

    # Emit a browser-native ES module directly from the verified CJS source
    # (preserves BSD-3-Clause license header verbatim; zero bundler needed)
    src_path = ONE_EURO_DIR / "dist" / "OneEuroFilter.js"
    src_text = src_path.read_text(encoding="utf-8")
    esm_lines = []
    for line in src_text.splitlines():
        s = line.strip()
        if s in (
            '"use strict";',
            'Object.defineProperty(exports, "__esModule", { value: true });',
            "exports.OneEuroFilter = void 0;",
            "exports.OneEuroFilter = OneEuroFilter;",
        ):
            continue
        esm_lines.append(line)
    esm_lines.append("")
    esm_lines.append("export { OneEuroFilter };")
    esm_out = ONE_EURO_DIR / "one_euro_esm.js"
    esm_out.write_text("\n".join(esm_lines) + "\n", encoding="utf-8")
    print(f"  [OK] Wrote studio/vendor/one_euro/one_euro_esm.js ({esm_out.stat().st_size:,} bytes)")


def main() -> None:
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    MP_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. @mediapipe/tasks-vision
    tv_bytes = download_bytes(ARTIFACTS["tasks_vision"]["url"])
    verify_sha512_sri(tv_bytes, ARTIFACTS["tasks_vision"]["sha512_sri"], "@mediapipe/tasks-vision@1.4.0")
    extract_tasks_vision(tv_bytes)

    # 2. 1eurofilter
    oe_bytes = download_bytes(ARTIFACTS["one_euro"]["url"])
    verify_sha512_sri(oe_bytes, ARTIFACTS["one_euro"]["sha512_sri"], "1eurofilter@1.3.0")
    extract_one_euro(oe_bytes)

    # 3. Official MediaPipe .task models
    for key in ("face_landmarker", "gesture_recognizer", "pose_landmarker_lite"):
        spec = ARTIFACTS[key]
        dest: Path = spec["dest"]
        raw = download_bytes(spec["url"])
        verify_sha256(raw, spec["sha256"], key)
        dest.write_bytes(raw)
        print(f"  [OK] Wrote {dest.relative_to(ROOT)}")

    print("\nAll Stage 4 offline vendor assets fetched and verified successfully!")


if __name__ == "__main__":
    main()
