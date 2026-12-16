"""Bundle only allowlisted private execution artifacts. Never put this ZIP into Git."""

import json
import os
from zipfile import ZIP_DEFLATED, ZipFile

from run_text2filter_n10 import (
    ARCHIVE,
    ROOT,
    fingerprint,
    hashes,
    read_json,
    verify_gpu,
)


def package(run):
    if read_json(run / "freeze.json")["inputs"] != hashes(run):
        raise ValueError("unexpected changes")
    verify_gpu(run)
    out = run / "Text2Filter_N10_2026-12-16_private.zip"
    source = [
        ARCHIVE,
        *run.glob("*.jsonl"),
        *run.glob("*.json"),
        run / "geo.zip",
        *run.glob("qwen_work/**/*.jsonl"),
        *run.glob("demo/**/*.html"),
    ]
    for key in hashes(run):
        if key.startswith("text2filter_"):
            source.append(run.parent / key)
    manifest = {str(p.relative_to(ROOT)): fingerprint(p) for p in sorted(set(source))}
    with ZipFile(out, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for path in manifest:
            z.write(ROOT / path, path)
        z.writestr("sha256.json", json.dumps(manifest, indent=2))
        z.writestr(
            "README.txt",
            """Приватный набор эксперимента N10. Не публиковать.
Открыть reports/text2filter_n10/demo/index.html локально в браузере после распаковки.
Для пересчёта взять код N10 из репозитория диплома. Распаковать в чистую копию репозитория.
Проверить sha256.json. Запустить python scripts/avito/run_text2filter_n10.py report
Веса для повторного инференса не входят в пакет. Для пересчёта они не нужны.
Геоданные © GeoNames, https://www.geonames.org/export/ CC BY 4.0
https://creativecommons.org/licenses/by/4.0/ · RU.zip, локальная нормализация и отбор по населению.
""",
        )
    with ZipFile(out) as z:
        if z.testzip() is not None:
            raise ValueError("archive CRC failure")
    print(out.name, out.stat().st_size, fingerprint(out))


if __name__ == "__main__":
    os.umask(0o077)
    package(ROOT / "reports/text2filter_n10")
