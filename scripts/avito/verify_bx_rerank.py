#!/usr/bin/env python3
"""Verify exported top-five rankings with the evaluator supplied with BX."""

import argparse
import importlib.util
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory


def load_evaluator(path):
    spec = importlib.util.spec_from_file_location("bx_producer_evaluator", path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    return evaluator.evaluate


def verify(data, scores, methods):
    import duckdb

    if not methods or len(methods) != len(set(methods)) or any(
        re.fullmatch(r"[a-z][a-z0-9_]*", method) is None for method in methods
    ):
        raise ValueError("Method columns must be distinct lowercase identifiers")
    candidates = data / "test-candidates.parquet"
    configuration = json.loads((data / "notext-metrics.json").read_text())
    producer = load_evaluator(data / "evaluate_notext.py")
    summaries = {}
    with TemporaryDirectory(prefix="bx-producer-") as directory, duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute("SET memory_limit='4GB'")
        db.from_parquet(str(candidates)).create_view("candidates")
        db.from_parquet(str(scores)).create_view("predictions")
        db.execute("""
            CREATE TEMP TABLE bx AS
            SELECT source_row_index, serp_x, row_number() OVER (
                PARTITION BY serp_x ORDER BY baseline_score DESC, source_row_index
            ) AS original_position
            FROM candidates
        """)
        for method in methods:
            path = Path(directory) / f"{method}.parquet"
            db.execute(
                f'COPY (SELECT source_row_index, "{method}"::DOUBLE AS score FROM predictions) '
                "TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(path)],
            )
            metrics = producer(candidates, configuration, path)
            changed_outside = db.execute(f"""
                SELECT count(*) FROM (
                    SELECT original_position, row_number() OVER (
                        PARTITION BY serp_x ORDER BY p."{method}" DESC, source_row_index
                    ) AS new_position
                    FROM bx JOIN predictions p USING (source_row_index)
                ) WHERE (original_position > 5 OR new_position > 5)
                    AND original_position <> new_position
            """).fetchone()[0]
            if changed_outside:
                raise ValueError(f"{method} reordered {changed_outside} rows outside the top five")
            summaries[method] = metrics
            print(f"{method}: matched test keys and fixed tail", flush=True)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("methods", nargs="+")
    args = parser.parse_args()
    result = verify(args.data, args.scores, args.methods)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
