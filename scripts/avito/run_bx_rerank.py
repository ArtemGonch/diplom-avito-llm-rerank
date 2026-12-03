#!/usr/bin/env python3
"""Replay BX with frozen top-5 decisions and optional local Qwen supervision."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from avito_bx_baseline import PRIMARY_LABEL, TARGETS
from avito_bx_rerank import TOP_K


def install_views(db, root):
    for name, file_name in (
        ("serps", "serps.parquet"), ("events", "user_history.parquet"),
        ("snapshots", "item_snapshots.parquet"),
        ("train_source", "train-candidates.parquet"), ("test_source", "test-candidates.parquet"),
        ("train_keys", "train-candidate-snapshot-keys.parquet"), ("test_keys", "test-candidate-snapshot-keys.parquet"),
    ):
        db.from_parquet(str(root / file_name)).create_view(name, replace=True)


def persist(db, query, path):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    db.execute(f"COPY ({query}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(temp)])
    os.chmod(temp, 0o600)
    temp.replace(path)


def prepare(args):
    import duckdb

    cache = args.work
    cache.mkdir(exist_ok=True, parents=True, mode=0o700)
    db = duckdb.connect(config={"threads": args.threads, "memory_limit": args.memory})
    db.execute("SET temp_directory = ?", [str(cache / "spill")])
    install_views(db, args.data)
    for split in ("train", "test"):
        target_cols = ", ".join(TARGETS if split == "test" else ("target",))
        print(f"Frozen {split} candidate order", flush=True)
        persist(db, f"""
            SELECT c.serp_x, c.source_row_index, c.item_id,
                   c.baseline_score AS baseline, {target_cols},
                   row_number() OVER (PARTITION BY c.serp_x ORDER BY c.baseline_score DESC, c.source_row_index) AS pos
            FROM {split}_source c
        """, cache / f"{split}-ranked.parquet")
        db.from_parquet(str(cache / f"{split}-ranked.parquet")).create_view(f"{split}_ranked")
        print(f"Attach {split} candidate snapshots", flush=True)
        persist(db, f"""
            SELECT r.serp_x, r.pos, r.source_row_index, s.search_at, s.external_user_id AS user_id,
                   {{'source_row_index': r.source_row_index, 'item': r.item_id, 'baseline': r.baseline,
                     'brand': CASE WHEN v.attributes_from <= s.search_at AND s.search_at < v.attributes_to THEN v.attr_brand END,
                     'model': CASE WHEN v.attributes_from <= s.search_at AND s.search_at < v.attributes_to THEN v.attr_model END,
                     'gearbox': CASE WHEN v.attributes_from <= s.search_at AND s.search_at < v.attributes_to THEN v.attr_transmission END,
                     'year': CASE WHEN v.attributes_from <= s.search_at AND s.search_at < v.attributes_to THEN TRY_CAST(v.attr_year AS INTEGER) END,
                     'mileage': CASE WHEN v.attributes_from <= s.search_at AND s.search_at < v.attributes_to AND isfinite(v.attr_mileage_km) THEN v.attr_mileage_km END,
                     'price': CASE WHEN v.price_at <= s.search_at AND isfinite(v.attr_price) AND v.attr_price > 0 THEN v.attr_price END,
                     'strict_price': CASE WHEN v.price_at <= s.search_at AND v.price_loaded_at <= s.search_at
                                 AND isfinite(v.attr_price) AND v.attr_price > 0 THEN v.attr_price END}} AS candidate
            FROM {split}_ranked r
            JOIN serps s ON r.serp_x = s.serp_x AND s.split = '{split}'
            LEFT JOIN {split}_keys k USING (source_row_index)
            LEFT JOIN snapshots v ON k.snapshot_id = v.snapshot_id AND v.item_id = r.item_id
            WHERE r.pos <= {TOP_K}
        """, cache / f"{split}-top.parquet")
    print("Construct time-cut historical candidate evidence", flush=True)
    persist(db, """
        WITH latest AS (
            SELECT s.serp_x, s.split, s.search_at, e.item_id, e.event_at, e.snapshot_id, e.event_id
            FROM serps s JOIN events e ON e.user_id = s.external_user_id
                AND s.external_user_id > 0
                AND e.event_at >= greatest(s.history_from, s.search_at - INTERVAL 30 DAYS)
                AND e.event_at < s.search_at
            WHERE e.interaction_type IN ('btc', 'contact')
            QUALIFY row_number() OVER
                (PARTITION BY s.split, s.serp_x, e.item_id ORDER BY e.event_at DESC, e.event_id) = 1
        ), bounded AS (
            SELECT * FROM latest QUALIFY row_number() OVER
                (PARTITION BY split, serp_x ORDER BY event_at DESC, event_id) <= 40
        )
        SELECT e.split, e.serp_x, list(
            {'item': e.item_id, 'days': epoch(e.search_at - e.event_at) / 86400.0,
             'brand': CASE WHEN v.attributes_from <= e.event_at AND e.event_at < v.attributes_to THEN v.attr_brand END,
             'model': CASE WHEN v.attributes_from <= e.event_at AND e.event_at < v.attributes_to THEN v.attr_model END,
             'gearbox': CASE WHEN v.attributes_from <= e.event_at AND e.event_at < v.attributes_to THEN v.attr_transmission END,
             'year': CASE WHEN v.attributes_from <= e.event_at AND e.event_at < v.attributes_to THEN TRY_CAST(v.attr_year AS INTEGER) END,
             'mileage': CASE WHEN v.attributes_from <= e.event_at AND e.event_at < v.attributes_to AND isfinite(v.attr_mileage_km) THEN v.attr_mileage_km END,
             'price': CASE WHEN v.price_at <= e.event_at AND isfinite(v.attr_price) AND v.attr_price > 0 THEN v.attr_price END,
             'strict_price': CASE WHEN v.price_at <= e.event_at AND v.price_loaded_at <= e.event_at
                                  AND isfinite(v.attr_price) AND v.attr_price > 0 THEN v.attr_price END}
            ORDER BY e.event_at DESC, e.event_id) AS events
        FROM bounded e LEFT JOIN snapshots v ON e.snapshot_id = v.snapshot_id AND v.item_id = e.item_id
        GROUP BY e.split, e.serp_x
    """, cache / "history.parquet")
    for split in ("train", "test"):
        db.from_parquet(str(cache / f"{split}-top.parquet")).create_view(f"{split}_top")
    db.from_parquet(str(cache / "history.parquet")).create_view("causal_history")
    for split in ("train", "test"):
        print(f"Group {split} shortlists", flush=True)
        target = "list(r.target ORDER BY r.pos) AS gains," if split == "train" else ""
        persist(db, f"""
            WITH top_groups AS (
                SELECT c.serp_x, first(c.search_at) AS search_at, first(c.user_id) AS user_id,
                       {target} list(c.candidate ORDER BY c.pos) AS candidates
                FROM {split}_top c JOIN {split}_ranked r USING (source_row_index)
                GROUP BY c.serp_x
            )
            SELECT g.*, h.events FROM top_groups g
            LEFT JOIN causal_history h ON g.serp_x = h.serp_x AND h.split = '{split}'
        """, cache / f"{split}-groups.parquet")
    print("Prepared frozen orders and historical evidence", flush=True)



def prepare_btc(args):
    """Recreate the old seven-day BTC controls on the frozen test shortlists."""
    import duckdb

    cache = args.work
    with duckdb.connect(config={"threads": args.threads, "memory_limit": args.memory}) as db:
        db.execute("SET temp_directory = ?", [str(cache / "spill")])
        install_views(db, args.data)
        persist(db, """
            WITH latest AS (
                SELECT s.serp_x, e.item_id, e.snapshot_id, e.event_at
                FROM serps s JOIN events e ON e.user_id = s.external_user_id
                    AND e.event_at >= greatest(s.history_from, s.search_at - INTERVAL 7 DAYS)
                    AND e.event_at < s.search_at
                WHERE s.split='test' AND s.external_user_id > 0 AND e.interaction_type='btc'
                QUALIFY row_number() OVER (
                    PARTITION BY s.serp_x,e.item_id ORDER BY e.event_at DESC,e.event_id
                )=1
            )
            SELECT e.serp_x, list({'item':e.item_id, 'brand':lower(trim(
                CASE WHEN v.attributes_from <= e.event_at AND e.event_at < v.attributes_to
                     THEN v.attr_brand END))} ORDER BY e.item_id) AS btc_events
            FROM latest e LEFT JOIN snapshots v ON e.snapshot_id=v.snapshot_id AND v.item_id=e.item_id
            GROUP BY e.serp_x
        """, cache / "test-btc.parquet")


def build_btc_activity(db, path):
    """Count unique BTC events before collapsing history to 40 distinct items."""
    invalid_events = db.execute("""
        SELECT count(*) FROM (
            SELECT event_id FROM events WHERE interaction_type = 'btc'
            GROUP BY event_id HAVING event_id IS NULL OR count(*) > 1
        )
    """).fetchone()[0]
    if invalid_events:
        raise ValueError(f"Expected unique nonnull BTC event IDs: {invalid_events} invalid keys")
    persist(db, """
        WITH item_history AS (
            SELECT s.split, s.serp_x, s.search_at, e.item_id,
                max(e.event_at) AS latest,
                arg_min_null(e.snapshot_id, struct_pack(at := -epoch(e.event_at), id := e.event_id))
                    AS snapshot_id,
                count(*) FILTER (WHERE e.event_at >= s.search_at - INTERVAL 1 DAY) AS count_1d,
                count(*) FILTER (WHERE e.event_at >= s.search_at - INTERVAL 7 DAYS) AS count_7d,
                count(*) AS count_30d
            FROM serps s JOIN events e ON e.user_id = s.external_user_id
                AND s.external_user_id > 0
                AND e.event_at >= greatest(s.history_from, s.search_at - INTERVAL 30 DAYS)
                AND e.event_at < s.search_at
            WHERE e.interaction_type = 'btc' AND s.history_from IS NOT NULL
            GROUP BY s.split, s.serp_x, s.search_at, e.item_id
            QUALIFY row_number() OVER (
                PARTITION BY s.split, s.serp_x ORDER BY max(e.event_at) DESC,
                    arg_min(e.event_id, struct_pack(at := -epoch(e.event_at), id := e.event_id))
            ) <= 40
        )
        SELECT e.split, e.serp_x, list(
            {'item': e.item_id, 'days': epoch(e.search_at - e.latest) / 86400.0,
             'count_1d': e.count_1d, 'count_7d': e.count_7d, 'count_30d': e.count_30d,
             'strict_price': CASE WHEN v.price_at <= e.latest AND v.price_loaded_at <= e.latest
                                AND isfinite(v.attr_price) AND v.attr_price > 0 THEN v.attr_price END}
            ORDER BY e.latest DESC, e.item_id) AS btc_activity
        FROM item_history e LEFT JOIN snapshots v
            ON e.snapshot_id = v.snapshot_id AND v.item_id = e.item_id
        GROUP BY e.split, e.serp_x
    """, path)


def prepare_btc_activity(args):
    import duckdb

    cache = args.work
    cache.mkdir(exist_ok=True, parents=True, mode=0o700)
    with duckdb.connect(config={"threads": args.threads, "memory_limit": args.memory}) as db:
        db.execute("SET temp_directory = ?", [str(cache / "spill")])
        install_views(db, args.data)
        build_btc_activity(db, cache / "btc-activity.parquet")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory", default="5GB")
    parser.add_argument("stage", choices=("prepare", "btc", "btc-activity"))
    args = parser.parse_args()
    stages = {"prepare": prepare, "btc": prepare_btc, "btc-activity": prepare_btc_activity}
    stages[args.stage](args)


if __name__ == "__main__":
    main()
