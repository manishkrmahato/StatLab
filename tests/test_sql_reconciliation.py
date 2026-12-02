"""
Integration and reconciliation tests between SQLite queries and Python metrics module.
Uses an isolated temporary SQLite database built from source data to ensure test reproducibility.
"""

import os

import pandas as pd
import pytest

from src.data_cleaning import clean_matched_filter_cohort
from src.database import (
    execute_query,
    execute_query_from_file,
    initialize_database,
    populate_database,
    reconcile_sql_and_python_metrics,
)


@pytest.fixture(scope="module", params=["synthetic", "historical"])
def fresh_sqlite_db(request, tmp_path_factory):
    """
    Creates a temporary SQLite database, runs DDL schema, and populates
    from raw and clean data to ensure testing is completely independent
    of any pre-existing bundled database file.
    """
    historical = request.param == "historical"
    raw_csv = "data/raw/ab_data.csv"
    countries_csv = "data/raw/countries.csv"

    if historical and not (os.path.exists(raw_csv) and os.path.exists(countries_csv)):
        pytest.skip("Historical reconciliation requires both documented CSVs")

    temp_db_path = str(tmp_path_factory.mktemp(request.param) / "experiment.db")
    initialize_database(temp_db_path, schema_path="sql/01_schema.sql")

    if historical:
        raw_df = pd.read_csv(raw_csv)
        countries_df = pd.read_csv(countries_csv)
    else:
        # Include a mismatched repeat with a different outcome.
        raw_df = pd.DataFrame(
            {
                "user_id": [1, 2, 3, 4, 2],
                "timestamp": ["2017-01-01 10:00:00"] * 5,
                "group": ["control", "control", "treatment", "treatment", "control"],
                "landing_page": ["old_page", "old_page", "new_page", "new_page", "new_page"],
                "converted": [0, 1, 0, 0, 0],
            }
        )
        countries_df = pd.DataFrame({"user_id": [1, 2, 3, 4], "country": ["US", "US", "UK", "CA"]})
    clean_df = clean_matched_filter_cohort(raw_df)
    populate_database(temp_db_path, raw_df=raw_df, clean_df=clean_df, countries_df=countries_df)
    return temp_db_path, historical


def test_sql_and_python_metrics_reconciliation(fresh_sqlite_db):
    db_path, _ = fresh_sqlite_db
    reconciliation = reconcile_sql_and_python_metrics(db_path)

    assert reconciliation["all_reconciled"] is True
    assert reconciliation["n_control"]["match"] is True
    assert reconciliation["conv_control"]["match"] is True
    assert reconciliation["cr_control"]["match"] is True
    assert reconciliation["n_treatment"]["match"] is True
    assert reconciliation["conv_treatment"]["match"] is True
    assert reconciliation["cr_treatment"]["match"] is True
    assert reconciliation["absolute_difference"]["match"] is True
    assert reconciliation["relative_lift_pct"]["match"] is True


def test_sql_data_quality_audit_queries(fresh_sqlite_db):
    db_path, historical = fresh_sqlite_db
    # Verify zero duplicate users in clean_events
    clean_dupes_query = (
        "SELECT user_id, COUNT(*) FROM clean_events GROUP BY user_id HAVING COUNT(*) > 1;"
    )
    dupes_df = execute_query(db_path, clean_dupes_query)
    assert len(dupes_df) == 0, "Clean events in SQLite must have zero duplicate user_ids."

    # Test SRM query output
    srm_df = execute_query_from_file(db_path, "sql/04_srm_check.sql")
    assert len(srm_df) == 1
    row = srm_df.iloc[0]
    expected = (145274, 145310, 0.00446) if historical else (2, 2, 0)
    assert tuple(row[["obs_control", "obs_treatment", "chi2_statistic"]]) == pytest.approx(
        expected, abs=1e-4
    )


def test_raw_sql_rebuilds_matched_cohort(fresh_sqlite_db):
    db_path, _ = fresh_sqlite_db
    independent = execute_query(
        db_path,
        """
        WITH matched AS (
            SELECT group_name, converted,
                   ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY timestamp, rowid) AS rn
            FROM raw_events
            WHERE (group_name = 'control' AND landing_page = 'old_page')
               OR (group_name = 'treatment' AND landing_page = 'new_page')
        )
        SELECT group_name, COUNT(*) AS total, SUM(converted) AS conversions
        FROM matched WHERE rn = 1 GROUP BY group_name ORDER BY group_name
    """,
    )
    persisted = execute_query(
        db_path,
        """
        SELECT group_name, COUNT(*) AS total, SUM(converted) AS conversions
        FROM clean_events GROUP BY group_name ORDER BY group_name
    """,
    )
    pd.testing.assert_frame_equal(independent, persisted)
