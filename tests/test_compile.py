"""Compiler cases: the SQL it builds must validate, run, and equal a hand-written reference."""

from __future__ import annotations

from typing import Any

import pytest
from hmda_contract import Contract

from hmda_olap_agent import prompts
from hmda_olap_agent.pipeline.compile import NotCompilableError, compile_plan
from hmda_olap_agent.pipeline.plan import Filter
from hmda_olap_agent.pipeline.validate import Policy, validate
from hmda_olap_agent.runner_client import HttpRunner
from tests.stubs import make_plan

YEAR_2023 = Filter(dimension="activity_year", op="=", values=["2023"])

# (plan overrides, hand-written reference SQL)
CASES: dict[str, tuple[dict[str, Any], str]] = {
    "single metric": (
        {"metric_ids": ["applications"]},
        "SELECT COUNT(*) FROM fact_application WHERE action_taken <> 6",
    ),
    "filter casts year to a number": (
        {"metric_ids": ["originations"], "filters": [YEAR_2023]},
        "SELECT COUNT(*) FROM fact_application WHERE action_taken = 1 AND activity_year = 2023",
    ),
    "dimension joins its table": (
        {"metric_ids": ["denial_rate"], "dimensions": ["state_code"]},
        "SELECT state_code, SUM(CASE WHEN action_taken = 3 THEN 1 ELSE 0 END) * 1.0 "
        "/ SUM(CASE WHEN action_taken IN (1, 2, 3) THEN 1 ELSE 0 END) FROM fact_application "
        "JOIN dim_geography USING (geography_key) GROUP BY state_code ORDER BY state_code",
    ),
    "two metrics, filter on another dimension": (
        {
            "metric_ids": ["applications", "origination_rate"],
            "dimensions": ["activity_year"],
            "filters": [Filter(dimension="loan_type_name", op="in", values=["Conventional", "FHA insured"])],
        },
        "SELECT activity_year, COUNT(*) FILTER (WHERE action_taken <> 6), "
        "COUNT(*) FILTER (WHERE action_taken = 1) * 1.0 / COUNT(*) FILTER (WHERE action_taken <> 6) "
        "FROM fact_application JOIN dim_loan_product USING (loan_product_key) "
        "WHERE loan_type_name IN ('Conventional', 'FHA insured') GROUP BY activity_year ORDER BY activity_year",
    ),
    "short label resolves to the stored one": (
        {"metric_ids": ["denial_rate"], "filters": [Filter(dimension="loan_type_name", op="=", values=["fha"])]},
        "SELECT COUNT(*) FILTER (WHERE action_taken = 3) * 1.0 / COUNT(*) FILTER (WHERE action_taken IN (1, 2, 3)) "
        "FROM fact_application JOIN dim_loan_product USING (loan_product_key) WHERE loan_type_name = 'FHA insured'",
    ),
    "not-equal filter": (
        {"metric_ids": ["median_loan_amount"], "filters": [Filter(dimension="state_code", op="!=", values=["DC"])]},
        "SELECT MEDIAN(loan_amount) FROM fact_application JOIN dim_geography USING (geography_key) "
        "WHERE action_taken <> 6 AND state_code <> 'DC'",
    ),
    "action dimension shares its key with the metric": (
        {"metric_ids": ["applications"], "dimensions": ["action_taken_name"]},
        "SELECT action_taken_name, COUNT(*) FILTER (WHERE action_taken <> 6) FROM fact_application "
        "JOIN dim_action USING (action_taken) GROUP BY action_taken_name ORDER BY action_taken_name",
    ),
    "top-N orders by the metric": (
        {
            "metric_ids": ["originations"], "dimensions": ["lender_name"], "filters": [YEAR_2023],
            "order_by_metric": "originations", "descending": True, "limit": 1,
        },
        "SELECT lender_name, COUNT(*) AS n FROM fact_application JOIN dim_lender USING (lender_key) "
        "WHERE action_taken = 1 AND activity_year = 2023 GROUP BY lender_name ORDER BY n DESC, lender_name LIMIT 1",
    ),
    "share within the other dimensions": (
        {"metric_ids": ["share_by_purpose"], "dimensions": ["activity_year", "loan_purpose_name"]},
        "SELECT activity_year, loan_purpose_name, COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY activity_year) "
        "FROM fact_application JOIN dim_loan_product USING (loan_product_key) WHERE action_taken = 1 "
        "GROUP BY activity_year, loan_purpose_name ORDER BY activity_year, loan_purpose_name",
    ),
    "average rate ignores records without one": (
        {"metric_ids": ["avg_interest_rate"]},
        "SELECT AVG(interest_rate) FROM fact_application WHERE action_taken = 1 AND interest_rate IS NOT NULL",
    ),
    "median income": (
        {"metric_ids": ["median_income"], "dimensions": ["activity_year"]},
        "SELECT activity_year, MEDIAN(income_thousands) FROM fact_application WHERE action_taken <> 6 "
        "GROUP BY activity_year ORDER BY activity_year",
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", CASES)
def test_compiled_sql_matches_a_hand_written_reference(
    case: str, contract: Contract, policy: Policy, runner: HttpRunner
) -> None:
    overrides, reference = CASES[case]

    sql = compile_plan(make_plan(**overrides), contract)
    compiled = runner.query(validate(sql, policy).sql)

    assert compiled.rows == runner.query(reference).rows
    assert compiled.rows, "a reference that returns nothing proves nothing"


def test_sensitive_dimension_adds_a_count_and_small_groups_disappear(
    contract: Contract, policy: Policy, runner: HttpRunner
) -> None:
    plan = make_plan(metric_ids=["denial_rate"], dimensions=["derived_race"])

    validated = validate(compile_plan(plan, contract), policy)
    result = runner.query(validated.sql)

    assert result.columns == ["derived_race", "denial_rate", "record_count"]
    assert {row[0] for row in result.rows} == {"White", "Asian"}  # "Joint" has 10 records
    assert all(row[2] >= 30 for row in result.rows)


def test_sensitive_filter_also_adds_a_count(contract: Contract, policy: Policy) -> None:
    plan = make_plan(
        metric_ids=["applications"], filters=[Filter(dimension="derived_sex", op="=", values=["Female"])]
    )

    validated = validate(compile_plan(plan, contract), policy)

    assert "COUNT(*) AS record_count" in validated.sql
    assert validated.suppressed


def test_filter_values_are_escaped_literals(contract: Contract, policy: Policy, runner: HttpRunner) -> None:
    hostile = "x' OR 1=1; DROP TABLE fact_application; --"
    plan = make_plan(filters=[Filter(dimension="lender_name", op="=", values=[hostile])])

    result = runner.query(validate(compile_plan(plan, contract), policy).sql)

    assert result.rows == [[0]]


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"metric_ids": []}, "no metric"),
        ({"metric_ids": ["profit_margin"]}, "metric not in contract"),
        ({"dimensions": ["credit_score"]}, "dimension not in contract"),
        ({"metric_ids": ["originations"], "dimensions": ["action_taken_name"]}, "cannot be grouped by"),
        (
            {"metric_ids": ["denial_rate"], "filters": [Filter(dimension="action_taken_name", op="=", values=["x"])]},
            "cannot be filtered by",
        ),
        ({"metric_ids": ["share_by_purpose"]}, "must be grouped by loan_purpose_name"),
        ({"filters": [Filter(dimension="activity_year", op="=", values=["last year"])]}, "not a number"),
        ({"order_by_metric": "denial_rate"}, "order_by_metric"),
        ({"metric_ids": ["denial_rate"], "needs_calculation": True}, "calculation across metric values"),
        ({"filters": [Filter(dimension="loan_type_name", op="=", values=["jumbo"])]}, "is not a value of"),
        ({"filters": [Filter(dimension="loan_type_name", op="=", values=["guaranteed"])]}, "is not a value of"),
    ],
    ids=["no-metric", "unknown-metric", "unknown-dimension", "dimension-not-allowed", "filter-not-allowed",
         "share-without-its-dimension", "non-numeric-year", "ranking-by-unrequested-metric", "calculation-across-values",
         "unknown-coded-value", "ambiguous-coded-value"],
)  # fmt: skip
def test_plans_outside_the_contract_are_not_compilable(
    overrides: dict[str, Any], reason: str, contract: Contract
) -> None:
    with pytest.raises(NotCompilableError, match=reason):
        compile_plan(make_plan(**overrides), contract)


def test_every_metric_compiles_validates_and_runs(
    contract: Contract, policy: Policy, runner: HttpRunner
) -> None:
    for metric in contract.semantic.metrics:
        dimensions = [metric.share_over] if metric.share_over else []
        sql = compile_plan(make_plan(metric_ids=[metric.id], dimensions=dimensions), contract)

        assert runner.query(validate(sql, policy).sql).rows, metric.id


def test_every_curated_example_validates_and_runs(policy: Policy, runner: HttpRunner) -> None:
    examples = prompts.examples()

    assert len(examples) >= 15
    for example in examples:
        runner.query(validate(example.sql, policy).sql)  # raises if rejected or broken
