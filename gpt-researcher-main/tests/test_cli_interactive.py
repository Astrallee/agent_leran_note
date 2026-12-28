import pytest

import cli


def test_query_and_report_type_default_to_interactive_research():
    args = cli.cli.parse_args([])

    assert args.query is None
    assert args.report_type == "research_report"


def test_prompt_for_query_strips_whitespace(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "  research question  ")

    assert cli._prompt_for_query() == "research question"


def test_prompt_for_query_rejects_empty_input(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "  ")

    with pytest.raises(SystemExit):
        cli._prompt_for_query()
