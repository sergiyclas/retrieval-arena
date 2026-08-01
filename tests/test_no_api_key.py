"""Regression guard for the central claim of this project.

The benchmark is useful only if it runs without paying anyone. If a strategy in the
free set ever starts requiring a key, this test fails and the claim in the README stops
being true before it reaches a reader.
"""

import importlib

import pytest

from arena.runner import FREE_STRATEGIES, build_strategies


@pytest.fixture
def no_keys(monkeypatch):
    """An environment with every known API key removed."""
    for variable in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "COHERE_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        monkeypatch.delenv(variable, raising=False)

    import config

    importlib.reload(config)
    yield config
    importlib.reload(config)


def test_free_strategies_declare_no_key_requirement(no_keys):
    for strategy in build_strategies(FREE_STRATEGIES):
        assert strategy.requires_api_key is False, (
            f"{strategy.name} is in FREE_STRATEGIES but requires an API key"
        )


def test_free_strategies_can_be_constructed_without_keys(no_keys):
    """Construction must not read a key at import or init time."""
    strategies = build_strategies(FREE_STRATEGIES)

    assert len(strategies) == len(FREE_STRATEGIES)


def test_config_has_no_keys_in_this_environment(no_keys):
    assert no_keys.OPENAI_API_KEY is None
    assert no_keys.ANTHROPIC_API_KEY is None


def test_free_set_covers_the_core_strategies():
    """The free set is the point of the project, so its membership is pinned."""
    assert set(FREE_STRATEGIES) == {"bm25", "dense", "hybrid-rrf", "dense+rerank"}


def test_unknown_strategy_name_fails_loudly():
    with pytest.raises(SystemExit, match="Unknown strategies"):
        build_strategies(["bm25", "not-a-strategy"])
