"""Live ClobClient initialization: the deposit wallet (POLY_1271) is wired in
via funder + signature_type=3. py_clob_client_v2 is an optional dependency, so we
inject fakes into sys.modules and assert the init kwargs."""
import logging
import sys
import types

import pytest

from locus import config
from locus.core import executor
from locus.markets.gamma import Market


def _signal(bet_amount: float = 25.0):
    market = Market(
        condition_id="0xabc",
        question="Will it rain tomorrow?",
        category="weather",
        yes_price=0.5,
        no_price=0.5,
        volume=10_000.0,
        end_date="2026-12-31",
        active=True,
        tokens=[],
    )
    return executor.Signal(
        market=market,
        claude_score=0.7,
        market_price=0.5,
        edge=0.2,
        side="YES",
        bet_amount=bet_amount,
        reasoning="test",
        headlines="test headline",
    )


def _install_fake_clob(monkeypatch, captured):
    """Stub out py_clob_client_v2 so _execute_live can construct a client and we
    can capture the constructor kwargs. The fake returns an empty book so the
    flow stops early (status 'skipped_empty_book') before any real order."""

    class FakeClobClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def create_or_derive_api_key(self):
            return "creds"

        def set_api_creds(self, creds):
            pass

        def get_market(self, condition_id):
            return {"tokens": [{"token_id": "tok-1", "outcome": "YES"},
                               {"token_id": "tok-no", "outcome": "NO"}]}

        def get_neg_risk(self, token_id):
            return False

        def get_order_book(self, token_id):
            return types.SimpleNamespace(bids=[], asks=[])

    class FakeBuilderConfig:
        def __init__(self, builder_address: str = "", builder_code: str = ""):
            self.builder_address = builder_address
            self.builder_code = builder_code

    mod = types.ModuleType("py_clob_client_v2")
    clob_types = types.ModuleType("py_clob_client_v2.clob_types")
    clob_types.BuilderConfig = FakeBuilderConfig
    mod.clob_types = clob_types
    mod.ClobClient = FakeClobClient
    mod.OrderArgs = object
    mod.OrderType = types.SimpleNamespace(GTC="GTC", FOK="FOK", FAK="FAK", GTD="GTD")
    mod.Side = types.SimpleNamespace(BUY="BUY", SELL="SELL")
    mod.PartialCreateOrderOptions = object

    monkeypatch.setitem(sys.modules, "py_clob_client_v2", mod)
    monkeypatch.setitem(sys.modules, "py_clob_client_v2.clob_types", clob_types)


def test_client_initialized_with_deposit_wallet_signature(tmp_db, monkeypatch):
    monkeypatch.setattr(config, "DRY_RUN", False)
    monkeypatch.setattr(config, "DAILY_SPEND_LIMIT_USD", 1000.0)
    monkeypatch.setattr(config, "POLYMARKET_PRIVATE_KEY", "0xprivkey")
    monkeypatch.setattr(config, "POLYMARKET_FUNDER_ADDRESS", "0xdepositwallet")
    monkeypatch.setattr(config, "POLYMARKET_SIGNATURE_TYPE", 3)
    monkeypatch.setattr(executor, "get_token_id", lambda market, side: "tok-1")

    captured = {}
    _install_fake_clob(monkeypatch, captured)

    result = executor.execute_trade(_signal())

    # The empty fake book stops the flow after the client is built.
    assert result["status"] == "skipped_empty_book"
    assert captured["funder"] == "0xdepositwallet"
    assert captured["signature_type"] == 3
    assert captured["key"] == "0xprivkey"
    assert captured["chain_id"] == 137


def test_eoa_wallet_omits_funder_and_signature(tmp_db, monkeypatch):
    monkeypatch.setattr(config, "DRY_RUN", False)
    monkeypatch.setattr(config, "DAILY_SPEND_LIMIT_USD", 1000.0)
    monkeypatch.setattr(config, "POLYMARKET_PRIVATE_KEY", "0xprivkey")
    monkeypatch.setattr(config, "POLYMARKET_FUNDER_ADDRESS", "")
    monkeypatch.setattr(executor, "get_token_id", lambda market, side: "tok-1")

    captured = {}
    _install_fake_clob(monkeypatch, captured)

    result = executor.execute_trade(_signal())

    assert result["status"] == "skipped_empty_book"
    assert "funder" not in captured
    assert "signature_type" not in captured
    assert "builder_config" not in captured


_VALID_HEX = "A1b2C3d4" * 8
_VALID_LOWER = f"0x{_VALID_HEX.lower()}"


@pytest.mark.parametrize("raw_val", ["", "   \t\n  "])
def test_blank_builder_code_omits_builder_config(tmp_db, monkeypatch, raw_val):
    monkeypatch.setattr(config, "DRY_RUN", False)
    monkeypatch.setattr(config, "DAILY_SPEND_LIMIT_USD", 1000.0)
    monkeypatch.setattr(config, "POLYMARKET_PRIVATE_KEY", "0xprivkey")
    monkeypatch.setattr(config, "POLYMARKET_FUNDER_ADDRESS", "0xdepositwallet")
    monkeypatch.setattr(config, "POLYMARKET_BUILDER_CODE", raw_val, raising=False)
    monkeypatch.delenv("POLYMARKET_BUILDER_CODE", raising=False)
    monkeypatch.setattr(executor, "get_token_id", lambda market, side: "tok-1")

    captured = {}
    _install_fake_clob(monkeypatch, captured)

    result = executor.execute_trade(_signal())

    assert result["status"] == "skipped_empty_book"
    assert "builder_config" not in captured


@pytest.mark.parametrize("use_env", [False, True])
@pytest.mark.parametrize("raw_val", [f"  0X{_VALID_HEX} ", f"  {_VALID_HEX} "])
def test_valid_builder_code_normalized_and_attached(tmp_db, monkeypatch, use_env, raw_val):
    monkeypatch.setattr(config, "DRY_RUN", False)
    monkeypatch.setattr(config, "DAILY_SPEND_LIMIT_USD", 1000.0)
    monkeypatch.setattr(config, "POLYMARKET_PRIVATE_KEY", "0xprivkey")
    monkeypatch.setattr(config, "POLYMARKET_FUNDER_ADDRESS", "")
    monkeypatch.setattr(executor, "get_token_id", lambda market, side: "tok-1")
    if use_env:
        monkeypatch.setattr(config, "POLYMARKET_BUILDER_CODE", "", raising=False)
        monkeypatch.setenv("POLYMARKET_BUILDER_CODE", raw_val)
    else:
        monkeypatch.setattr(config, "POLYMARKET_BUILDER_CODE", raw_val, raising=False)

    captured = {}
    _install_fake_clob(monkeypatch, captured)

    result = executor.execute_trade(_signal())

    assert result["status"] == "skipped_empty_book"
    assert "builder_config" in captured
    assert captured["builder_config"].builder_code == _VALID_LOWER


@pytest.mark.parametrize(
    "bad_val",
    [
        "not-hex",
        "0x1234",
        "0x" + ("ab" * 33),
        "0x" + ("0" * 64),
        "0" * 64,
    ],
)
def test_invalid_or_zero_builder_code_warns_and_is_ignored(tmp_db, monkeypatch, caplog, bad_val):
    monkeypatch.setattr(config, "DRY_RUN", False)
    monkeypatch.setattr(config, "DAILY_SPEND_LIMIT_USD", 1000.0)
    monkeypatch.setattr(config, "POLYMARKET_PRIVATE_KEY", "0xprivkey")
    monkeypatch.setattr(config, "POLYMARKET_FUNDER_ADDRESS", "0xdepositwallet")
    monkeypatch.setattr(config, "POLYMARKET_BUILDER_CODE", bad_val, raising=False)
    monkeypatch.setattr(executor, "get_token_id", lambda market, side: "tok-1")

    captured = {}
    _install_fake_clob(monkeypatch, captured)

    with caplog.at_level(logging.WARNING, logger=executor.log.name):
        result = executor.execute_trade(_signal())

    assert result["status"] == "skipped_empty_book"
    assert "builder_config" not in captured
    assert any("POLYMARKET_BUILDER_CODE" in rec.message for rec in caplog.records)


def test_incompatible_client_signature_warns_and_skips_builder_config(tmp_db, monkeypatch, caplog):
    monkeypatch.setattr(config, "DRY_RUN", False)
    monkeypatch.setattr(config, "DAILY_SPEND_LIMIT_USD", 1000.0)
    monkeypatch.setattr(config, "POLYMARKET_PRIVATE_KEY", "0xprivkey")
    monkeypatch.setattr(config, "POLYMARKET_FUNDER_ADDRESS", "")
    monkeypatch.setattr(config, "POLYMARKET_BUILDER_CODE", _VALID_LOWER, raising=False)
    monkeypatch.setattr(executor, "get_token_id", lambda market, side: "tok-1")

    captured = {}

    class LegacyClobClient:
        def __init__(self, host, key, chain_id):
            captured["init"] = (host, key, chain_id)

        def create_or_derive_api_key(self):
            return "creds"

        def set_api_creds(self, creds):
            captured["creds"] = creds

        def get_market(self, condition_id):
            return {"tokens": [{"token_id": "tok-1", "outcome": "YES"}]}

        def get_neg_risk(self, token_id):
            return False

        def get_order_book(self, token_id):
            return types.SimpleNamespace(bids=[], asks=[])

    mod = types.ModuleType("py_clob_client_v2")
    mod.ClobClient = LegacyClobClient
    mod.OrderArgs = object
    mod.OrderType = types.SimpleNamespace(GTC="GTC", FOK="FOK", FAK="FAK", GTD="GTD")
    mod.Side = types.SimpleNamespace(BUY="BUY", SELL="SELL")
    mod.PartialCreateOrderOptions = object
    monkeypatch.setitem(sys.modules, "py_clob_client_v2", mod)

    with caplog.at_level(logging.WARNING, logger=executor.log.name):
        result = executor.execute_trade(_signal())

    assert result["status"] == "skipped_empty_book"
    assert captured["creds"] == "creds"
    assert any("builder_config" in rec.message for rec in caplog.records)
