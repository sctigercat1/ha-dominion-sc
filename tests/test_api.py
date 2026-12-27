"""
Tests for logins that hold more than one Dominion account.

Covers issue #2 (an old closed account next to the active one) and choosing
between several open accounts. Every value below is made up.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.dominionsc.api import (
    AccountChoice,
    AccountSelectionRequired,
    ApiException,
    DominionSC,
    DominionSCURLHandler,
    InvalidAuth,
    UnsupportedAccounts,
    choose_account,
    find_loaded_account,
)

CUSTOMER = "JANE DOE"
PAGE = '<input name="__RequestVerificationToken" type="hidden" value="tok" />'
SELECTED = json.dumps({"data": True, "fieldMessages": [], "responseType": 0})
SELECT_URL = "/fusionapi/AccountManagementWebApi/SelectAccount/"


def _account(
    ending: str,
    address: str,
    encrypted: str,
    *,
    closed: bool = False,
    final_bill: bool | None = None,
) -> dict[str, Any]:
    """Build one ``accountListing`` entry shaped like Dominion's."""
    return {
        "accountNumberFormatted": ending,
        "accountNumber": encrypted,
        "accountStatus": "B" if closed else "A",
        "accountType": "R",
        "closedAccount": closed,
        "finalBill": closed if final_bill is None else final_bill,
        "serviceAddress": address,
    }


OPEN = _account("7-4410", "1 MAIN ST APT 110", "encrypted-open")
CLOSED = _account("3-9052", "1 MAIN ST APT 112", "encrypted-closed", closed=True)
OTHER = _account("8-2071", "2 OAK ST", "encrypted-other")

OPEN_CHOICE = AccountChoice("7-4410", "1 MAIN ST APT 110")
CLOSED_CHOICE = AccountChoice("3-9052", "1 MAIN ST APT 112")
OTHER_CHOICE = AccountChoice("8-2071", "2 OAK ST")

# What InitAccount calls the loaded account: address plus masked number.
LOADED = {
    "encrypted-open": "1 MAIN ST APT 110 (*-****-***7-4410)",
    "encrypted-closed": "1 MAIN ST APT 112 (*-****-***3-9052)",
    "encrypted-other": "2 OAK ST (*-****-***8-2071)",
}
PERSONAL = (CUSTOMER, "MAIN ST", "OAK ST", "4410", "9052", "2071", "encrypted")


def _listing(*accounts: dict[str, Any], single: bool = False) -> dict[str, Any]:
    return {
        "singleAccount": single,
        "customerName": CUSTOMER,
        "accountListing": list(accounts),
    }


class FakeDominion:
    """Answers every request a login makes and remembers what was asked."""

    def __init__(
        self,
        listing: dict[str, Any],
        *,
        select_response: str = SELECTED,
        init_response: str | None = None,
        loaded_override: str | None = None,
    ) -> None:
        """Set what the fake serves and how its answers can be bent."""
        self.listing = listing
        self.select_response = select_response
        self.init_response = init_response
        self.loaded_override = loaded_override
        self.calls: list[tuple[str, str, Any]] = []
        self.selected: str | None = None

    @property
    def urls(self) -> list[str]:
        """Return the URL of every request made so far."""
        return [url for _, url, _ in self.calls]

    async def call_api(  # noqa: PLR0911
        self,
        handler: object,
        method: str,
        url: str,
        headers: dict[str, str],
        json_data: dict[str, Any] | None = None,
    ) -> str:
        """Answer one request the way Dominion would."""
        self.calls.append((method, url, json_data))
        if url.endswith("/access/#login") or url.rstrip("/").endswith("com"):
            return PAGE
        if "Authenticate" in url:
            return json.dumps({"data": {"status": "twoFA"}})
        if "Verify2FAToken" in url:
            return json.dumps({"data": True})
        if "GetAccountListing" in url:
            return json.dumps({"data": self.listing})
        if SELECT_URL in url:
            self.selected = (json_data or {}).get("EncryptedAccountNumber")
            return self.select_response
        if "InitAccount" in url:
            if self.init_response is not None:
                return self.init_response
            loaded = self.loaded_override or LOADED.get(
                self.selected, "1 MAIN ST APT 110 (*-****-***7-4410)"
            )
            return json.dumps(
                {"data": {"account": {"serviceAddressAndAccountNo": loaded}}}
            )
        if "GetBidgelySDKInit" in url:
            return json.dumps({"data": {"payload": "enc"}})
        if "wc-session" in url:
            return json.dumps(
                {
                    "payload": {
                        "tokenDetails": {"accessToken": "token"},
                        "userProfileDetails": {"userId": "user"},
                        "userTypeDetails": {
                            "measurementToUserTypeMappings": [
                                {"measurementType": "ELECTRIC"}
                            ]
                        },
                    }
                }
            )
        msg = f"unexpected request: {url}"
        raise AssertionError(msg)


async def _login(
    fake: FakeDominion, account: AccountChoice | None = None
) -> DominionSC:
    api = DominionSC(MagicMock(), "user", "pass", {"tfa_token": "tfa"}, account)

    async def call_api(self, method, url, headers, json_data=None) -> str:  # noqa: ANN001
        return await fake.call_api(self, method, url, headers, json_data)

    with patch.object(DominionSCURLHandler, "call_api", new=call_api):
        await api.async_login()
    return api


def _index(fake: FakeDominion, needle: str) -> int:
    return next(i for i, url in enumerate(fake.urls) if needle in url)


def _assert_no_personal_details(message: str) -> None:
    for private in PERSONAL:
        assert private not in message


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------


async def test_single_account_login_is_unchanged() -> None:
    """No SelectAccount request is sent for a single-account login."""
    fake = FakeDominion(_listing(single=True))

    api = await _login(fake)

    assert not any(SELECT_URL in url for url in fake.urls)
    assert api.accounts == [["ELECTRIC"], LOADED["encrypted-open"]]


async def test_one_open_and_one_closed_account_logs_in() -> None:
    """Issue #2: the closed account is ignored and the open one is used."""
    fake = FakeDominion(_listing(CLOSED, OPEN))

    api = await _login(fake)

    assert api.accounts == [["ELECTRIC"], LOADED["encrypted-open"]]


async def test_open_account_is_selected_before_it_is_loaded() -> None:
    """SelectAccount names the open account's encrypted number, then InitAccount."""
    fake = FakeDominion(_listing(CLOSED, OPEN))

    await _login(fake)

    method, _, body = fake.calls[_index(fake, SELECT_URL)]
    assert method == "post"
    assert body == {"EncryptedAccountNumber": "encrypted-open", "_df": ""}
    assert _index(fake, SELECT_URL) < _index(fake, "InitAccount")


async def test_account_on_its_final_bill_is_not_open() -> None:
    """An account that is not closed yet but on its final bill is skipped."""
    ending = _account(
        "3-9052", "1 MAIN ST APT 112", "encrypted-closed", closed=False, final_bill=True
    )
    fake = FakeDominion(_listing(ending, OPEN))

    await _login(fake)

    assert fake.selected == "encrypted-open"


async def test_refused_selection_stops_login() -> None:
    """If Dominion does not confirm the selection, nothing is loaded."""
    fake = FakeDominion(
        _listing(CLOSED, OPEN), select_response=json.dumps({"data": False})
    )

    with pytest.raises(ApiException, match="did not accept"):
        await _login(fake)

    assert not any("InitAccount" in url for url in fake.urls)


async def test_unreadable_selection_response_stops_login() -> None:
    """A SelectAccount answer that can't be read stops the login."""
    fake = FakeDominion(_listing(CLOSED, OPEN), select_response="<html>nope</html>")

    with pytest.raises(ApiException, match="decode SelectAccount"):
        await _login(fake)


async def test_open_account_without_identifier_stops_login() -> None:
    """Without an encrypted number there is nothing to select with."""
    nameless = dict(OPEN)
    del nameless["accountNumber"]
    fake = FakeDominion(_listing(CLOSED, nameless))

    with pytest.raises(ApiException, match="no identifier"):
        await _login(fake)


async def test_closed_account_loaded_instead_of_open_one_stops_login() -> None:
    """Never carry on with the closed account's data."""
    fake = FakeDominion(
        _listing(CLOSED, OPEN), loaded_override=LOADED["encrypted-closed"]
    )

    with pytest.raises(UnsupportedAccounts) as excinfo:
        await _login(fake)

    _assert_no_personal_details(str(excinfo.value))


async def test_unrecognised_loaded_account_continues(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """If the loaded account can't be matched to the listing, warn and carry on."""
    fake = FakeDominion(_listing(CLOSED, OPEN), loaded_override="SOMETHING ELSE")

    api = await _login(fake)

    assert api.accounts[1] == "SOMETHING ELSE"
    assert "Could not confirm which account" in caplog.text


async def test_unreadable_account_summary_hides_the_response() -> None:
    """A failure to load the chosen account must not echo the response."""
    unreadable = json.dumps({"data": {"account": {"customerName": CUSTOMER}}})
    fake = FakeDominion(_listing(CLOSED, OPEN), init_response=unreadable)

    with pytest.raises(ApiException) as excinfo:
        await _login(fake)

    _assert_no_personal_details(str(excinfo.value))


async def test_chosen_account_is_used_among_open_accounts() -> None:
    """A stored choice picks between several open accounts."""
    fake = FakeDominion(_listing(OPEN, OTHER))

    api = await _login(fake, OTHER_CHOICE)

    assert fake.selected == "encrypted-other"
    assert api.accounts[1] == LOADED["encrypted-other"]


async def test_closed_choice_falls_back_to_the_one_open_account() -> None:
    """When the chosen account has closed, a single open account is used."""
    fake = FakeDominion(_listing(CLOSED, OPEN))

    await _login(fake, CLOSED_CHOICE)

    assert fake.selected == "encrypted-open"


# ---------------------------------------------------------------------------
# Choosing
# ---------------------------------------------------------------------------


async def test_several_open_accounts_need_a_choice() -> None:
    """Two open accounts are offered, as a kind of InvalidAuth for re-sign-in."""
    fake = FakeDominion(_listing(OPEN, OTHER, CLOSED))

    with pytest.raises(AccountSelectionRequired) as excinfo:
        await _login(fake)

    assert excinfo.value.accounts == [OPEN_CHOICE, OTHER_CHOICE]
    assert isinstance(excinfo.value, InvalidAuth)
    _assert_no_personal_details(str(excinfo.value))
    assert not any(SELECT_URL in url for url in fake.urls)


async def test_unusable_choice_among_open_accounts_needs_a_new_choice() -> None:
    """A stored choice that matches no open account is not guessed at."""
    gone = AccountChoice("9-9999", "9 ELM ST")

    with pytest.raises(AccountSelectionRequired):
        choose_account(_listing(OPEN, OTHER), gone)


def test_no_open_account_is_refused_without_personal_details() -> None:
    """Nothing open is an error of its own, not a bad password."""
    with pytest.raises(UnsupportedAccounts) as excinfo:
        choose_account(_listing(CLOSED))

    assert not isinstance(excinfo.value, InvalidAuth)
    assert "closed=True" in str(excinfo.value)
    _assert_no_personal_details(str(excinfo.value))


def test_choice_is_told_apart_by_address_when_endings_match() -> None:
    """Two accounts can share the end of their number; the address decides."""
    first = _account("7-4410", "1 MAIN ST", "encrypted-a")
    second = _account("7-4410", "2 OAK ST", "encrypted-b")

    chosen = choose_account(
        _listing(first, second), AccountChoice("7-4410", "2 OAK ST")
    )

    assert chosen is second


def test_same_ending_and_unknown_address_needs_a_new_choice() -> None:
    """If the address can't settle it, ask again rather than guess."""
    first = _account("7-4410", "1 MAIN ST", "encrypted-a")
    second = _account("7-4410", "2 OAK ST", "encrypted-b")

    with pytest.raises(AccountSelectionRequired):
        choose_account(_listing(first, second), AccountChoice("7-4410", "3 PINE RD"))


# ---------------------------------------------------------------------------
# AccountChoice and matching what was loaded
# ---------------------------------------------------------------------------


def test_account_choice_is_stored_and_rebuilt() -> None:
    """A choice survives being stored in a config entry."""
    assert AccountChoice.from_dict(OPEN_CHOICE.as_dict()) == OPEN_CHOICE


@pytest.mark.parametrize(
    "stored",
    [
        None,
        "text",
        {},
        {"account_ending": 1, "service_address": "x"},
        {"account_ending": "", "service_address": ""},
    ],
)
def test_unusable_stored_choice_is_ignored(stored: Any) -> None:
    """Anything that isn't a usable choice reads as no choice."""
    assert AccountChoice.from_dict(stored) is None


def test_account_choice_label() -> None:
    """The label shows what the customer sees on the website."""
    assert OPEN_CHOICE.label == "1 MAIN ST APT 110 (account ending 7-4410)"
    assert AccountChoice("7-4410", "").label == "Account ending 7-4410"
    assert AccountChoice("", "1 MAIN ST").label == "1 MAIN ST"


def test_loaded_account_is_matched_in_the_format_dominion_uses() -> None:
    """Address plus masked number matches the right listed account."""
    listing = _listing(CLOSED, OPEN, OTHER)
    assert find_loaded_account(LOADED["encrypted-open"], listing) is OPEN


def test_similar_addresses_are_told_apart() -> None:
    """``1 MAIN ST`` must not match ``11 MAIN ST``."""
    short = _account("1-1111", "1 MAIN ST", "encrypted-a")
    long = _account("2-2222", "11 MAIN ST", "encrypted-b")

    assert (
        find_loaded_account("11 MAIN ST (*-****-***2-2222)", _listing(short, long))
        is long
    )


def test_loaded_account_with_a_shared_ending_is_matched_by_address() -> None:
    """An account fitting on address and number beats one fitting on one."""
    first = _account("7-4410", "1 MAIN ST", "encrypted-a")
    second = _account("7-4410", "2 OAK ST", "encrypted-b")

    assert (
        find_loaded_account("2 OAK ST (*-****-***7-4410)", _listing(first, second))
        is second
    )


# ---------------------------------------------------------------------------
# Scaling readings by the feed's powerOfTenMultiplier
# ---------------------------------------------------------------------------


def _reading_type(multiplier: int | None) -> str:
    """Build a ReadingType entry, with or without a multiplier element."""
    element = (
        ""
        if multiplier is None
        else f"<espi:powerOfTenMultiplier>{multiplier}</espi:powerOfTenMultiplier>"
    )
    return (
        "<entry><title>ReadingType</title><content><espi:ReadingType>"
        f"<espi:uom>119</espi:uom>{element}"
        "</espi:ReadingType></content></entry>"
    )


def _interval_entry(values: list[int], *, start: int = 1786579200) -> str:
    """Build an Interval Consumption entry with one hourly reading per value."""
    readings = "".join(
        "<espi:IntervalReading><espi:timePeriod>"
        f"<espi:start>{start + index * 3600}</espi:start>"
        "<espi:duration>3600</espi:duration>"
        f"</espi:timePeriod><espi:value>{value}</espi:value></espi:IntervalReading>"
        for index, value in enumerate(values)
    )
    return (
        "<entry><title>Interval Consumption. Start: 2026-08-13 00:00:00</title>"
        f"<content><espi:IntervalBlock>{readings}</espi:IntervalBlock></content></entry>"
    )


def _feed(*entries: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:espi="http://naesb.org/espi">'
        + "".join(entries)
        + "</feed>"
    )


async def _consumption(xml: str, account: str = "GAS") -> list[float]:
    """Parse a feed with the real parser and return the consumption values."""
    api = DominionSC(MagicMock(), "user", "pass")
    api.user_id = "user"
    with patch.object(api, "_async_get_request", AsyncMock(return_value=xml)):
        reads = await api.async_get_usage_reads(
            account, date(2026, 8, 13), date(2026, 8, 14)
        )
    return [read.consumption for read in reads]


async def test_gas_readings_are_scaled_by_the_feed_multiplier() -> None:
    """Raw gas values are thousandths of a cubic foot: 14000 is 14 ft^3."""
    feed = _feed(_reading_type(-3), _interval_entry([14000, 0, 5, 140]))

    assert await _consumption(feed) == [14.0, 0.0, 0.005, 0.14]


async def test_electric_readings_without_a_multiplier_are_unchanged() -> None:
    """Electric feeds declare no multiplier, so values stay in Wh as reported."""
    feed = _feed(_interval_entry([450, 0, 1275]))

    assert await _consumption(feed, "ELECTRIC") == [450.0, 0.0, 1275.0]


async def test_reading_type_without_a_multiplier_element_means_zero() -> None:
    """A ReadingType that says nothing about scale leaves values as they are."""
    feed = _feed(_reading_type(None), _interval_entry([450, 460]))

    assert await _consumption(feed, "ELECTRIC") == [450.0, 460.0]


async def test_positive_multiplier_scales_up() -> None:
    """A positive power of ten multiplies."""
    feed = _feed(_reading_type(1), _interval_entry([450, 460]))

    assert await _consumption(feed) == [4500.0, 4600.0]


async def test_conflicting_multipliers_apply_no_scaling_and_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """If the feed disagrees with itself, values are left alone, loudly."""
    feed = _feed(_reading_type(-3), _reading_type(0), _interval_entry([14000, 5]))

    assert await _consumption(feed) == [14000.0, 5.0]
    assert "several different scale factors" in caplog.text


async def test_feed_with_a_single_entry_is_read() -> None:
    """One lone entry is a dict, not a list, in the parsed XML."""
    feed = _feed(_interval_entry([450, 460]))

    assert await _consumption(feed, "ELECTRIC") == [450.0, 460.0]
