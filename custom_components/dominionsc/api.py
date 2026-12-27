"""
Implementation of the dominionenergysc.com API.

This module was previously a separate PyPI dependency (``dominion-sc-power``).
It has been folded directly into this integration so the integration has no
external runtime dependency beyond what Home Assistant/HACS already provides
via ``manifest.json`` requirements (aiohttp, xmltodict).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import re
import time
import zoneinfo
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from typing import Any

import aiohttp
import xmltodict
from aiohttp.client_exceptions import ClientError

_LOGGER = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"
)


def create_cookie_jar() -> aiohttp.CookieJar:
    """Create a cookie jar for DominionSC."""
    return aiohttp.CookieJar(quote_cookie=False)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CannotConnect(Exception):
    """Error to indicate we cannot connect. This is a retryable exception."""

    def __init__(
        self,
        message: str,
        url: str | None = None,
        status: int | None = None,
        response_text: str | None = None,
    ) -> None:
        """Initialize the exception."""
        super().__init__(message)
        self.url = url
        self.status = status
        self.response_text = response_text

    def __str__(self) -> str:
        """Return a string representation of the exception."""
        parts = [super().__str__()]
        if self.url is not None:
            parts.append(f"URL: {self.url}")
        if self.status is not None:
            parts.append(f"Status: {self.status}")
        if self.response_text is not None:
            parts.append(f"Response: {self.response_text}")
        return "\n".join(parts)


class InvalidAuth(Exception):
    """Error to indicate there is invalid auth."""


class MfaChallenge(Exception):
    """Raised when MFA is required and user interaction is needed."""

    def __init__(self, message: str, handler: DominionSCTFAHandler) -> None:
        """Initialize the exception."""
        super().__init__(message)
        self.handler = handler


class UnsupportedAccounts(Exception):
    """
    The login has no open account to use, or Dominion loaded the wrong one.

    This is not an authentication problem (the credentials are fine), so it
    must not be raised as ``InvalidAuth``: that would start a reauth flow that
    can never succeed. Messages must never include the account listing, since
    it holds the customer's name, service addresses, and balances.
    """


class AccountSelectionRequired(InvalidAuth):
    """
    Several accounts are open and the user has to choose one.

    A kind of ``InvalidAuth`` on purpose: when a choice becomes necessary after
    setup (for example a second account is opened), the coordinator's existing
    handling starts re-authentication, whose flow shows the account picker.
    The message carries no customer details; the accounts to choose from are in
    ``accounts``.
    """

    def __init__(self, message: str, accounts: list[AccountChoice]) -> None:
        """Initialize the exception."""
        super().__init__(message)
        self.accounts = accounts


class ApiException(Exception):
    """Raised during problems talking to the API (unexpected response shape)."""

    def __init__(
        self,
        message: str,
        url: str,
        status: int | None = None,
        response_text: str | None = None,
    ) -> None:
        """Initialize the exception."""
        super().__init__(message)
        self.url = url
        self.status = status
        self.response_text = response_text

    def __str__(self) -> str:
        """Return a string representation of the exception."""
        parts = [super().__str__(), f"URL: {self.url}"]
        if self.status is not None:
            parts.append(f"Status: {self.status}")
        if self.response_text is not None:
            parts.append(f"Response: {self.response_text}")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class AccountChoice:
    """
    An account a login can use, named by what the customer sees on the website.

    The listing's own ``accountNumber`` is an encrypted identifier, so a choice
    is stored by the visible "Account Ending" digits plus the service address.
    """

    account_ending: str
    service_address: str

    @property
    def label(self) -> str:
        """Return a description to show the customer."""
        if self.service_address and self.account_ending:
            return f"{self.service_address} (account ending {self.account_ending})"
        return self.service_address or f"Account ending {self.account_ending}"

    def as_dict(self) -> dict[str, str]:
        """Return a form that can be stored."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> AccountChoice | None:
        """Rebuild a stored choice. Return None if there is none or it is unusable."""
        if not isinstance(data, Mapping):
            return None
        account_ending = data.get("account_ending")
        service_address = data.get("service_address")
        if not isinstance(account_ending, str) or not isinstance(service_address, str):
            return None
        if not account_ending and not service_address:
            return None
        return cls(account_ending=account_ending, service_address=service_address)


@dataclasses.dataclass
class UsageRead:
    """A read from the meter that has consumption data."""

    start_time: datetime
    end_time: datetime
    consumption: float  # units: Wh or Ft^3


@dataclasses.dataclass
class CostRead:
    """A read representing Dominion-reported cost for a single interval."""

    start_time: datetime
    end_time: datetime
    cost: float  # units: USD


@dataclasses.dataclass
class Forecast:
    """Forecast data for an account, covering electric and gas where applicable."""

    start_date: date
    end_date: date
    current_date: date
    cost_to_date: float
    forecasted_cost: float
    typical_cost: float


# ---------------------------------------------------------------------------
# Account selection
# ---------------------------------------------------------------------------
#
# A login can hold several accounts, for example the old account (closed, final
# bill pending) next to the new one after moving, or two addresses in use.
# Dominion keeps one account loaded per session; the website switches it with a
# SelectAccount request, which this module sends for the chosen account.


def _as_choice(account: Mapping[str, Any]) -> AccountChoice:
    """Describe a listed account the way the customer sees it."""
    return AccountChoice(
        account_ending=str(account.get("accountNumberFormatted") or ""),
        service_address=str(account.get("serviceAddress") or "").strip(),
    )


def _is_open(account: Mapping[str, Any]) -> bool:
    """Return whether an account is neither closed nor on its final bill."""
    return not account.get("closedAccount") and not account.get("finalBill")


def _describe_accounts(listing: Mapping[str, Any]) -> str:
    """Describe a listing by status flags only, with no personal details."""
    accounts = listing.get("accountListing") or []
    parts = [
        f"status={account.get('accountStatus')!r} "
        f"closed={account.get('closedAccount')!r} "
        f"final_bill={account.get('finalBill')!r}"
        for account in accounts
    ]
    return f"{len(accounts)} account(s) on this login: " + "; ".join(parts)


def _find_choice(
    accounts: list[Mapping[str, Any]], choice: AccountChoice
) -> Mapping[str, Any] | None:
    """Return the listed account a stored choice points at, if exactly one fits."""
    matches = [
        account
        for account in accounts
        if _as_choice(account).account_ending == choice.account_ending
    ]
    if len(matches) > 1:
        # The digits shown are only the end of the number, so two accounts can
        # share them; the address tells them apart.
        matches = [
            account
            for account in matches
            if _as_choice(account).service_address == choice.service_address
        ]
    return matches[0] if len(matches) == 1 else None


def choose_account(
    listing: Mapping[str, Any], preferred: AccountChoice | None = None
) -> Mapping[str, Any]:
    """
    Pick the account to use from a listing that holds several accounts.

    The preferred account is used while it is open. Without one, or once it has
    closed, a single open account is used and several open accounts need a
    choice. Closed accounts are never used.

    :raises AccountSelectionRequired: if several accounts are open and none is chosen
    :raises UnsupportedAccounts: if no account is open
    """
    open_accounts = [
        account for account in listing.get("accountListing") or [] if _is_open(account)
    ]
    if preferred is not None:
        chosen = _find_choice(open_accounts, preferred)
        if chosen is not None:
            return chosen
    if len(open_accounts) == 1:
        return open_accounts[0]
    if not open_accounts:
        raise UnsupportedAccounts(
            "This Dominion Energy SC login has no open accounts. Closed accounts "
            "are ignored; add or reopen an account and reload the integration. "
            f"{_describe_accounts(listing)}"
        )
    raise AccountSelectionRequired(
        "This Dominion Energy SC login has several open accounts and one has to "
        f"be chosen (found {len(open_accounts)} open). {_describe_accounts(listing)}",
        [_as_choice(account) for account in open_accounts],
    )


def find_loaded_account(
    service_address_and_account_no: str, listing: Mapping[str, Any]
) -> Mapping[str, Any] | None:
    """
    Return the listed account that matches what ``InitAccount`` loaded.

    ``InitAccount`` names its account like ``1 MAIN ST APT 110 (*-****-***7-4410)``:
    the address plus a masked number. Returns ``None`` if that can't be told.
    """

    def normalize(value: Any) -> str:
        return re.sub(r"[^A-Z0-9]+", " ", str(value or "").upper()).strip()

    loaded = normalize(service_address_and_account_no)
    loaded_digits = re.sub(r"\D", "", str(service_address_and_account_no or ""))
    by_both = []
    by_either = []
    for account in listing.get("accountListing") or []:
        address = normalize(account.get("serviceAddress"))
        digits = re.sub(r"\D", "", str(account.get("accountNumberFormatted") or ""))
        by_address = bool(address) and f" {address} " in f" {loaded} "
        by_number = len(digits) >= 4 and loaded_digits.endswith(digits[-4:])
        if by_address and by_number:
            by_both.append(account)
        if by_address or by_number:
            by_either.append(account)
    # Two accounts can share an address or the end of a number, so an account
    # that fits on both counts wins over one that fits on only one.
    for matches in (by_both, by_either):
        if len(matches) == 1:
            return matches[0]
    return None


# ---------------------------------------------------------------------------
# Green Button reading scale
# ---------------------------------------------------------------------------
#
# The feed's ``ReadingType`` says what raw ``espi:value`` integers must be
# multiplied by (``10 ** powerOfTenMultiplier``) to reach the unit it names.
# Dominion's gas feed declares a multiplier of -3 with cubic feet as the unit,
# so a raw 14000 is 14 ft^3. Electric's feed declares no multiplier (0).


def _as_list(value: Any) -> list[Any]:
    """Wrap a single xmltodict dict in a list: one child is a dict, many a list."""
    return value if isinstance(value, list) else [value]


def _power_of_ten_multiplier(entry: Any) -> int | None:
    """Return a ``ReadingType`` entry's ``powerOfTenMultiplier``, if it has one."""
    if not isinstance(entry, dict):
        return None
    content = entry.get("content")
    if not isinstance(content, dict):
        return None
    reading_type = content.get("espi:ReadingType")
    if not isinstance(reading_type, dict):
        return None
    raw = reading_type.get("espi:powerOfTenMultiplier")
    try:
        return None if raw is None else int(raw)
    except (TypeError, ValueError):
        return None


def _feed_multiplier(entries: list[Any]) -> int:
    """
    Return the one multiplier that applies to every reading in a feed.

    A missing multiplier means 0 in the ESPI schema. If a feed declared several
    different multipliers it isn't known which applies to which reading, so no
    scaling is applied and a warning is logged, rather than guessing.
    """
    multipliers = {
        multiplier
        for entry in entries
        if (multiplier := _power_of_ten_multiplier(entry)) is not None
    }
    if len(multipliers) > 1:
        _LOGGER.warning(
            "The usage feed declares several different scale factors (%s), so "
            "no scaling is applied and values may be wrong",
            sorted(multipliers),
        )
        return 0
    return next(iter(multipliers), 0)


def _scale_reading(raw: int, multiplier: int) -> float:
    """
    Apply a power-of-ten multiplier to a raw reading.

    Negative powers divide, which is exact for whole numbers where multiplying
    by 0.001 is not.
    """
    if multiplier >= 0:
        return float(raw * 10**multiplier)
    return raw / 10 ** (-multiplier)


# ---------------------------------------------------------------------------
# Low-level HTTP helper
# ---------------------------------------------------------------------------


class DominionSCURLHandler:
    """Centralizes and handles all web communication."""

    def __init__(self, session: aiohttp.ClientSession) -> None:
        """Initialize the handler."""
        self._session = session

    async def call_api(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        json_data: dict[str, str] | None = None,
    ) -> str | None:
        """Return the result of an api call."""
        if method == "post":
            api_func = self._session.post
        elif method == "get":
            api_func = self._session.get
        else:
            raise ValueError(
                f"Improper method for API call: {method}. Must be GET or POST."
            )

        try:
            async with api_func(url, json=json_data, headers=headers) as resp:
                result = await resp.text(encoding="utf-8")
        except aiohttp.ClientError as err:
            raise CannotConnect(
                "Failed to make an API call due to network error.",
                url=url,
                status=getattr(err, "status", None),
                response_text=getattr(err, "text", None),
            ) from err
        return result


# ---------------------------------------------------------------------------
# TFA handling
# ---------------------------------------------------------------------------


class DominionSCTFAHandler:
    """TFA Handler for utility."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        dominion_endpoint: str,
        headers: dict[str, str],
        url_handler: DominionSCURLHandler,
    ) -> None:
        """Initialize the TFA handler."""
        self._session = session
        self._dominion_endpoint: str = dominion_endpoint
        self._headers: dict[str, str] = headers
        self._url_handler: DominionSCURLHandler = url_handler
        self._tfa_options: dict[str, str] = {}

    async def async_get_tfa_options(self) -> dict[str, str]:
        """
        Return a dictionary of TFA options available to the user.

        The key is a stable identifier for the option, and the value is a
        user-friendly description (e.g., {"sms_1": "Text message to ******1234"}).

        The returned dictionary can be empty if no TFA options are available,
        i.e. the utility immediately asks for the code after login.
        """
        tfa_options: dict[str, str] = {}
        tt = str(int(time.time() * 1000))
        url1 = (
            self._dominion_endpoint
            + f"/fusionapi/LoginWebApi/InitAuthentication/?_={tt}"
        )
        r1 = await self._url_handler.call_api("get", url1, self._headers)
        try:
            _tfa_options = json.loads(r1)["data"]["userInfo"]
        except Exception as err:
            raise ApiException(
                "Unable to decode InitAuthentication (TFA) userInfo",
                url=url1,
                response_text=r1,
            ) from err
        tfa_phone = _tfa_options["phoneNumbers"]
        tfa_email = _tfa_options["emailAddresses"]

        if tfa_phone:
            tfa_options[tfa_phone[0]] = tfa_phone[0]

        if tfa_email:
            tfa_options[tfa_email[0]] = tfa_email[0]

        self._tfa_options = tfa_options
        return tfa_options

    async def async_select_tfa_option(self, option_id: str) -> None:
        """
        Select a TFA option and trigger the code delivery.

        :raises CannotConnect: if the selection fails for reasons other than
            bad credentials.
        """
        _LOGGER.debug("Selecting TFA option %s", option_id)
        url1 = self._dominion_endpoint + "/fusionapi/LoginWebApi/SendPINCode/"
        data1 = {"sendMethod": option_id, "_df": ""}
        r1 = await self._url_handler.call_api("post", url1, self._headers, data1)
        if not json.loads(r1)["data"]:
            raise ApiException(
                "Error with TFA option selection.", url=url1, response_text=r1
            )

        _LOGGER.debug("Successfully selected TFA option")

    async def async_submit_tfa_code(self, code: str) -> dict[str, str] | None:
        """
        Submit the user-provided code.

        On success, return login data that can be passed to async_login in
        order to skip TFA.

        :raises InvalidAuth: if the code is incorrect.
        """
        _LOGGER.debug("Submitting TFA code")

        url1 = self._dominion_endpoint + "/fusionapi/LoginWebApi/VerifyPIN/"
        data1 = {"PINcode": code, "registerDevice": True, "_df": ""}
        r1 = await self._url_handler.call_api("post", url1, self._headers, data1)
        try:
            if json.loads(r1)["data"]["isVerified"]:
                return {"tfa_token": json.loads(r1)["data"]["token"]}
        except Exception as err:
            raise ApiException(
                "Unable to decode VerifyPIN isVerified", url=url1, response_text=r1
            ) from err

        raise InvalidAuth(f"Invalid TFA code: {r1}")


# ---------------------------------------------------------------------------
# Main API client
# ---------------------------------------------------------------------------


class DominionSC:
    """Class that can get historical and forecasted usage/cost from the utility."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        username: str,
        password: str,
        login_data: dict[str, str] | None = None,  # {token: tfa_token}
        account: AccountChoice
        | None = None,  # which account to use if several are open
    ) -> None:
        """Initialize."""
        # Note: Do not modify default headers since Home Assistant uses a
        # default session for all integrations. Specify headers per request.
        self.session: aiohttp.ClientSession = session
        self.username: str = username
        self.password: str = password
        self.login_data: dict[str, str] = login_data or {}
        self.account: AccountChoice | None = account
        self.access_token: str | None = None
        self.user_id: str | None = None
        # Populated by async_login as [[measurement_types...], service_addr_account_no].
        self.accounts: list = []

        self._tfa_secret: str | None = None
        self._name: str = "Dominion Energy SC"
        self._dominion_endpoint: str = "https://account.dominionenergysc.com"
        self.bidgely_endpoint: str = "https://desc-prodapi.bidgely.com"
        self.timezone: str = "America/New_York"

    def _find_verification_token(
        self, webpage: str, path: str, funct: str
    ) -> str | None:
        """Find and extract the verification token from a webpage."""
        try:
            token_search = re.findall(
                r'<input name="__RequestVerificationToken" type="hidden" '
                r'value="(.*)" \/>',
                webpage,
            )
            return token_search[0].split('" />', 1)[0]
        except Exception as err:
            raise CannotConnect(
                "Cannot retrieve request verification token "
                f"(path={path}, funct={funct})."
            ) from err

    async def async_login(self) -> None:
        """
        Login to the utility website and authorize for access.

        :raises InvalidAuth: if login information is incorrect
        :raises MfaChallenge: if interactive MFA is required
        :raises AccountSelectionRequired: if several accounts are open and none
            is chosen (a kind of InvalidAuth)
        :raises UnsupportedAccounts: if no account is open, or Dominion loaded a
            different account than the one selected
        :raises CannotConnect: if we receive any HTTP error
        :raises ApiException: if API response cannot be parsed
        """
        try:
            (
                self.access_token,
                self.user_id,
                self.accounts,
            ) = await self._async_login_internal(
                self.session,
                self.username,
                self.password,
                self.login_data,
                self.account,
            )
        except ClientError as err:
            raise CannotConnect(
                "Failed to connect to API",
                url=getattr(err, "url", None),
                status=getattr(err, "status", None),
                response_text=getattr(err, "text", None),
            ) from err

    async def _async_login_internal(
        self,
        session: aiohttp.ClientSession,
        username: str,
        password: str,
        login_data: dict[str, str] | None = None,
        account: AccountChoice | None = None,
    ) -> tuple[str, str, list | None]:
        """
        Login to the utility website.

        Return the access token, user id, and accounts.

        :raises InvalidAuth: if login information is incorrect
        :raises MfaChallenge: if interactive MFA is required
        :raises CannotConnect: if there is a retryable connection exception
        :raises ApiException: if API response cannot be parsed
        """
        if login_data is None:
            login_data = {}  # {tfa_token: tfa_token}
        tfa_token: str = str(login_data.get("tfa_token", ""))

        url_handler = DominionSCURLHandler(session=session)

        headers0 = {"User-Agent": USER_AGENT}
        r0 = await url_handler.call_api(
            "get", self._dominion_endpoint + "/access/#login", headers0
        )
        verification_token = self._find_verification_token(r0, "/access", "async_login")

        url1 = self._dominion_endpoint + "/fusionapi/LoginWebApi/Authenticate/"
        headers1 = {
            "User-Agent": USER_AGENT,
            "__RequestVerificationToken": verification_token,
            "IsAjax": "true",
            "X-Requested-With": "XMLHttpRequest",
            "Host": "account.dominionenergysc.com",
            "Origin": "https://account.dominionenergysc.com",
            "Referer": "https://account.dominionenergysc.com/access/",
        }
        body = {"userName": username, "password": password, "_df": ""}
        r1 = await url_handler.call_api("post", url1, headers1, body)
        try:
            r1_status = json.loads(r1)["data"]["status"]
        except Exception as err:
            raise ApiException(
                "Unable to decode Authenticate data status.",
                url=url1,
                response_text=r1,
            ) from err
        if r1_status == "failed":
            raise InvalidAuth(f"Invalid credentials, please try again. {r1}")
        if r1_status != "twoFA":
            raise InvalidAuth(
                "Unsuccessful authentication (possible no TFA required, "
                f"please report on github if you get this error): resp={r1}"
            )

        # TFA
        if tfa_token != "":
            tt = str(int(time.time() * 1000))
            url2 = (
                self._dominion_endpoint
                + f"/fusionapi/LoginWebApi/Verify2FAToken/?token={tfa_token}&_={tt}"
            )
            r2 = await url_handler.call_api("get", url2, headers1)
            if not json.loads(r2)["data"]:
                tfa_token = None

        if not tfa_token:
            raise MfaChallenge(
                "Need new TFA token",
                DominionSCTFAHandler(
                    session, self._dominion_endpoint, headers1, url_handler
                ),
            )

        # Assume the TFA token authorization was successful.
        headers2 = {
            "User-Agent": USER_AGENT,
            "Host": "account.dominionenergysc.com",
            "Referer": "https://account.dominionenergysc.com/access/",
        }

        r3 = await url_handler.call_api("get", self._dominion_endpoint + "/", headers2)
        verification_token = self._find_verification_token(r3, "/", "async_login")

        headers1["__RequestVerificationToken"] = verification_token
        headers1["Referer"] = "https://account.dominionenergysc.com/"
        del headers1["Origin"]

        tt = str(int(time.time() * 1000))
        url4 = (
            self._dominion_endpoint
            + f"/fusionapi/AccountManagementWebApi/GetAccountListing/?_={tt}"
        )
        r4 = await url_handler.call_api("get", url4, headers1)
        try:
            listing_data = json.loads(r4)["data"]
            _ = listing_data["singleAccount"]
        except Exception as err:
            raise ApiException(
                "Unable to decode GetAccountListing singleAccount.",
                url=url4,
                response_text=r4,
            ) from err
        # A login can hold several accounts. One has to be picked before the
        # account summary can be loaded.
        chosen_account: Mapping[str, Any] | None = None
        if listing_data["singleAccount"] is not True:
            chosen_account = choose_account(listing_data, account)
            await self._async_select_account(url_handler, headers1, chosen_account)

        tt = str(int(time.time() * 1000))
        url5 = (
            self._dominion_endpoint
            + f"/fusionapi/AccountSummaryWebApi/InitAccount/?_={tt}"
        )
        r5 = await url_handler.call_api("get", url5, headers1)

        try:
            service_address_and_account_no = json.loads(r5)["data"]["account"][
                "serviceAddressAndAccountNo"
            ]
        except Exception as err:
            if chosen_account is not None:
                # The response is left out on purpose: it can carry the
                # customer's details.
                raise ApiException(
                    "Unable to load the chosen account after login.", url=url5
                ) from err
            raise ApiException(
                "Unable to decode InitAccount serviceAddr.",
                url=url5,
                response_text=r5,
            ) from err

        if chosen_account is not None:
            loaded = find_loaded_account(service_address_and_account_no, listing_data)
            if loaded is None:
                _LOGGER.warning(
                    "Could not confirm which account Dominion loaded; "
                    "continuing with the one it returned"
                )
            elif loaded is not chosen_account:
                raise UnsupportedAccounts(
                    "Dominion loaded a different account than the one selected, "
                    "so this login cannot be used."
                )

        tt = str(int(time.time() * 1000))
        url6 = (
            self._dominion_endpoint
            + f"/fusionapi/BidgelyWebApi/GetBidgelySDKInit/?service=E"
            f"&serviceAccountType=R&_={tt}"
        )
        r6 = await url_handler.call_api("get", url6, headers1)
        try:
            encrypted_token = json.loads(r6)["data"]["payload"]
        except Exception as err:
            raise ApiException(
                "Unable to decode GetBidgelySDKInit encToken",
                url=url6,
                response_text=r6,
            ) from err

        # Finally get bearer token from Bidgely.
        url7 = self.bidgely_endpoint + "/v2.0/web/wc-session"

        headers3 = {
            "User-Agent": USER_AGENT,
            "IsAjax": "true",
            "X-Requested-With": "XMLHttpRequest",
            "Host": "desc-prodapi.bidgely.com",
            "Origin": "https://account.dominionenergysc.com",
            "Referer": "https://account.dominionenergysc.com/",
            "X-Bidgely-Client-Type": "WIDGETS",
            "X-Bidgely-Pilot-Id": "10106",
        }

        body2 = {"clientId": "prod_desc_widget", "encryptedData": encrypted_token}

        r7 = await url_handler.call_api("post", url7, headers3, body2)
        try:
            r7_json = json.loads(r7)
            access_token = r7_json["payload"]["tokenDetails"]["accessToken"]
            user_id = r7_json["payload"]["userProfileDetails"]["userId"]
        except Exception as err:
            raise ApiException(
                "Unable to get access_token or user_id.", url=url7, response_text=r7
            ) from err

        accounts = [[]]
        accounts.append(service_address_and_account_no)
        try:
            for data_types in json.loads(r7)["payload"]["userTypeDetails"][
                "measurementToUserTypeMappings"
            ]:
                if data_types["measurementType"] in ["ELECTRIC", "GAS"]:
                    accounts[0].append(data_types["measurementType"])
        except Exception as err:
            raise ApiException(
                "Unable to decode measurement type from wc-session.",
                url=url7,
                response_text=r7,
            ) from err

        return access_token, user_id, accounts

    async def _async_select_account(
        self,
        url_handler: DominionSCURLHandler,
        headers: dict[str, str],
        account: Mapping[str, Any],
    ) -> None:
        """
        Tell Dominion which account this session should use.

        This is the request the website sends when an account is picked from the
        list of accounts, naming the account by the encrypted number from the
        listing. Errors leave the response out so that no customer details end
        up in a log.

        :raises ApiException: if Dominion does not confirm the selection
        """
        url = (
            self._dominion_endpoint
            + "/fusionapi/AccountManagementWebApi/SelectAccount/"
        )
        encrypted_account_number = account.get("accountNumber")
        if not encrypted_account_number:
            raise ApiException(
                "The chosen account has no identifier to select it with.", url=url
            )
        body = {"EncryptedAccountNumber": encrypted_account_number, "_df": ""}
        post_headers = {**headers, "Origin": self._dominion_endpoint}
        response = await url_handler.call_api("post", url, post_headers, body)
        try:
            selected = json.loads(response)["data"]
        except Exception as err:
            raise ApiException("Unable to decode SelectAccount data.", url=url) from err
        if selected is not True:
            raise ApiException("Dominion did not accept the chosen account.", url=url)

    async def async_get_accounts(self) -> list:
        """
        Return [ [measurement_types...], service_addr_account_no ].

        Note this is a 2-element structure, not a flat list of measurement
        types: index 0 is the list of measurement types (e.g. ["ELECTRIC",
        "GAS"]), index 1 is the service-address/account-number string. This
        matches how ``self.accounts`` is populated during login and how
        callers (coordinator.py) unpack it:
        ``accounts, service_addr_account_no = await api.async_get_accounts()``.
        """
        return self.accounts

    def get_timezone(self) -> str:
        """Get the timezone used by the utility."""
        return self.timezone

    async def async_get_forecast(self) -> Forecast:
        """
        Get current and forecasted usage/cost for the current monthly bill.

        :raises InvalidAuth: if login information is incorrect
        :raises CannotConnect: if there is a retryable connection exception
        :raises ApiException: if API response cannot be parsed
        """
        accounts = await self.async_get_accounts()
        if not accounts:
            raise InvalidAuth("User not logged in to retrieve async_get_forecast.")

        forecasted_data = await self._async_get_forecast_internal(self.session)

        return Forecast(
            start_date=forecasted_data["start_date"],
            end_date=forecasted_data["end_date"],
            current_date=forecasted_data["current_date"],
            cost_to_date=forecasted_data["cost_to_date"],
            forecasted_cost=forecasted_data["forecasted_cost"],
            typical_cost=forecasted_data["typical_cost"],
        )

    async def _async_get_forecast_internal(
        self, session: aiohttp.ClientSession
    ) -> dict[str, Any]:
        """
        Retrieve account AMI usage alerts with forecasted data.

        ``currentBillUsageStartDate``/``currentBillUsageEndDate`` from this
        endpoint are the true Dominion-reported boundaries of the *current*
        billing cycle (confirmed against real account data). There is no
        known endpoint that returns the same for prior/closed billing
        cycles.

        :raises CannotConnect: if there is a retryable connection exception
        :raises ApiException: if API response cannot be parsed
        """
        url_handler = DominionSCURLHandler(session=session)

        headers0 = {
            "User-Agent": USER_AGENT,
            "Host": "account.dominionenergysc.com",
            "Referer": "https://account.dominionenergysc.com/access/",
        }

        r0 = await url_handler.call_api("get", self._dominion_endpoint + "/", headers0)
        verification_token = self._find_verification_token(
            r0, "/", "async_get_forecast"
        )

        tt = str(int(time.time() * 1000))
        url1 = (
            self._dominion_endpoint
            + f"/fusionapi/CommonWebApi/GetAccountAMIUsageAlerts/?_={tt}"
        )
        headers1 = {
            "User-Agent": USER_AGENT,
            "__RequestVerificationToken": verification_token,
            "IsAjax": "true",
            "X-Requested-With": "XMLHttpRequest",
            "Host": "account.dominionenergysc.com",
            "Referer": "https://account.dominionenergysc.com/",
        }
        r1 = await url_handler.call_api("get", url1, headers1)
        try:
            r1_json = json.loads(r1)
            start_date = datetime.fromisoformat(
                r1_json["data"]["amiUsageAlert"]["currentBillUsageStartDate"]
            ).date()
            end_date = datetime.fromisoformat(
                r1_json["data"]["amiUsageAlert"]["currentBillUsageEndDate"]
            ).date()
            current_date = datetime.fromisoformat(
                r1_json["data"]["amiUsageAlert"]["currentBillThroughDate"]
            ).date()
            cost_to_date = r1_json["data"]["amiUsageAlert"][
                "totalCostUnbilledConsumption"
            ]
            forecasted_cost = round(
                r1_json["data"]["amiUsageAlert"]["currentCostPerDay"]
                * r1_json["data"]["amiUsageAlert"]["numberOfDaysInCurrentBill"],
                2,
            )
            if r1_json["data"]["amiUsageAlert"]["lastYearAmountExists"]:
                typical_cost = r1_json["data"]["amiUsageAlert"]["lastYearTotalAmount"]
            else:
                typical_cost = None
        except Exception as err:
            raise ApiException(
                "Failed to decode forecast data.", url=url1, response_text=r1
            ) from err

        return {
            "start_date": start_date,
            "end_date": end_date,
            "current_date": current_date,
            "cost_to_date": cost_to_date,
            "forecasted_cost": forecasted_cost,
            "typical_cost": typical_cost,
        }

    async def async_get_usage_reads(
        self,
        account: str,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list[UsageRead]:
        """
        Get the usage reads from the Bidgely gb-download endpoint.

        :raises CannotConnect: if there is a retryable connection exception
        :raises ApiException: if API response cannot be parsed
        """
        result: list[UsageRead] = []

        # Floor the dates to midnight UTC (how the API accepts data).
        start_date = datetime.combine(start_date, datetime.min.time())
        end_date = datetime.combine(end_date, datetime.min.time())
        start_time_timestamp = int(
            start_date.replace(tzinfo=zoneinfo.ZoneInfo("UTC")).timestamp()
        )
        end_date_timestamp = int(
            end_date.replace(tzinfo=zoneinfo.ZoneInfo("UTC")).timestamp()
        )
        url = (
            self.bidgely_endpoint + f"/v2.0/dashboard/users/{self.user_id}/gb-download"
            f"?start={start_time_timestamp}&end={end_date_timestamp}"
            f"&measurement-type={account}&file-type=XML"
        )
        r = await self._async_get_request(url, self._get_headers())
        try:
            energy_usage = xmltodict.parse(r)
            entries = _as_list(energy_usage["feed"]["entry"])
            # Must see every entry (ReadingType entries aren't interval entries).
            multiplier = _feed_multiplier(entries)

            for entry in entries:
                if not entry["title"].startswith("Interval Consumption"):
                    continue

                intervals = entry["content"]["espi:IntervalBlock"][
                    "espi:IntervalReading"
                ]
                for interval in intervals:
                    time_start = int(interval["espi:timePeriod"]["espi:start"])
                    duration = int(
                        interval["espi:timePeriod"]["espi:duration"]
                    )  # 900 sec (15 min) electric or 3600 (1hr) gas
                    time_end = time_start + duration - 1
                    # Wh (electric) or ft^3 (gas), once scaled by the feed's
                    # powerOfTenMultiplier (gas reports thousandths of a ft^3).
                    consumption = _scale_reading(
                        int(interval["espi:value"]), multiplier
                    )
                    result.append(
                        UsageRead(
                            start_time=datetime.fromtimestamp(time_start, UTC).replace(
                                tzinfo=zoneinfo.ZoneInfo(self.timezone)
                            ),
                            end_time=datetime.fromtimestamp(time_end, UTC).replace(
                                tzinfo=zoneinfo.ZoneInfo(self.timezone)
                            ),
                            consumption=consumption,
                        )
                    )
        except Exception as err:
            raise ApiException(
                "Unable to parse XML in async_get_usage_reads.",
                url=url,
                response_text=r,
            ) from err
        else:
            return result

    async def async_get_cost_reads_for_day(
        self,
        account: str,
        day: date,
    ) -> list[CostRead]:
        """
        Get Dominion-reported cost for a single day, at hourly granularity.

        Uses the Bidgely ``usage-chart-details`` endpoint with
        ``mode=day``/``show-at-granularity=true``, which is the same
        endpoint/session/bearer-token machinery used for
        ``async_get_usage_reads`` (no separate auth flow required). Each
        entry in ``payload.usageChartDataList`` represents one interval
        within the requested day and carries Dominion's own computed
        ``cost`` for that interval alongside its ``consumption``.

        This intentionally returns cost only (not consumption) since
        consumption continues to come from the higher-resolution
        ``gb-download`` interval-read endpoint used elsewhere.

        :raises CannotConnect: if there is a retryable connection exception
        :raises ApiException: if API response cannot be parsed
        """
        day_start = datetime.combine(day, datetime.min.time()).replace(
            tzinfo=zoneinfo.ZoneInfo(self.timezone)
        )
        day_end = datetime.combine(day, datetime.min.time()) + timedelta(days=1)
        day_end = day_end.replace(tzinfo=zoneinfo.ZoneInfo(self.timezone))

        start_ts = int(day_start.astimezone(UTC).timestamp())
        end_ts = int(day_end.astimezone(UTC).timestamp())

        url = (
            self.bidgely_endpoint
            + f"/v2.0/dashboard/users/{self.user_id}/usage-chart-details"
            f"?measurement-type={account}&mode=day"
            f"&start={start_ts}&end={end_ts}"
            "&date-format=DATE_TIME&locale=en_US"
            "&next-bill-cycle=false&show-at-granularity=true"
            "&skip-ongoing-cycle=false"
        )
        r = await self._async_get_request(url, self._get_headers())
        try:
            response = json.loads(r)
            payload = response.get("payload", {}) if isinstance(response, dict) else {}
            intervals = payload.get("usageChartDataList", []) or []
        except Exception as err:
            raise ApiException(
                "Unable to parse JSON in async_get_cost_reads_for_day.",
                url=url,
                response_text=r,
            ) from err

        result: list[CostRead] = []
        for interval in intervals:
            cost = interval.get("cost")
            if cost is None:
                continue
            interval_start_raw = interval.get("intervalStart")
            interval_end_raw = interval.get("intervalEnd")
            if interval_start_raw is None or interval_end_raw is None:
                continue
            try:
                start_time = datetime.fromtimestamp(
                    int(interval_start_raw), UTC
                ).astimezone(zoneinfo.ZoneInfo(self.timezone))
                end_time = datetime.fromtimestamp(
                    int(interval_end_raw), UTC
                ).astimezone(zoneinfo.ZoneInfo(self.timezone))
            except (TypeError, ValueError) as err:
                raise ApiException(
                    "Unable to parse interval timestamps in "
                    "async_get_cost_reads_for_day.",
                    url=url,
                    response_text=r,
                ) from err
            result.append(
                CostRead(start_time=start_time, end_time=end_time, cost=float(cost))
            )
        return result

    async def async_get_cost_reads(
        self,
        account: str,
        start_date: date,
        end_date: date,
        *,
        request_delay_seconds: float = 1.0,
    ) -> list[CostRead]:
        """
        Get Dominion-reported cost across a date range, one day at a time.

        The underlying endpoint only accepts a single day per request for
        hourly-granularity cost, so this loops day-by-day and throttles
        between requests to avoid hammering Dominion's servers. Intended
        for use over a bounded range (e.g. the current billing cycle), not
        for large historical backfills.

        :raises CannotConnect: if there is a retryable connection exception
        :raises ApiException: if API response cannot be parsed
        """
        result: list[CostRead] = []
        current = start_date
        first = True
        while current <= end_date:
            if not first:
                await asyncio.sleep(request_delay_seconds)
            first = False
            day_reads = await self.async_get_cost_reads_for_day(account, current)
            result.extend(day_reads)
            current = date.fromordinal(current.toordinal() + 1)
        return result

    def _get_headers(self) -> dict[str, str]:
        headers = {
            "User-Agent": USER_AGENT,
            "IsAjax": "true",
            "X-Requested-With": "XMLHttpRequest",
            "Host": "desc-prodapi.bidgely.com",
            "Origin": "https://account.dominionenergysc.com",
            "Referer": "https://account.dominionenergysc.com/",
            "X-Bidgely-Client-Type": "WIDGETS",
            "X-Bidgely-Pilot-Id": "10106",
        }
        if self.access_token:
            headers["Authorization"] = f"Bearer {self.access_token}"
        return headers

    async def _async_get_request(self, url: str, headers: dict[str, str]) -> Any:
        """Return the result of an api call."""
        try:
            async with self.session.get(url, headers=headers) as resp:
                result = await resp.text(encoding="utf-8")
        except ClientError as err:
            raise CannotConnect(
                f"Failed to connect to API: {err}",
                url=url,
                status=getattr(err, "status", None),
                response_text=getattr(err, "text", None),
            ) from err
        return result
