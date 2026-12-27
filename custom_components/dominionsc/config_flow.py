"""Config flow for dominionsc integration."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import voluptuous as vol
from homeassistant.config_entries import (
    SOURCE_REAUTH,
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlow,
)
from homeassistant.const import CONF_NAME, CONF_PASSWORD, CONF_USERNAME
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.aiohttp_client import async_create_clientsession
from homeassistant.helpers.typing import VolDictType

from .api import (
    AccountChoice,
    AccountSelectionRequired,
    ApiException,
    CannotConnect,
    DominionSC,
    DominionSCTFAHandler,
    InvalidAuth,
    MfaChallenge,
    UnsupportedAccounts,
    create_cookie_jar,
)
from .const import (
    COMMON_NAME,
    CONF_ACCOUNT,
    CONF_EXTENDED_BACKFILL,
    CONF_LOGIN_DATA,
    DOMAIN,
)

_LOGGER = logging.getLogger(__name__)

CONF_TFA_CODE = "tfa_code"
CONF_TFA_METHOD = "tfa_method"


async def _validate_login(
    hass: HomeAssistant,
    data: Mapping[str, Any],
) -> None:
    """Validate login data and raise exceptions on failure."""
    api = DominionSC(
        async_create_clientsession(hass, cookie_jar=create_cookie_jar()),
        data[CONF_USERNAME],
        data[CONF_PASSWORD],
        data.get(CONF_LOGIN_DATA),
        AccountChoice.from_dict(data.get(CONF_ACCOUNT)),
    )
    _LOGGER.debug("API: async_login")
    await api.async_login()


class DominionSCConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for dominionsc."""

    VERSION = 1

    def __init__(self) -> None:
        """Initialize a new DominionSCConfigFlow."""
        self._data: dict[str, Any] = {}
        self._options: dict[str, Any] = {}
        self._account_choices: list[AccountChoice] = []
        self.tfa_handler: DominionSCTFAHandler | None = None

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        """Get the options flow for this handler."""
        return DominionSCOptionsFlow(config_entry)

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step (credentials)."""
        errors: dict[str, str] = {}

        if user_input is not None:
            self._data.update(user_input)

            self._async_abort_entries_match(
                {
                    CONF_USERNAME: self._data[CONF_USERNAME],
                }
            )

            try:
                await _validate_login(self.hass, self._data)
            except MfaChallenge as exc:
                self.tfa_handler = exc.handler
                _LOGGER.debug("API: async_step_tfa_options")
                return await self.async_step_tfa_options()
            except AccountSelectionRequired as exc:
                self._account_choices = exc.accounts
                return await self.async_step_select_account()
            except InvalidAuth:
                errors["base"] = "invalid_auth"
            except UnsupportedAccounts:
                errors["base"] = "unsupported_accounts"
            except CannotConnect:
                errors["base"] = "cannot_connect"
            except ApiException as err:
                _LOGGER.error("API structure error during login: %s", err)
                errors["base"] = "unknown"
            else:
                return await self.async_step_backfill_options()

        schema_dict: VolDictType = {
            vol.Required(CONF_USERNAME): str,
            vol.Required(CONF_PASSWORD): str,
        }

        return self.async_show_form(
            step_id="user",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(schema_dict), user_input
            ),
            errors=errors,
        )

    async def async_step_tfa_options(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle TFA options step."""
        errors: dict[str, str] = {}
        assert self.tfa_handler is not None

        if user_input is not None:
            method = user_input[CONF_TFA_METHOD]
            try:
                _LOGGER.debug("API: async_select_tfa_option")
                await self.tfa_handler.async_select_tfa_option(method)
            except CannotConnect:
                errors["base"] = "cannot_connect"
            except ApiException as err:
                _LOGGER.error(
                    "API structure error during TFA option selection: %s", err
                )
                errors["base"] = "unknown"
            else:
                return await self.async_step_tfa_code()

        _LOGGER.debug("API: async_get_tfa_options")
        try:
            tfa_options = await self.tfa_handler.async_get_tfa_options()
        except ApiException as err:
            _LOGGER.error("API structure error getting TFA options: %s", err)
            errors["base"] = "unknown"
            return self.async_show_form(
                step_id="tfa_options",
                data_schema=vol.Schema({}),
                errors=errors,
            )

        if not tfa_options:
            return await self.async_step_tfa_code()
        return self.async_show_form(
            step_id="tfa_options",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema({vol.Required(CONF_TFA_METHOD): vol.In(tfa_options)}),
                user_input,
            ),
            errors=errors,
        )

    async def async_step_tfa_code(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle TFA code submission step."""
        assert self.tfa_handler is not None
        errors: dict[str, str] = {}
        if user_input is not None:
            code = user_input[CONF_TFA_CODE]
            try:
                _LOGGER.debug("API: async_submit_tfa_code")
                login_data = await self.tfa_handler.async_submit_tfa_code(code)
            except InvalidAuth:
                errors["base"] = "invalid_tfa_code"
            except CannotConnect:
                errors["base"] = "cannot_connect"
            except ApiException as err:
                _LOGGER.error("API structure error during TFA code submission: %s", err)
                errors["base"] = "unknown"
            else:
                self._data[CONF_LOGIN_DATA] = login_data
                return await self._async_check_accounts()

        return self.async_show_form(
            step_id="tfa_code",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema({vol.Required(CONF_TFA_CODE): str}), user_input
            ),
            errors=errors,
        )

    async def _async_check_accounts(self) -> ConfigFlowResult:
        """Find out whether an account has to be chosen, now that the login works.

        Setting up with a security code never reaches the account listing, so
        without this check a login with several open accounts would only fail
        after the entry had been created.
        """
        try:
            await _validate_login(self.hass, self._data)
        except AccountSelectionRequired as exc:
            self._account_choices = exc.accounts
            return await self.async_step_select_account()
        except (
            ApiException,
            CannotConnect,
            InvalidAuth,
            MfaChallenge,
            UnsupportedAccounts,
        ) as err:
            # The security code is used up, so the flow carries on as it did
            # before this check existed. A real problem shows up when the entry
            # is set up.
            _LOGGER.debug(
                "Could not check for several accounts: %s", type(err).__name__
            )
        return await self._async_finish_login()

    async def _async_finish_login(self) -> ConfigFlowResult:
        """Continue once the login and the account are settled."""
        if self.source == SOURCE_REAUTH:
            return self.async_update_reload_and_abort(
                self._get_reauth_entry(), data=self._data
            )
        return await self.async_step_backfill_options()

    async def async_step_select_account(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Ask which account to use when the login holds several open accounts."""
        errors: dict[str, str] = {}

        if user_input is not None:
            choice = self._account_choices[int(user_input[CONF_ACCOUNT])]
            data = {**self._data, CONF_ACCOUNT: choice.as_dict()}
            try:
                await _validate_login(self.hass, data)
            except AccountSelectionRequired as exc:
                # The chosen account closed or left the login in the meantime.
                self._account_choices = exc.accounts
                errors["base"] = "account_unavailable"
            except (InvalidAuth, MfaChallenge):
                errors["base"] = "invalid_auth"
            except UnsupportedAccounts:
                errors["base"] = "unsupported_accounts"
            except CannotConnect:
                errors["base"] = "cannot_connect"
            except ApiException as err:
                _LOGGER.error("API structure error during account selection: %s", err)
                errors["base"] = "unknown"
            else:
                self._data = data
                return await self._async_finish_login()

        choices = {
            str(index): choice.label
            for index, choice in enumerate(self._account_choices)
        }
        return self.async_show_form(
            step_id="select_account",
            data_schema=vol.Schema({vol.Required(CONF_ACCOUNT): vol.In(choices)}),
            errors=errors,
        )

    async def async_step_backfill_options(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Ask user if they want to backfill up to 365 days of consumption data.

        Cost is always Dominion-reported and always scoped to the current
        billing cycle, so there is no separate extended-cost option here
        anymore (see async_step_backfill_options in previous versions).
        """
        if user_input is not None:
            if user_input[CONF_EXTENDED_BACKFILL]:
                self._options[CONF_EXTENDED_BACKFILL] = True
            return self._async_create_dominionsc_entry(self._data)

        return self.async_show_form(
            step_id="backfill_options",
            data_schema=vol.Schema(
                {
                    vol.Required(CONF_EXTENDED_BACKFILL, default=False): bool,
                }
            ),
        )

    @callback
    def _async_create_dominionsc_entry(
        self, data: dict[str, Any], **kwargs: Any
    ) -> ConfigFlowResult:
        """Create the config entry."""
        return self.async_create_entry(
            title=f"{COMMON_NAME} ({data[CONF_USERNAME]})",
            data=data,
            options=self._options,
            **kwargs,
        )

    async def async_step_reauth(
        self, entry_data: Mapping[str, Any]
    ) -> ConfigFlowResult:
        """Handle configuration by re-auth."""
        reauth_entry = self._get_reauth_entry()
        self._data = dict(reauth_entry.data)
        return self.async_show_form(
            step_id="reauth_confirm",
            description_placeholders={CONF_NAME: reauth_entry.title},
        )

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Dialog that informs the user that reauth is required."""
        errors: dict[str, str] = {}
        reauth_entry = self._get_reauth_entry()

        if user_input is not None:
            self._data.update(user_input)

            try:
                await _validate_login(self.hass, self._data)
            except MfaChallenge as exc:
                self.tfa_handler = exc.handler
                return await self.async_step_tfa_options()
            except AccountSelectionRequired as exc:
                self._account_choices = exc.accounts
                return await self.async_step_select_account()
            except InvalidAuth:
                errors["base"] = "invalid_auth"
            except UnsupportedAccounts:
                errors["base"] = "unsupported_accounts"
            except CannotConnect:
                errors["base"] = "cannot_connect"
            except ApiException as err:
                _LOGGER.error("API structure error during reauth: %s", err)
                errors["base"] = "unknown"
            else:
                return self.async_update_reload_and_abort(reauth_entry, data=self._data)

        schema_dict: VolDictType = {
            vol.Required(CONF_USERNAME): str,
            vol.Required(CONF_PASSWORD): str,
        }

        return self.async_show_form(
            step_id="reauth_confirm",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(schema_dict), self._data
            ),
            errors=errors,
            description_placeholders={CONF_NAME: reauth_entry.title},
        )


class DominionSCOptionsFlow(OptionsFlow):
    """Handle options flow for Dominion Energy SC.

    Cost is always Dominion-reported now, so there is nothing left to
    configure post-setup. This flow is kept as a stub (rather than removed
    entirely) so ``async_get_options_flow`` on the config flow above still
    has something valid to return, and so a future option can be added here
    without another structural change.
    """

    def __init__(self, config_entry: ConfigEntry) -> None:
        """Initialize options flow."""
        self._config_entry = config_entry

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show a no-op options form."""
        if user_input is not None:
            return self.async_create_entry(title="", data={})

        return self.async_show_form(
            step_id="init",
            data_schema=vol.Schema({}),
        )
