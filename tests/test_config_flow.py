"""Tests for Dominion Energy SC config flow."""

from unittest.mock import AsyncMock, patch

from homeassistant import config_entries
from homeassistant.const import CONF_PASSWORD, CONF_USERNAME
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.dominionsc.api import (
    ApiException,
    CannotConnect,
    InvalidAuth,
    MfaChallenge,
    UnsupportedAccounts,
)
from custom_components.dominionsc.config_flow import (
    CONF_TFA_CODE,
    CONF_TFA_METHOD,
    DominionSCConfigFlow,
    DominionSCOptionsFlow,
    _validate_login,
)
from custom_components.dominionsc.const import (
    CONF_EXTENDED_BACKFILL,
    CONF_LOGIN_DATA,
    DOMAIN,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_entry(hass: HomeAssistant, user_input: dict) -> MockConfigEntry:
    """Register a config entry directly, bypassing the flow."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data=user_input,
        options={},
        title=f"Dominion Energy SC ({user_input[CONF_USERNAME]})",
    )
    entry.add_to_hass(hass)
    return entry


async def _login_to_backfill(hass: HomeAssistant, user_input: dict) -> dict:
    """Run the user step with a patched login and return the backfill_options form."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    with patch("custom_components.dominionsc.config_flow._validate_login"):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )
    assert result["step_id"] == "backfill_options"
    return result


# ---------------------------------------------------------------------------
# Config flow — credentials step
# ---------------------------------------------------------------------------


async def test_user_step_shows_form(hass: HomeAssistant) -> None:
    """Initial step renders the credentials form."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    assert result["errors"] == {}


async def test_user_flow_invalid_auth(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    user_input: dict,
) -> None:
    """Invalid credentials show an error and stay on the user step."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=InvalidAuth("Invalid credentials"),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    assert result["errors"] == {"base": "invalid_auth"}


async def test_user_flow_cannot_connect(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    user_input: dict,
) -> None:
    """Connection failure shows an error and stays on the user step."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=CannotConnect("Connection error"),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    assert result["errors"] == {"base": "cannot_connect"}


async def test_user_flow_api_exception(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    user_input: dict,
) -> None:
    """API exception during login shows an unknown error."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=ApiException("API error", "https://test.com"),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    assert result["errors"] == {"base": "unknown"}


async def test_user_flow_unsupported_accounts(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    user_input: dict,
) -> None:
    """A login without exactly one open account shows its own error, not auth."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=UnsupportedAccounts("no open accounts"),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    assert result["errors"] == {"base": "unsupported_accounts"}


# ---------------------------------------------------------------------------
# Config flow — backfill options step (final step; creates the entry)
# ---------------------------------------------------------------------------


async def test_backfill_options_shows_form(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    user_input: dict,
) -> None:
    """After login, the backfill options form is shown."""
    result = await _login_to_backfill(hass, user_input)
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "backfill_options"


async def test_backfill_off_creates_entry(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    mock_setup_entry: AsyncMock,
    user_input: dict,
) -> None:
    """Declining extended backfill creates the entry with no backfill option set."""
    result = await _login_to_backfill(hass, user_input)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_EXTENDED_BACKFILL: False}
    )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == f"Dominion Energy SC ({user_input[CONF_USERNAME]})"
    assert result["data"] == user_input
    assert CONF_EXTENDED_BACKFILL not in result["options"]


async def test_backfill_on_creates_entry(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    mock_setup_entry: AsyncMock,
    user_input: dict,
) -> None:
    """Enabling extended backfill sets the flag and creates the entry."""
    result = await _login_to_backfill(hass, user_input)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_EXTENDED_BACKFILL: True}
    )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["options"][CONF_EXTENDED_BACKFILL] is True


# ---------------------------------------------------------------------------
# Config flow — TFA paths
# ---------------------------------------------------------------------------


async def test_user_flow_with_tfa(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    mock_tfa_handler: AsyncMock,
    mock_setup_entry: AsyncMock,
    user_input: dict,
) -> None:
    """Full TFA flow routes to backfill_options after a successful code submission."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )

    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=MfaChallenge("TFA Required", mock_tfa_handler),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "tfa_options"

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TFA_METHOD: "sms"}
    )
    assert result["step_id"] == "tfa_code"

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TFA_CODE: "123456"}
    )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "backfill_options"

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_EXTENDED_BACKFILL: False}
    )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert CONF_LOGIN_DATA in result["data"]


async def test_tfa_options_cannot_connect(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    mock_tfa_handler: AsyncMock,
    user_input: dict,
) -> None:
    """Connection error during TFA method selection shows an error."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=MfaChallenge("TFA Required", mock_tfa_handler),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    mock_tfa_handler.async_select_tfa_option.side_effect = CannotConnect(
        "Connection error"
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TFA_METHOD: "sms"}
    )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "tfa_options"
    assert result["errors"] == {"base": "cannot_connect"}


async def test_tfa_options_api_exception(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    mock_tfa_handler: AsyncMock,
    user_input: dict,
) -> None:
    """API exception during TFA method selection shows an error."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=MfaChallenge("TFA Required", mock_tfa_handler),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    mock_tfa_handler.async_select_tfa_option.side_effect = ApiException(
        "API error", "https://test.com"
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TFA_METHOD: "sms"}
    )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "tfa_options"
    assert result["errors"] == {"base": "unknown"}


async def test_tfa_options_get_options_api_exception(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    mock_tfa_handler: AsyncMock,
    user_input: dict,
) -> None:
    """API exception when fetching TFA options shows an error form."""
    mock_tfa_handler.async_get_tfa_options.side_effect = ApiException(
        "API error", "https://test.com"
    )
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=MfaChallenge("TFA Required", mock_tfa_handler),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "tfa_options"
    assert result["errors"] == {"base": "unknown"}


async def test_tfa_code_invalid(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    mock_tfa_handler: AsyncMock,
    user_input: dict,
) -> None:
    """Invalid TFA code shows an error and stays on the tfa_code step."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    mock_tfa_handler.async_get_tfa_options.return_value = []
    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=MfaChallenge("TFA Required", mock_tfa_handler),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["step_id"] == "tfa_code"

    mock_tfa_handler.async_submit_tfa_code.side_effect = InvalidAuth("Invalid TFA code")
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TFA_CODE: "wrong"}
    )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "tfa_code"
    assert result["errors"] == {"base": "invalid_tfa_code"}


async def test_tfa_code_cannot_connect(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    mock_tfa_handler: AsyncMock,
    user_input: dict,
) -> None:
    """Connection error during TFA code submission shows an error."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    mock_tfa_handler.async_get_tfa_options.return_value = []
    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=MfaChallenge("TFA Required", mock_tfa_handler),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    mock_tfa_handler.async_submit_tfa_code.side_effect = CannotConnect(
        "Connection error"
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TFA_CODE: "123456"}
    )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "tfa_code"
    assert result["errors"] == {"base": "cannot_connect"}


async def test_tfa_code_api_exception(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    mock_tfa_handler: AsyncMock,
    user_input: dict,
) -> None:
    """API exception during TFA code submission shows an error."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    mock_tfa_handler.async_get_tfa_options.return_value = []
    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=MfaChallenge("TFA Required", mock_tfa_handler),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    mock_tfa_handler.async_submit_tfa_code.side_effect = ApiException(
        "API error", "https://test.com"
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TFA_CODE: "123456"}
    )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "tfa_code"
    assert result["errors"] == {"base": "unknown"}


# ---------------------------------------------------------------------------
# Config flow — duplicate entry
# ---------------------------------------------------------------------------


async def test_duplicate_entry(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    mock_setup_entry: AsyncMock,
    user_input: dict,
) -> None:
    """A second entry for the same username is aborted."""
    result = await _login_to_backfill(hass, user_input)
    await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_EXTENDED_BACKFILL: False}
    )

    # Attempt a second entry for the same username.
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    with patch("custom_components.dominionsc.config_flow._validate_login"):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "already_configured"


# ---------------------------------------------------------------------------
# Reauth flow
# ---------------------------------------------------------------------------


async def test_reauth_flow_success(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    mock_setup_entry: AsyncMock,
    user_input: dict,
) -> None:
    """Successful reauth updates the entry without going through backfill options."""
    entry = MockConfigEntry(domain=DOMAIN, data=user_input, title="Test")
    entry.add_to_hass(hass)

    result = await entry.start_reauth_flow(hass)
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reauth_confirm"

    with patch("custom_components.dominionsc.config_flow._validate_login"):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"


async def test_reauth_flow_invalid_auth(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    user_input: dict,
) -> None:
    """Invalid credentials during reauth show an error."""
    entry = MockConfigEntry(domain=DOMAIN, data=user_input, title="Test")
    entry.add_to_hass(hass)
    result = await entry.start_reauth_flow(hass)

    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=InvalidAuth("Invalid credentials"),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reauth_confirm"
    assert result["errors"] == {"base": "invalid_auth"}


async def test_reauth_flow_cannot_connect(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    user_input: dict,
) -> None:
    """Connection failure during reauth shows an error."""
    entry = MockConfigEntry(domain=DOMAIN, data=user_input, title="Test")
    entry.add_to_hass(hass)
    result = await entry.start_reauth_flow(hass)

    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=CannotConnect("Connection error"),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reauth_confirm"
    assert result["errors"] == {"base": "cannot_connect"}


async def test_reauth_flow_api_exception(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    user_input: dict,
) -> None:
    """API exception during reauth shows an unknown error."""
    entry = MockConfigEntry(domain=DOMAIN, data=user_input, title="Test")
    entry.add_to_hass(hass)
    result = await entry.start_reauth_flow(hass)

    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=ApiException("API error", "https://test.com"),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reauth_confirm"
    assert result["errors"] == {"base": "unknown"}


async def test_reauth_flow_unsupported_accounts(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    user_input: dict,
) -> None:
    """Unsupported accounts during reauth show their own error."""
    entry = MockConfigEntry(domain=DOMAIN, data=user_input, title="Test")
    entry.add_to_hass(hass)
    result = await entry.start_reauth_flow(hass)

    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=UnsupportedAccounts("no open accounts"),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reauth_confirm"
    assert result["errors"] == {"base": "unsupported_accounts"}


async def test_reauth_confirm_no_input(
    hass: HomeAssistant,
    user_input: dict,
) -> None:
    """Reauth confirm with no input re-renders the form without calling login."""
    entry = MockConfigEntry(domain=DOMAIN, data=user_input)
    entry.add_to_hass(hass)
    result = await entry.start_reauth_flow(hass)

    result = await hass.config_entries.flow.async_configure(result["flow_id"], None)

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reauth_confirm"


async def test_reauth_flow_with_tfa(
    hass: HomeAssistant,
    mock_dominionsc_api: AsyncMock,
    mock_tfa_handler: AsyncMock,
    user_input: dict,
) -> None:
    """Reauth via TFA completes without entering backfill options."""
    entry = MockConfigEntry(domain=DOMAIN, data=user_input, title="Test")
    entry.add_to_hass(hass)
    result = await entry.start_reauth_flow(hass)
    mock_tfa_handler.async_get_tfa_options.return_value = []

    with patch(
        "custom_components.dominionsc.config_flow._validate_login",
        side_effect=MfaChallenge("TFA Required", mock_tfa_handler),
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], user_input
        )

    assert result["step_id"] == "tfa_code"

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_TFA_CODE: "123456"}
    )

    # Reauth completes without going through backfill_options.
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"


# ---------------------------------------------------------------------------
# Options flow — stub (no configurable options; cost is always Dominion-reported)
# ---------------------------------------------------------------------------


async def test_options_flow_noop(
    hass: HomeAssistant,
    mock_setup_entry: AsyncMock,
    user_input: dict,
) -> None:
    """Opening and submitting the options flow with no fields saves an empty entry."""
    entry = _make_entry(hass, user_input)
    result = await hass.config_entries.options.async_init(entry.entry_id)

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"

    result = await hass.config_entries.options.async_configure(result["flow_id"], {})

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"] == {}


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


async def test_validate_login_helper(
    hass: HomeAssistant, mock_dominionsc_api: AsyncMock
) -> None:
    """The _validate_login helper instantiates the API and calls async_login."""
    await _validate_login(hass, {CONF_USERNAME: "test", CONF_PASSWORD: "test"})
    assert mock_dominionsc_api.async_login.called


def test_async_get_options_flow(hass: HomeAssistant) -> None:
    """async_get_options_flow returns a DominionSCOptionsFlow instance."""
    entry = MockConfigEntry(domain=DOMAIN, data={})
    flow = DominionSCConfigFlow.async_get_options_flow(entry)
    assert isinstance(flow, DominionSCOptionsFlow)
