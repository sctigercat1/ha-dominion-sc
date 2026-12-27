"""Constants for the dominionsc integration."""

import re
from typing import Final

DOMAIN = "dominionsc"
COMMON_NAME = "Dominion Energy SC"

CONF_LOGIN_DATA = "login_data"
# Which account to use when the login holds several open accounts
CONF_ACCOUNT = "account"

# Backfill options
CONF_EXTENDED_BACKFILL: Final = "extended_backfill"
EXTENDED_BACKFILL_DAYS: Final = 365

# Lookback window, in days, that is re-checked on every poll -- both for
# hours that are missing (late-arriving data) and for hours that are
# already recorded but whose value Dominion has since revised (a
# correction). Dominion corrections typically land within a day or two of
# the original report, so this comfortably covers that window; a
# correction to data older than this will not be picked up automatically.
LOOKBACK_DAYS: Final = 5

# Throttling between per-day Dominion-reported cost requests. Cost is only
# ever fetched for the current billing cycle (never for large historical
# ranges), but this keeps polling gentle on Dominion's servers.
COST_REQUEST_DELAY_SECONDS: Final = 1.0

# Data-format version stored alongside cost statistics so a future upgrade
# can detect and re-migrate if the cost source changes again.
COST_SOURCE_DOMINION_REPORTED: Final = "dominion_reported"


def clean_service_addr(service_addr_account_no: str) -> str:
    """Normalise a service-address / account number into a safe identifier fragment."""
    return re.sub(r"[\W]+|^(?=\d)", "_", service_addr_account_no).strip("_").lower()
