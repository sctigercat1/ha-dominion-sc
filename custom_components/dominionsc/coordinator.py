"""Coordinator to handle dominionsc connections."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from string import Template

from homeassistant.components.recorder import get_instance
from homeassistant.components.recorder.models import (
    StatisticData,
    StatisticMeanType,
    StatisticMetaData,
)
from homeassistant.components.recorder.statistics import (
    async_add_external_statistics,
    get_last_statistics,
    statistics_during_period,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_PASSWORD, CONF_USERNAME, UnitOfEnergy, UnitOfVolume
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import ConfigEntryAuthFailed
from homeassistant.helpers.aiohttp_client import async_create_clientsession
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from homeassistant.util import dt as dt_util
from homeassistant.util.unit_conversion import EnergyConverter, VolumeConverter

from .api import (
    AccountChoice,
    ApiException,
    CannotConnect,
    CostRead,
    DominionSC,
    Forecast,
    InvalidAuth,
    MfaChallenge,
    UnsupportedAccounts,
    create_cookie_jar,
)
from .const import (
    CONF_ACCOUNT,
    CONF_EXTENDED_BACKFILL,
    CONF_LOGIN_DATA,
    COST_REQUEST_DELAY_SECONDS,
    DOMAIN,
    EXTENDED_BACKFILL_DAYS,
    LOOKBACK_DAYS,
    clean_service_addr,
)

_LOGGER = logging.getLogger(__name__)

type DominionSCConfigEntry = ConfigEntry[DominionSCCoordinator]


@dataclass
class DominionSCStatisticMetadata:
    """Metadata for creating statistics."""

    account: str
    consumption_id: str
    cost_id: str
    name_prefix: Template
    unit_class: str
    unit: str


@dataclass
class DominionSCAccountData:
    """Class to hold DominionSC account-specific data."""

    account: str
    last_changed: datetime | None


@dataclass
class DominionSCData:
    """Class to hold all DominionSC shared data and individual accounts."""

    accounts: dict[str, DominionSCAccountData]
    forecast: Forecast | None
    service_addr_account_no: str
    last_updated: datetime


@dataclass
class RecordedState:
    """
    Snapshot of what's already stored for a lookback window.

    Bundles everything ``_process_and_insert_statistics`` needs to detect
    and splice in Dominion corrections for an incremental update. Always
    ``None`` as a whole during backfill (there's nothing recorded yet to
    compare against or correct); always fully populated together during an
    incremental update, since these values only make sense as a set.
    """

    hours: set[datetime]
    consumption_by_hour: dict[datetime, float]
    cost_by_hour: dict[datetime, float]
    consumption_baseline_sum: float
    cost_baseline_sum: float


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _build_statistic_ids(
    service_addr_account_no: str,
    account: str,
) -> tuple[str, str, Template]:
    """
    Construct the statistic IDs and name prefix for a given account.

    Returns:
        (consumption_statistic_id, cost_statistic_id, name_prefix)

    Cost is tracked for every account type (ELECTRIC and GAS) now that it
    is sourced directly from Dominion's own reported numbers rather than
    self-calculated from a tariff that only applied to electric usage.

    """
    clean_addr = clean_service_addr(service_addr_account_no)
    id_prefix = (f"{clean_addr}_{account}").lower().replace("-", "_")
    consumption_id = f"{DOMAIN}:{id_prefix}_energy_consumption"
    cost_id = f"{DOMAIN}:{id_prefix}_energy_cost"
    name_prefix = Template(f"{account.title()} $stat_type {service_addr_account_no}")
    return consumption_id, cost_id, name_prefix


# Tolerance for comparing a freshly-fetched hourly value against what's
# already stored. Dominion's figures can carry harmless floating-point
# noise (e.g. unit conversion) between fetches even when nothing actually
# changed; anything at or below this is not treated as a correction.
_VALUE_MATCH_TOLERANCE = 1e-6


def _values_match(a: float, b: float | None) -> bool:
    """Return True if two hourly values are the same within tolerance."""
    if b is None:
        return False
    return abs(a - b) <= _VALUE_MATCH_TOLERANCE


class DominionSCCoordinator(DataUpdateCoordinator[DominionSCData]):
    """Handle fetching DominionSC data, updating sensors and inserting statistics."""

    config_entry: DominionSCConfigEntry

    def __init__(
        self,
        hass: HomeAssistant,
        config_entry: DominionSCConfigEntry,
    ) -> None:
        """Initialize the data handler."""
        super().__init__(
            hass,
            _LOGGER,
            config_entry=config_entry,
            name=DOMAIN,
            # Data is updated daily on DominionSC.
            # Refresh every 12h to be at most 12h behind.
            update_interval=timedelta(hours=12),
        )
        self.api = DominionSC(
            async_create_clientsession(hass, cookie_jar=create_cookie_jar()),
            config_entry.data[CONF_USERNAME],
            config_entry.data[CONF_PASSWORD],
            config_entry.data.get(CONF_LOGIN_DATA),
            AccountChoice.from_dict(config_entry.data.get(CONF_ACCOUNT)),
        )
        # Track if backfill has been initiated to prevent race condition
        # where recorder hasn't committed stats yet and backfill runs again
        self._backfill_initiated: dict[str, bool] = {}
        # Track which accounts have already had the Dominion-reported-cost
        # migration applied this run, so we don't re-check on every poll.
        self._cost_migration_checked: dict[str, bool] = {}

        @callback
        def _dummy_listener() -> None:
            pass

        # Force the coordinator to periodically update by registering at least one
        # listener. Needed when the _async_update_data below returns {} for utilities
        # that don't provide forecast, which results to no sensors added, no
        # registered listeners, and thus _async_update_data not periodically
        # getting called which is needed for _insert_statistics.
        self.async_add_listener(_dummy_listener)

    async def _async_update_data(
        self,
    ) -> DominionSCData:
        """Fetch data from API endpoint."""
        try:
            # Login expires after a few minutes.
            # Given the infrequent updating (every 12h)
            # assume previous session has expired and re-login.
            _LOGGER.debug("API: async_login")
            await self.api.async_login()
        except (InvalidAuth, MfaChallenge) as err:
            _LOGGER.error("Error during login: %s", err)
            raise ConfigEntryAuthFailed from err
        except UnsupportedAccounts as err:
            # The credentials are fine, so this must not start a reauth flow
            # (re-entering them can never fix it). UpdateFailed keeps the
            # message visible on the integration card and recovers on its own
            # once the account situation at Dominion changes.
            _LOGGER.error("Error during login: %s", err)
            raise UpdateFailed(str(err)) from err
        except CannotConnect as err:
            _LOGGER.error("Error during login: %s", err)
            raise UpdateFailed from err
        except ApiException as err:
            _LOGGER.error("Error during login: %s", err)
            raise

        accounts, service_addr_account_no = await self.api.async_get_accounts()

        try:
            _LOGGER.debug("API: async_get_forecast")
            forecast = await self.api.async_get_forecast()
        except CannotConnect as err:
            _LOGGER.error("Error getting forecast: %s", err)
            raise UpdateFailed from err
        except ApiException as err:
            _LOGGER.error("Error getting forecast: %s", err)
            raise

        _LOGGER.debug("Updating sensor data with: %s", forecast)

        # Because DominionSC provides historical usage with a delay of a couple of days
        # we need to insert data into statistics.
        last_changed_per_account = await self._insert_statistics(
            accounts, service_addr_account_no, forecast
        )

        # Build account-specific data dictionary
        account_data = {
            account: DominionSCAccountData(
                account=account,
                last_changed=last_changed_per_account.get(account),
            )
            for account in accounts
        }

        # Return combined struct with accounts and shared data
        return DominionSCData(
            accounts=account_data,
            forecast=forecast,
            service_addr_account_no=service_addr_account_no,
            last_updated=dt_util.utcnow(),
        )

    def _push_cost_statistics(
        self,
        cost_statistic_id: str,
        cost_stat_name: str,
        cost_statistics: list[StatisticData],
        operation_type: str,
        final_sum: float,
    ) -> None:
        """Build cost ``StatisticMetaData`` and push rows to the recorder."""
        cost_metadata = StatisticMetaData(
            mean_type=StatisticMeanType.NONE,
            has_sum=True,
            name=cost_stat_name,
            source=DOMAIN,
            statistic_id=cost_statistic_id,
            unit_class=None,
            unit_of_measurement="USD",
        )
        _LOGGER.info(
            "Adding %d hourly cost statistics for %s (%s, sum=%.4f)",
            len(cost_statistics),
            cost_statistic_id,
            operation_type,
            final_sum,
        )
        async_add_external_statistics(self.hass, cost_metadata, cost_statistics)

    async def _insert_statistics(
        self,
        accounts: list[str],
        service_addr_account_no: str,
        forecast: Forecast | None,
    ) -> dict[str, datetime]:
        """Insert DominionSC statistics."""
        last_changed_per_account: dict[str, datetime] = {}
        for account in accounts:
            consumption_statistic_id, cost_statistic_id, name_prefix = (
                _build_statistic_ids(service_addr_account_no, account)
            )

            _LOGGER.debug("Updating Statistics for %s", consumption_statistic_id)

            consumption_unit_class = (
                EnergyConverter.UNIT_CLASS
                if account == "ELECTRIC"
                else VolumeConverter.UNIT_CLASS
            )
            consumption_unit = (
                UnitOfEnergy.WATT_HOUR
                if account == "ELECTRIC"
                else UnitOfVolume.CUBIC_FEET
            )

            # Placeholder hook (currently a no-op): pre-existing cost
            # statistics from older versions that self-calculated cost via a
            # rate schedule are left untouched. All newly written cost
            # statistics use Dominion-reported cost going forward.
            if not self._cost_migration_checked.get(account, False):
                await self._migrate_cost_statistics_if_needed(
                    account, cost_statistic_id, name_prefix, forecast
                )
                self._cost_migration_checked[account] = True

            # Check if we have existing statistics
            last_stat = await get_instance(self.hass).async_add_executor_job(
                get_last_statistics,
                self.hass,
                1,
                consumption_statistic_id,
                True,
                {"sum"},
            )

            consumption_exists = bool(last_stat.get(consumption_statistic_id))

            last_cost_stat = await get_instance(self.hass).async_add_executor_job(
                get_last_statistics, self.hass, 1, cost_statistic_id, True, {"sum"}
            )

            if not consumption_exists:
                # No statistics - perform initial backfill
                if self._backfill_initiated.get(account, False):
                    # Backfill was already started, waiting for recorder to commit
                    _LOGGER.debug(
                        "Backfill already initiated for %s, "
                        "waiting for recorder to commit",
                        consumption_statistic_id,
                    )
                    continue

                _LOGGER.info(
                    "First statistics update for %s - "
                    "backfilling since last billing cycle.",
                    account,
                )
                self._backfill_initiated[account] = True

            dominionsc_metadata = DominionSCStatisticMetadata(
                account=account,
                consumption_id=consumption_statistic_id,
                cost_id=cost_statistic_id,
                name_prefix=name_prefix,
                unit_class=consumption_unit_class,
                unit=consumption_unit,
            )

            if not consumption_exists:
                await self._backfill_statistics(
                    dominionsc_metadata,
                    last_changed_per_account,
                    forecast,
                )
            else:
                # Statistics exist - perform incremental update
                self._backfill_initiated[account] = False
                _LOGGER.debug(
                    "Found existing statistics for %s, performing incremental update",
                    consumption_statistic_id,
                )

                await self._update_statistics(
                    dominionsc_metadata,
                    last_stat,
                    last_cost_stat,
                    last_changed_per_account,
                    forecast,
                )

        return last_changed_per_account

    async def _migrate_cost_statistics_if_needed(
        self,
        account: str,
        cost_statistic_id: str,
        name_prefix: Template,
        forecast: Forecast | None,
    ) -> None:
        """
        No-op placeholder for existing users' pre-existing cost statistics.

        Old (estimated) cost statistics from prior versions of this
        integration are left exactly as they are. No historical rewrite or
        splicing is performed. Going forward, all newly written cost
        statistics (both backfill and incremental update) use
        Dominion-reported cost via ``DominionSC.async_get_cost_reads``
        instead of the removed rate-schedule/fixed-rate calculation.
        """
        return

    @staticmethod
    def _bucket_cost_reads(cost_reads: list[CostRead]) -> dict[datetime, float]:
        """Aggregate CostRead intervals into hourly buckets."""
        hourly_cost: dict[datetime, float] = {}
        for read in cost_reads:
            hour_start = read.start_time.replace(minute=0, second=0, microsecond=0)
            hourly_cost[hour_start] = hourly_cost.get(hour_start, 0.0) + read.cost
        return hourly_cost

    async def _fetch_recorded_state(
        self,
        metadata: DominionSCStatisticMetadata,
        window_start_dt: datetime,
        window_end_dt: datetime,
    ) -> RecordedState:
        """
        Read back what's currently stored for a lookback window.

        Fetches, for both consumption and (if applicable) cost:
          - every hour already recorded within ``window_start_dt``..
            ``window_end_dt``, and its value, so freshly-fetched Dominion
            data can be compared against it to detect corrections
          - the cumulative sum immediately *before* the window starts, so a
            correction partway through the window can have every
            subsequent sum recomputed correctly

        This is read-only and has no side effects; it's the counterpart to
        ``_build_corrected_statistic_rows``, which consumes its output.
        """

        async def _hourly_values(statistic_id: str) -> dict[datetime, float]:
            rows: list[dict] = (
                await get_instance(self.hass).async_add_executor_job(
                    statistics_during_period,
                    self.hass,
                    window_start_dt,
                    window_end_dt,
                    {statistic_id},
                    "hour",
                    None,
                    {"start", "state"},
                )
            ).get(statistic_id, [])
            values: dict[datetime, float] = {}
            for row in rows:
                ts = row["start"]
                hour_dt = (
                    datetime.fromtimestamp(ts, tz=dt_util.UTC)
                    if isinstance(ts, (int, float))
                    else ts
                )
                values[hour_dt] = float(row.get("state") or 0.0)
            return values

        async def _baseline_sum(statistic_id: str) -> float:
            rows: list[dict] = (
                await get_instance(self.hass).async_add_executor_job(
                    statistics_during_period,
                    self.hass,
                    datetime.min.replace(tzinfo=dt_util.UTC),
                    window_start_dt,
                    {statistic_id},
                    "hour",
                    None,
                    {"start", "sum"},
                )
            ).get(statistic_id, [])
            return float(rows[-1].get("sum") or 0.0) if rows else 0.0

        consumption_by_hour = await _hourly_values(metadata.consumption_id)
        consumption_baseline_sum = await _baseline_sum(metadata.consumption_id)

        cost_by_hour: dict[datetime, float] = {}
        cost_baseline_sum = 0.0
        if metadata.cost_id:
            cost_by_hour = await _hourly_values(metadata.cost_id)
            cost_baseline_sum = await _baseline_sum(metadata.cost_id)

        return RecordedState(
            hours=set(consumption_by_hour),
            consumption_by_hour=consumption_by_hour,
            cost_by_hour=cost_by_hour,
            consumption_baseline_sum=consumption_baseline_sum,
            cost_baseline_sum=cost_baseline_sum,
        )

    async def _backfill_statistics(
        self,
        metadata: DominionSCStatisticMetadata,
        last_changed_per_account: dict[str, datetime],
        forecast: Forecast,
    ) -> None:
        """Backfill historical statistics for initial setup."""
        today = date.today()
        billing_cycle_start = forecast.start_date
        data_date = today - timedelta(days=1)  # Yesterday

        extended = self.config_entry.options.get(CONF_EXTENDED_BACKFILL, False)

        if extended:
            start_date = today - timedelta(days=EXTENDED_BACKFILL_DAYS)
        else:
            start_date = billing_cycle_start

        # Cost is Dominion-reported and is only ever fetched for the current
        # (still-open) billing cycle, regardless of how far back consumption
        # is backfilled -- Dominion does not expose accurate hourly cost for
        # closed billing cycles the way it does for the current one.
        cost_start_date = billing_cycle_start

        _LOGGER.debug(
            "Backfilling statistics from %s to %s "
            "(extended=%s, billing_cycle_start=%s, cost_start_date=%s)",
            start_date,
            data_date,
            extended,
            billing_cycle_start,
            cost_start_date,
        )

        await self._process_and_insert_statistics(
            metadata=metadata,
            start_date=start_date,
            data_date=data_date,
            consumption_sum=0.0,  # Start from 0 for backfill
            cost_sum=0.0,  # Start from 0 for backfill
            last_stat_dt=None,  # No previous stat for backfill
            last_changed_per_account=last_changed_per_account,
            forecast=forecast,
            cost_start_date=cost_start_date,
        )

    async def _update_statistics(
        self,
        metadata: DominionSCStatisticMetadata,
        last_stat: dict,
        last_cost_stat: dict,
        last_changed_per_account: dict[str, datetime],
        forecast: Forecast,
    ) -> None:
        """Update statistics with new data since last recorded statistic."""
        try:
            last_stat_data = last_stat[metadata.consumption_id][0]
            last_stat_start = last_stat_data["start"]
            consumption_sum = float(last_stat_data.get("sum") or 0)

            _LOGGER.debug(
                "Last statistic for %s: start=%s (type=%s), sum=%.3f",
                metadata.consumption_id,
                last_stat_start,
                type(last_stat_start).__name__,
                consumption_sum,
            )

            if isinstance(last_stat_start, (int, float)):
                last_stat_dt = datetime.fromtimestamp(last_stat_start, tz=dt_util.UTC)
            else:
                last_stat_dt = last_stat_start

            local_tz = dt_util.get_default_time_zone()
            last_stat_local = last_stat_dt.astimezone(local_tz)
            last_stat_date = last_stat_local.date()

        except (KeyError, IndexError, TypeError, ValueError) as err:
            _LOGGER.warning(
                "Error parsing last statistic for %s: %s (last_stat=%s)",
                metadata.consumption_id,
                err,
                last_stat,
            )
            return

        cost_sum = 0.0
        if metadata.cost_id:
            try:
                cost_sum = float(last_cost_stat[metadata.cost_id][0].get("sum") or 0)
            except (KeyError, IndexError, TypeError, ValueError) as err:
                _LOGGER.debug(
                    "WARNING: Unable to get cost_sum: %s, %s, %s",
                    str(last_cost_stat),
                    metadata.cost_id,
                    err,
                )

        today = date.today()
        data_date = today - timedelta(days=1)  # Yesterday is the most recent complete day

        _LOGGER.debug(
            "Date comparison: last_stat_date=%s, data_date=%s",
            last_stat_date,
            data_date,
        )

        # Look back LOOKBACK_DAYS from yesterday to catch late-arriving data.
        oldest_available = forecast.start_date
        lookback_date = max(data_date - timedelta(days=LOOKBACK_DAYS), oldest_available)

        start_date = min(last_stat_date + timedelta(days=1), lookback_date)
        if start_date < oldest_available:
            _LOGGER.warning(
                "Statistics are very stale (last: %s). "
                "Limiting fetch to last billing cycle. "
                "Some historical data may be lost.",
                last_stat_date,
            )
            start_date = oldest_available

        tz = await dt_util.async_get_time_zone(self.api.get_timezone())
        lookback_start_dt = datetime.combine(start_date, datetime.min.time()).replace(
            tzinfo=tz
        )
        lookback_end_dt = datetime.combine(
            data_date + timedelta(days=1), datetime.min.time()
        ).replace(tzinfo=tz)

        recorded = await self._fetch_recorded_state(
            metadata, lookback_start_dt, lookback_end_dt
        )

        expected_dates: set[date] = set()
        d = start_date
        while d <= data_date:
            expected_dates.add(d)
            d += timedelta(days=1)

        covered_dates: set[date] = set()
        for h in recorded.hours:
            local_h = h.astimezone(tz) if tz else h
            covered_dates.add(local_h.date())

        missing_dates = expected_dates - covered_dates

        if missing_dates:
            _LOGGER.info(
                "Detected %d missing date(s) in lookback window: %s",
                len(missing_dates),
                sorted(missing_dates),
            )

        # Cost (Dominion-reported) is only fetched within the current
        # billing cycle; older gap-fill dates before the cycle start won't
        # get cost re-fetched (Dominion doesn't expose it for closed
        # cycles), but consumption gap-fill is unaffected.
        cost_start_date = max(start_date, forecast.start_date)

        _LOGGER.debug(
            "Checking for statistics updates/corrections from %s to %s "
            "(lookback=%d days, existing_hours=%d, missing_dates=%d, "
            "consumption_sum=%.3f%s)",
            start_date,
            data_date,
            (data_date - start_date).days,
            len(recorded.hours),
            len(missing_dates),
            consumption_sum,
            f", cost_sum={cost_sum:.3f}" if metadata.cost_id else "",
        )

        await self._process_and_insert_statistics(
            metadata=metadata,
            start_date=start_date,
            data_date=data_date,
            consumption_sum=consumption_sum,
            cost_sum=cost_sum,
            last_stat_dt=last_stat_dt,
            last_changed_per_account=last_changed_per_account,
            forecast=forecast,
            cost_start_date=cost_start_date,
            recorded=recorded,
        )

    async def _process_and_insert_statistics(
        self,
        metadata: DominionSCStatisticMetadata,
        start_date: date,
        data_date: date,
        consumption_sum: float,
        cost_sum: float,
        last_stat_dt: datetime | None,
        last_changed_per_account: dict[str, datetime],
        forecast: Forecast,
        cost_start_date: date | None = None,
        recorded: RecordedState | None = None,
    ) -> None:
        """
        Process usage data and insert statistics. Common logic for backfill and updates.

        Consumption is fetched from the interval-read endpoint as before.
        Cost is fetched separately, directly from Dominion's own reported
        per-interval cost (``DominionSC.async_get_cost_reads``), scoped to
        ``cost_start_date``..``data_date`` (never earlier than the current
        billing cycle start). This applies to both ELECTRIC and GAS
        accounts.

        During backfill (``recorded`` is None), every fetched hour is simply
        appended.

        Dominion releases data in complete day-chunks and does not report
        partial days or omit individual hours within a reported day. A day
        that Dominion has not yet reported simply produces no interval rows
        at all from the API for that date -- it never reaches
        ``hourly_consumption``/``hourly_cost`` in the first place, so there
        is nothing to distinguish from a legitimate zero. A day or hour
        that *is* reported with a true value of zero (e.g. no gas usage on
        a day nobody was home) is written faithfully as zero; this
        integration does not attempt to guess whether a reported zero
        "really" means zero or means "not available yet", since Dominion's
        own release pattern already makes that distinction for us.

        During incremental updates, Dominion sometimes revises a day's
        consumption/cost a day or two after it was first reported (e.g. a
        meter read correction). To catch this, every hour in the lookback
        window is re-fetched and compared against what's already stored
        (``recorded.consumption_by_hour``/``recorded.cost_by_hour``), not
        just hours that are missing. Home Assistant's external statistics
        API upserts on ``(statistic_id, start)``, so re-sending a
        previously-recorded hour with a corrected ``state``/``sum``
        overwrites it in place rather than duplicating it. Because the
        ``sum`` column is cumulative, changing one hour's value requires
        recomputing every subsequent hour's sum too -- this is done by
        rebuilding the whole window from ``recorded.consumption_baseline_sum``/
        ``recorded.cost_baseline_sum`` (the stored cumulative sum immediately
        before the window starts) rather than by patching a single row in
        place. Hours whose freshly-fetched value exactly matches what's
        already stored are still recomputed for their sum (needed for
        correctness once an earlier hour in the window changes) but this is
        a cheap, idempotent no-op when nothing in the window actually changed.
        """
        tz = await dt_util.async_get_time_zone(self.api.get_timezone())
        start = datetime.combine(start_date, datetime.min.time()).replace(tzinfo=tz)
        end = datetime.combine(data_date, datetime.min.time()).replace(tzinfo=tz)

        is_backfill = recorded is None
        initial_sum = consumption_sum

        try:
            _LOGGER.debug("API: async_get_usage_reads")
            usage_reads = await self.api.async_get_usage_reads(
                metadata.account, start, end
            )
        except (CannotConnect, ApiException) as err:
            _LOGGER.warning("Could not fetch statistics data: %s", err)
            return

        if not usage_reads:
            _LOGGER.debug(
                "No interval data for statistics (requested %s to %s). "
                "API may not have data available yet.",
                start_date,
                data_date,
            )
            if last_stat_dt:
                last_changed_per_account[metadata.account] = last_stat_dt
            return

        _LOGGER.debug("Received %d intervals for statistics", len(usage_reads))

        # ── Consumption: aggregate into hourly buckets ────────────────────
        hourly_consumption: dict[datetime, float] = {}
        for usage_read in sorted(usage_reads, key=lambda i: i.start_time):
            hour_start = usage_read.start_time.replace(
                minute=0, second=0, microsecond=0
            )
            hourly_consumption[hour_start] = (
                hourly_consumption.get(hour_start, 0.0) + usage_read.consumption
            )

        # ── Cost: fetched directly from Dominion, current billing cycle only ──
        hourly_cost: dict[datetime, float] = {}
        if metadata.cost_id and cost_start_date is not None:
            cost_fetch_start = max(cost_start_date, start_date)
            if cost_fetch_start <= data_date:
                try:
                    _LOGGER.debug("API: async_get_cost_reads")
                    cost_reads = await self.api.async_get_cost_reads(
                        metadata.account,
                        cost_fetch_start,
                        data_date,
                        request_delay_seconds=COST_REQUEST_DELAY_SECONDS,
                    )
                except (CannotConnect, ApiException) as err:
                    _LOGGER.warning(
                        "Could not fetch Dominion-reported cost data for %s: %s",
                        metadata.cost_id,
                        err,
                    )
                    cost_reads = []

                for hour_start, cost in self._bucket_cost_reads(cost_reads).items():
                    hourly_cost[hour_start] = hourly_cost.get(hour_start, 0.0) + cost

        if is_backfill:
            consumption_statistics, consumption_sum = self._build_statistic_rows(
                hourly_consumption, consumption_sum
            )
            cost_statistics, cost_sum = (
                self._build_statistic_rows(hourly_cost, cost_sum)
                if metadata.cost_id
                else ([], cost_sum)
            )
            new_hours_count = len(consumption_statistics)
        else:
            consumption_statistics, consumption_sum, corrected = (
                self._build_corrected_statistic_rows(
                    hourly_consumption,
                    recorded.consumption_by_hour,
                    recorded.consumption_baseline_sum,
                )
            )
            cost_statistics, cost_sum = ([], cost_sum)
            cost_corrected = False
            if metadata.cost_id:
                cost_statistics, cost_sum, cost_corrected = (
                    self._build_corrected_statistic_rows(
                        hourly_cost,
                        recorded.cost_by_hour,
                        recorded.cost_baseline_sum,
                    )
                )
            new_hours_count = len(set(hourly_consumption) - recorded.hours)
            if corrected:
                _LOGGER.info(
                    "Correction detected for %s: Dominion revised one or "
                    "more previously-recorded hours; rewriting affected "
                    "statistics from the first changed hour onward.",
                    metadata.consumption_id,
                )
            if cost_corrected:
                _LOGGER.info(
                    "Correction detected for %s: Dominion revised one or "
                    "more previously-recorded hours; rewriting affected "
                    "statistics from the first changed hour onward.",
                    metadata.cost_id,
                )

        if not consumption_statistics and not cost_statistics:
            _LOGGER.debug(
                "No new or corrected statistics for %s "
                "(lookback window unchanged)",
                metadata.consumption_id,
            )
            if last_stat_dt:
                last_changed_per_account[metadata.account] = last_stat_dt
            return

        if not is_backfill and consumption_statistics:
            _LOGGER.info(
                "Writing %d hour(s) for %s (%d newly-available, %d rewritten "
                "for sum continuity/correction)",
                len(consumption_statistics),
                metadata.consumption_id,
                new_hours_count,
                len(consumption_statistics) - new_hours_count,
            )

        last_changed_per_account[metadata.account] = usage_reads[-1].end_time

        operation_type = "backfill" if initial_sum == 0.0 else "update"

        if consumption_statistics:
            consumption_metadata = StatisticMetaData(
                mean_type=StatisticMeanType.NONE,
                has_sum=True,
                name=metadata.name_prefix.substitute(stat_type="consumption"),
                source=DOMAIN,
                statistic_id=metadata.consumption_id,
                unit_class=metadata.unit_class,
                unit_of_measurement=metadata.unit,
            )
            _LOGGER.info(
                "Adding %d hourly statistics for %s (%s, sum=%.3f)",
                len(consumption_statistics),
                metadata.consumption_id,
                operation_type,
                consumption_sum,
            )
            async_add_external_statistics(
                self.hass, consumption_metadata, consumption_statistics
            )

        if metadata.cost_id and cost_statistics:
            self._push_cost_statistics(
                metadata.cost_id,
                metadata.name_prefix.substitute(stat_type="cost"),
                cost_statistics,
                operation_type,
                cost_sum,
            )

    @staticmethod
    def _build_statistic_rows(
        hourly_values: dict[datetime, float], running_sum: float
    ) -> tuple[list[StatisticData], float]:
        """Build StatisticData rows from hourly values, appending to running_sum."""
        rows: list[StatisticData] = []
        for hour_start in sorted(hourly_values.keys()):
            value = hourly_values[hour_start]
            running_sum += value
            rows.append(StatisticData(start=hour_start, state=value, sum=running_sum))
        return rows, running_sum

    @staticmethod
    def _build_corrected_statistic_rows(
        fresh_hourly_values: dict[datetime, float],
        existing_hourly_values: dict[datetime, float],
        baseline_sum: float,
    ) -> tuple[list[StatisticData], float, bool]:
        """
        Rebuild a lookback window's statistic rows from freshly-fetched values.

        Compares each fetched hour against what's already recorded. If any
        hour's value has changed (a Dominion correction), every hour from
        that point forward is rewritten with a recomputed cumulative sum so
        the ``sum`` column stays consistent. If nothing changed, an empty
        list is returned so no redundant writes hit the recorder.

        Returns (rows_to_write, final_running_sum, corrected).
        """
        if not fresh_hourly_values:
            # Nothing fetched for this window; nothing to compare or write.
            # Recompute what the running sum would be from existing data so
            # callers have a correct value even when returning no rows.
            final_sum = baseline_sum
            for hour_start in sorted(existing_hourly_values.keys()):
                final_sum += existing_hourly_values[hour_start]
            return [], final_sum, False

        all_hours = sorted(fresh_hourly_values.keys())
        corrected = False
        first_changed_index: int | None = None
        for i, hour_start in enumerate(all_hours):
            fresh_value = fresh_hourly_values[hour_start]
            existing_value = existing_hourly_values.get(hour_start)
            is_new_hour = hour_start not in existing_hourly_values
            if is_new_hour:
                if first_changed_index is None:
                    first_changed_index = i
                continue
            if not _values_match(fresh_value, existing_value):
                corrected = True
                if first_changed_index is None:
                    first_changed_index = i

        if first_changed_index is None:
            # Every fetched hour already matches what's recorded -- nothing
            # to write. Report the running sum through the end of the window
            # for the caller's bookkeeping.
            final_sum = baseline_sum
            for hour_start in all_hours:
                final_sum += fresh_hourly_values[hour_start]
            return [], final_sum, False

        # Recompute the running sum up to (not including) the first changed
        # hour using the values already on record, then rebuild every hour
        # from there forward using the freshly-fetched values.
        running_sum = baseline_sum
        for hour_start in all_hours[:first_changed_index]:
            running_sum += existing_hourly_values.get(
                hour_start, fresh_hourly_values[hour_start]
            )

        rows: list[StatisticData] = []
        for hour_start in all_hours[first_changed_index:]:
            value = fresh_hourly_values[hour_start]
            running_sum += value
            rows.append(StatisticData(start=hour_start, state=value, sum=running_sum))

        return rows, running_sum, corrected
