# Home Assistant Integration for Dominion Energy SC

[![hacs_badge](https://img.shields.io/badge/HACS-Custom-41BDF5.svg)](https://github.com/hacs/integration)
[![GitHub Release](https://img.shields.io/github/release/sctigercat1/ha-dominion-sc.svg)](https://github.com/sctigercat1/ha-dominion-sc/releases)
[![License](https://img.shields.io/github/license/sctigercat1/ha-dominion-sc.svg)](LICENSE)

A Home Assistant custom integration for Dominion Energy South Carolina customers to monitor their energy usage and billing information.

## Features

- **Hourly Interval Energy Usage Data**: Track your energy consumption with hourly granularity
- **Hourly Dominion-Reported Cost**: Cost is retrieved directly from Dominion Energy's own reported figures at hourly granularity for your current billing cycle, rather than estimated from a published rate schedule
- **Automatic Correction Handling**: If Dominion revises a previously-reported hour's consumption or cost (which can happen a day or two after it was first reported), the corrected value is detected on the next poll and the stored statistic is updated to match
- **Billing Information**: Monitor current billing cycle costs and forecasts
- **Energy Dashboard Compatibility**: Seamlessly integrate with Home Assistant's Energy Dashboard
- **Automatic Updates**: Data refreshes every 12 hours
- **Multiple Energy Sources**: Support for both electric and gas services at the same service address

## Installation

### HACS (Recommended)

1. Open HACS in your Home Assistant instance
2. Click on the three dots in the top right corner
3. Select "Custom repositories"
4. Add `https://github.com/sctigercat1/ha-dominion-sc` as an integration repository
5. Click "Explore & Download Repositories"
6. Search for "Dominion Energy SC"
7. Click "Download"
8. Restart Home Assistant

### Manual Installation

1. Download the latest release from the [releases page](https://github.com/sctigercat1/ha-dominion-sc/releases)
2. Extract the `custom_components/dominionsc` folder to your Home Assistant `custom_components` directory
3. Restart Home Assistant

## Configuration

### Initial Setup & Installation Parameters

1. Go to **Settings** → **Devices & Services**
2. Click **Add Integration**
3. Search for "Dominion Energy SC"
4. Enter your Dominion Energy SC account credentials:
   - **Username**: Your Dominion Energy SC online account username
   - **Password**: Your Dominion Energy SC online account password
5. Complete two-factor authentication when prompted
   - **Recommended**: Use SMS-based verification for better reliability
   - If your login has more than one open account, choose the one to use when asked
6. Select your historical data backfill preference:
   - **Backfill extra consumption data**: Load up to 365 days of historical electric and gas consumption data (default: off, backfills only the current billing cycle)
7. Click **Submit**

Cost is not configurable — it is always retrieved directly from Dominion Energy's own reported figures for your current billing cycle (see [Cost Data](#cost-data) below), so there is no cost mode or rate to select during setup.

### Configuration Parameters

| Parameter | Description | Required | Default |
|-----------|-------------|----------|---------|
| Username | Dominion Energy SC account username | Yes | - |
| Password | Dominion Energy SC account password | Yes | - |
| Extended Backfill | Load up to 365 days of historical consumption data | No | Off |

### Cost Data

Cost is pulled directly from Dominion Energy's own reported per-interval cost figures (the same numbers Dominion's own usage charts show), rather than calculated from a published rate schedule. This means cost automatically reflects whatever tariff, riders, and fixed charges actually apply to your account, without this integration needing to know or track them.

The trade-off is availability: Dominion only exposes this data at hourly granularity for your **current, still-open billing cycle**. It is not available for prior (closed) billing cycles, so:

- Cost statistics are only ever fetched and inserted for the current billing cycle, regardless of whether extended consumption backfill is enabled.
- There is no option to backfill cost for past billing cycles.
- The options flow has no cost-related settings to change after setup.

### Correction Handling

Dominion sometimes revises a previously-reported hour's consumption or cost a day or two after it was first reported (for example, a meter-read correction). On every poll, this integration re-checks the last several days of data (not just newly-missing hours) and compares the freshly-fetched values against what's already stored. If a previously-recorded hour's value has changed, the corrected value — and every subsequent hour's cumulative sum in that statistic series — is rewritten to stay consistent. Unchanged hours are left untouched, so this is a no-op on most polls.

This only covers the recent lookback window (a few days); a correction to older, already-finalized data will not be picked up automatically.

## Removal

This integration follows standard integration removal. No extra steps are required.

## Sensors

The integration creates the following sensors:

### Energy Source Sensors (per energy source, e.g. Electric)

- **{Account} Latest Data** (e.g. "Electric Latest Data"): Timestamp of the most recent energy data interval received from Dominion Energy SC

### Billing Sensors (per service address)

- **Last Polling**: Timestamp of when the Dominion Energy SC website was last polled for energy source data changes
- **Cost to Date**: Current billing cycle cost in USD
- **Forecasted Cost**: Projected end-of-cycle cost in USD
- **Typical Cost**: Historical average cost for comparison in USD
- **Start Date**: Billing cycle start date
- **End Date**: Billing cycle end date

All monetary sensors display in USD with 2 decimal precision.

## Example Usage

### Viewing Your Data

Energy data can be viewed in two locations:
- **Energy Dashboard**: For electric consumption, electric cost, and gas consumption
- **Sensors**: As described in the Sensors section above

### Energy Dashboard Integration

The integration provides three statistics for the Energy Dashboard:

| Statistic | Description | Unit |
|-----------|-------------|------|
| `dominionsc:<your_service_address>_electric_energy_consumption` | Hourly electric consumption | Wh |
| `dominionsc:<your_service_address>_electric_energy_cost` | Hourly electric cost (Dominion-reported, current billing cycle) | USD |
| `dominionsc:<your_service_address>_gas_energy_consumption` | Hourly gas consumption | ft³ |
| `dominionsc:<your_service_address>_gas_energy_cost` | Hourly gas cost (Dominion-reported, current billing cycle) | USD |

**To add statistics to the Energy Dashboard:**

1. Go to **Settings** → **Dashboards** → **Energy**
2. Under **Electricity grid**, click **Add consumption**
3. Search for your service address or "electric"
4. Select the appropriate consumption statistic as described in the table above
5. For cost tracking (optional), select **Use an entity tracking the total costs**
6. Select the appropriate cost statistic
7. For gas consumption (if applicable), navigate to **Gas consumption** and repeat the process with the gas consumption statistic

### Creating Automations

Example automation to notify when forecasted costs exceed a threshold:

```yaml
automation:
  - alias: "High Energy Cost Alert"
    trigger:
      - platform: numeric_state
        entity_id: sensor.<your_service_address>_current_bill_forecasted_cost
        above: 150
    action:
      - service: notify.mobile_app
        data:
          message: "Your forecasted energy cost is ${{ states('sensor.<your_service_address>_current_bill_forecasted_cost') }}"
```

## Troubleshooting

### Authentication Issues

If you receive authentication errors:
1. Verify your credentials at [dominionenergy.com](https://www.dominionenergy.com)
2. If you recently changed your password, remove and re-add the integration
3. Ensure two-factor authentication is properly configured
   - **Recommended**: Use SMS-based verification for better reliability
4. Check the Home Assistant logs for specific error messages

### Data Not Updating

- The integration polls every 12 hours by default
- Manual refresh: Go to **Settings** → **Devices & Services** → **Dominion Energy SC** → Click the three dots → **Reload**
- Check your internet connection
- Verify Dominion Energy SC's website is accessible

## Known Limitations

- **Data Delay**: Energy usage data is reported by Dominion Energy SC with a 24-48 hour delay, and Dominion occasionally revises recently-reported values afterward. Real-time monitoring is not available. The API is polled every 12 hours, and the last several days are re-checked on each poll to catch late-arriving data and corrections (see [Correction Handling](#correction-handling))
- **Older Gas History Is 1000x Too Large**: Versions before this fix recorded gas consumption 1000 times too large (for example 14,000 ft³ where Dominion reports 14 ft³). Gas data recorded from the first update after upgrading is correct, and the last few days are re-checked and corrected on that update. Earlier history is not rewritten, so the Energy Dashboard shows an abrupt drop in gas usage where the corrected data begins. Electric is not affected
- **One Account per Login**: Only one account (service address) per Dominion Energy SC login is tracked. Closed accounts, and accounts on their final bill (for example, your old account after moving), are ignored. A single open account is used automatically; if several are open, setup asks which one to use. To switch accounts later, remove and re-add the integration. A login with no open account shows an error on the integration card
- **No Time-of-Use Data**: Time-of-use pricing breakdowns are not available
- **No Solar/Grid Export**: Energy provided back to the grid from sources like solar panels is not yet supported
- **Cost Limited to Current Billing Cycle**: Because cost is retrieved directly from Dominion rather than calculated locally, it is only available for the current, still-open billing cycle. Cost statistics for prior billing cycles are not backfilled, and there is no local rate-schedule fallback if Dominion's cost data is temporarily unavailable
- **TFA Required**: The account must have TFA activated; flows are not supported for accounts without TFA

## Support

- [Open an issue](https://github.com/sctigercat1/ha-dominion-sc/issues)

## Contributing

Contributions are welcome! Please submit a pull request with your proposed changes.

### Development Environment Setup
```bash
git clone https://github.com/sctigercat1/ha-dominion-sc.git
cd ha-dominion-sc
./scripts/setup
```

### Code Validation

After each change, please run the following scripts to format/check your code with `ruff` and run unit tests.

```bash
./scripts/lint
./scripts/test
```

## Credits

This project was inspired by [Opower](https://www.home-assistant.io/integrations/opower/), [ha-dominion-energy](https://github.com/YeomansIII/ha-dominion-energy), [ha-unraid](https://github.com/ruaan-deysel/ha-unraid), and [integration_blueprint](https://github.com/ludeeus/integration_blueprint). Much appreciated!

Special thanks also to the Home Assistant and HACS communities.

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Disclaimer

This is an unofficial integration and is not affiliated with, endorsed by, or connected to Dominion Energy SC. Use at your own risk. The authors are not responsible for any issues that may arise from using this integration.

## Privacy

This integration communicates directly with Dominion Energy SC's servers using your credentials. No data is sent to third parties. Your credentials are stored securely in Home Assistant's configuration and are only used to authenticate with Dominion Energy SC.