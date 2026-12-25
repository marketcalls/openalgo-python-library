"""Python bindings for the OpenAlgo v1 Historify watchlist and scheduler."""


class Historify:
    """Use the parent client's connection pool, API key and timeout."""

    def __init__(self, client):
        self._client = client

    def _post(self, path, **data):
        return self._client._post(
            "historify/" + path, {"apikey": self._client.api_key, **data}
        )

    def list_watchlist(self):
        """List the installation's Historify symbols."""
        return self._post("watchlist/list")

    def add_to_watchlist(self, *, symbol, exchange):
        """Add one OpenAlgo symbol and exchange."""
        return self._post("watchlist/add", symbol=symbol, exchange=exchange)

    def bulk_to_watchlist(self, *, symbols):
        """Add up to 500 symbol/exchange dictionaries. Inspect failed for rejects."""
        return self._post("watchlist/bulk", symbols=symbols)

    def remove_from_watchlist(self, *, symbol, exchange):
        """Remove a watchlist entry without deleting its downloaded candles."""
        return self._post("watchlist/remove", symbol=symbol, exchange=exchange)

    def download(self, *, from_date, to_date, data_interval="daily", incremental=False):
        """Start a watchlist download. Dates use YYYY-MM-DD. Poll using job_id."""
        return self._post(
            "download", from_date=from_date, to_date=to_date,
            data_interval=data_interval, incremental=incremental,
        )

    def job_status(self, *, job_id):
        """Return the watchlist job's state and symbol counts."""
        return self._post("jobs/status", job_id=job_id)

    def create_schedule(
        self, *, schedule_type, data_interval="daily", run_time=None,
        lookback_days=1, name=None, interval_value=None, interval_unit=None,
    ):
        """Create a recurring daily (HH:MM IST) or interval watchlist download."""
        options = {
            "name": name, "run_time": run_time,
            "interval_value": interval_value, "interval_unit": interval_unit,
        }
        return self._post(
            "schedules/create", schedule_type=schedule_type, data_interval=data_interval,
            lookback_days=lookback_days,
            **{k: v for k, v in options.items() if v is not None},
        )
