"""Historify wire contract. No server or broker needed."""

import json

import httpx

from openalgo import api


def test_historify_requests():
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        assert request.method == "POST"
        assert request.url.host == "example.invalid"
        assert request.url.path.startswith("/api/v1/historify/")
        assert payload.pop("apikey") == "test-key"
        calls.append((request.url.path.split("historify/")[1], payload))
        return httpx.Response(200, json={"status": "success", "job_id": "1234abcd"})

    with api(api_key="test-key", host="https://example.invalid") as client:
        client.close()
        client.client = httpx.Client(transport=httpx.MockTransport(handler))
        row = {"symbol": "SBIN", "exchange": "NSE"}
        h = client.historify
        h.add_to_watchlist(**row)
        h.bulk_to_watchlist(symbols=[row])
        h.list_watchlist()
        job = h.download(from_date="2026-03-22", to_date="2026-04-22")
        h.job_status(job_id=job["job_id"])
        h.create_schedule(schedule_type="daily", run_time="18:00")
        h.create_schedule(schedule_type="interval", interval_value=2,
                          interval_unit="hours", data_interval="1m", name="Intraday")
        h.remove_from_watchlist(**row)
    assert calls == [
        ("watchlist/add", row),
        ("watchlist/bulk", {"symbols": [row]}),
        ("watchlist/list", {}),
        ("download", {"from_date": "2026-03-22", "to_date": "2026-04-22",
                      "incremental": False, "data_interval": "daily"}),
        ("jobs/status", {"job_id": "1234abcd"}),
        ("schedules/create", {"schedule_type": "daily", "run_time": "18:00",
                              "data_interval": "daily", "lookback_days": 1}),
        ("schedules/create", {"schedule_type": "interval", "interval_value": 2,
                              "interval_unit": "hours", "data_interval": "1m",
                              "name": "Intraday", "lookback_days": 1}),
        ("watchlist/remove", row),
    ]


def test_server_error_is_preserved():
    def handler(request):
        return httpx.Response(403, json={"status": "error", "message": "Invalid API key"})

    with api(api_key="test-key") as client:
        client.close()
        client.client = httpx.Client(transport=httpx.MockTransport(handler))
        assert client.historify.list_watchlist() == {
            "status": "error", "message": "Invalid API key", "code": 403,
        }
