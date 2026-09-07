from openelectricity import OEClient
from openelectricity.types import MarketMetric
from datetime import datetime, timedelta

with OEClient() as client:
    response = client.get_market(
        network_code="NEM",
        metrics=[MarketMetric.DEMAND, MarketMetric.DEMAND_ENERGY],
        interval="5m",
        date_start=datetime.now() - timedelta(days=1),
        primary_grouping="network_region"
    )

    for timeseries in response.data:
        print(f"Metric: {timeseries.metric} ({timeseries.unit})")
        for result in timeseries.results:
            print(f"  {result.name}: {len(result.data)} intervals")