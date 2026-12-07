# Training time and cost

Every training run reports its wall-clock time, training engine time (forward and backward
passes only), throughput (trained tokens per engine second), seconds per step, and its cost
once its worker pool has a price per hour.

- **Price per hour per worker pool**: `GET /api/v1/compute-prices/` lists pools and their
  current price; `POST {pool, price_per_hour, currency}` sets one (manager role). Prices are
  append-only `RateRevision` records (`resource_kind=training_compute`, `unit=hour`,
  `provider=worker-pool:<id>`). A pool's **first** price also covers its earlier runs. Later
  changes apply from the moment they are set, so past runs keep the price they started with.
- **Run cost**: wall-clock seconds from start to finish (or to now while running) × the price in
  effect when the run started. It's returned as `economics` on each training run. Synthetic runs
  cost nothing.
- **Live**: the progress panel shows the cost so far and the projected cost at the end, from the
  run's own pace.
- **Estimate before launch**: the setup check estimates GPU wall time from the latest completed
  run on the same pool with the same runtime, base model, recipe and device, scaled by
  next-token pairs, and prices it. CPU process time is not costed, because it is not what a
  machine bills.
