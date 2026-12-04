---
doc_id: TRB-SENSOR-001
title: Sensor Fault Triage
category: troubleshooting
tags: sensor fault, instrumentation, false alarm, anomaly, spike, step change, isolation forest, single sensor, calibration, wiring
---

## When to use this procedure

Use this procedure when the anomaly detector flags a cycle but predicted RUL is
still high, when only one sensor channel deviates from baseline, or when a
reading jumps in a single step rather than drifting.

## Signs of an instrumentation fault

- One channel deviates strongly while physically related channels do not move.
  For example, Ps30 (s_11) jumps but T30 (s_3) and phi (s_12) stay flat.
- A value outside the physically possible range, or a flat line where the
  channel normally varies.
- A spike that disappears in the next cycle.
- Repeated anomaly flags at a fixed interval, which can point to data
  acquisition or timing problems.

## Signs of real degradation

- Several related channels move together in their expected directions
  (see REF-SENSOR-001).
- The drift is gradual and keeps going over many cycles.
- Predicted RUL falls steadily at the same time.

## Triage steps

1. Look at the last 30 cycles of each deviating channel on the dashboard.
2. Check whether related channels confirm the movement.
3. Inspect connectors, harness and the sensor itself for the suspect channel.
4. Compare against a redundant sensor if one is fitted.
5. If a sensor fault is confirmed, raise an instrumentation work order and mark
   the affected cycles in the platform so they are excluded from model review.
6. If no fault is found, treat the alert as real and follow the health status
   response policy (POL-HEALTH-001).
