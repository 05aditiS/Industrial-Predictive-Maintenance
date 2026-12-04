---
doc_id: TRB-SPEED-001
title: Fan and Core Speed Deviations
category: troubleshooting
tags: speed, fan speed, core speed, nf, nc, nrf, nrc, s_8, s_9, s_13, s_14, bypass ratio, s_15, rotor
---

## When to use this procedure

Use this procedure when physical or corrected fan speed (s_8, s_13) or core speed
(s_9, s_14) drift away from the engine's baseline, or when the bypass ratio
(s_15) changes noticeably.

## Interpreting speed changes

- A gradual upward drift in core speed (s_9 / s_14) alongside HPC sensor drift
  means the engine is spinning faster to make up for lost compressor efficiency.
  Treat it as part of HPC degradation (SOP-HPC-001).
- Core speed differs a lot between engines even when healthy. Always compare
  against the same engine's early-life readings.
- A rising bypass ratio (s_15) with rising fan speed suggests more of the work
  is shifting to the fan as the core deteriorates.
- A sudden speed change without matching temperature or pressure changes points
  to a speed probe or signal conditioning fault (TRB-SENSOR-001).

## Actions

1. Check whether temperature and pressure channels confirm the speed trend.
2. If confirmed, follow SOP-HPC-001.
3. If not confirmed, inspect the speed probe, its wiring and the signal
   conditioning unit.
