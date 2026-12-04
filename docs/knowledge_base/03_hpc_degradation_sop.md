---
doc_id: SOP-HPC-001
title: High-Pressure Compressor Degradation Response
category: procedure
tags: hpc, compressor, degradation, efficiency, s_3, s_4, s_7, s_11, s_12, s_20, s_21, t30, ps30, p30, phi, fouling, erosion
---

## When to use this procedure

Use this procedure when the monitoring platform shows Warning or Critical health
and the drifting sensors point to the high-pressure compressor (HPC): T30 (s_3)
and Ps30 (s_11) rising, P30 (s_7) and phi (s_12) falling, often with T50 (s_4)
rising and the coolant bleeds (s_20, s_21) falling. HPC degradation is the only
fault mode in the FD001 scenario.

## Likely causes

- **Fouling:** deposits on blades reduce airflow and efficiency. Usually
  recoverable with a compressor wash (SOP-WASH-001).
- **Erosion:** blade tips and leading edges wear, increasing clearances.
  Not recoverable by washing; needs repair or module replacement.
- **Foreign object damage:** sudden step change rather than slow drift. Check
  for a step in several channels at the same cycle.

## Inspection steps

1. Confirm the trend: at least three HPC-related channels drifting in their
   expected direction over the last 20 or more cycles.
2. Rule out instrumentation faults using TRB-SENSOR-001.
3. Check maintenance records for the date of the last compressor wash.
4. If the last wash was more than the site's wash interval ago, perform a wash
   (SOP-WASH-001) and compare the next 10 cycles against the pre-wash trend.
5. If the trend does not recover after washing, or the status is Critical,
   perform a borescope inspection of the HPC stages (SOP-BORE-001).

## Decision after inspection

- **Fouling only, trend recovered after wash:** return to service, keep daily
  review for 20 cycles.
- **Light erosion within limits:** return to service, shorten the inspection
  interval, and plan HPC module work at the next shop visit.
- **Erosion or damage beyond limits:** plan engine removal. Use the predicted
  RUL to choose the latest safe removal window, keeping a safety margin.

## Parts and resources

- Borescope kit and qualified inspector.
- Compressor wash rig and approved cleaning solution.
- For removal: engine stand, transport fixture, and replacement engine or
  module, booked at least 30 cycles ahead when predicted RUL allows.
