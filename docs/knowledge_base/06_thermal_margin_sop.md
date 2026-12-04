---
doc_id: SOP-THERM-001
title: Turbine Temperature and Exhaust Margin Monitoring
category: procedure
tags: t50, s_4, egt, exhaust gas temperature, thermal margin, lpt, hpt, overtemperature, s_2, s_3
---

## When to use this procedure

Use this procedure when the LPT outlet temperature T50 (s_4) is rising faster
than the other channels or is well above its healthy baseline. T50 tracks the
engine's remaining temperature margin: as the core loses efficiency, it must run
hotter to make the same thrust.

## Checks

1. Compare the current 10-cycle mean of s_4 with the engine's healthy baseline.
   A rise of more than two standard deviations is significant.
2. Check whether T24 (s_2) and T30 (s_3) are also rising. If all three rise
   together, the cause is likely compressor degradation (SOP-HPC-001).
3. If T50 rises while s_2 and s_3 stay flat, suspect a hot-section issue
   (turbine blade or coating damage) and prioritise HPT/LPT stages in the
   borescope inspection (SOP-BORE-001).
4. Check the thermocouple harness for loose connections if the rise is a sudden
   step on s_4 alone (TRB-SENSOR-001).

## Actions

- **Warning status:** reduce non-essential high-power operation where the
  operating plan allows, and schedule inspection.
- **Critical status:** follow the Critical response in POL-HEALTH-001; do not
  extend operation without reliability engineer sign-off.
