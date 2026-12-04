---
doc_id: REF-SENSOR-001
title: Turbofan Sensor Reference (C-MAPSS channels)
category: reference
tags: sensor, s_2, s_3, s_4, s_7, s_8, s_9, s_11, s_12, s_13, s_14, s_15, s_17, s_20, s_21, t24, t30, t50, p30, ps30, phi, nf, nc, bpr, htbleed, w31, w32
---

## Channel overview

The platform receives 21 sensor channels per operating cycle. In the FD001
scenario (one operating condition), seven channels are effectively constant and
carry no health information: s_1, s_5, s_6, s_10, s_16, s_18 and s_19. The
remaining fourteen channels trend as the engine degrades.

## Temperature channels

- **s_2 – T24, LPC outlet temperature.** Rises slowly with degradation.
- **s_3 – T30, HPC outlet temperature.** Rises as compressor efficiency drops.
- **s_4 – T50, LPT outlet temperature.** Rises with degradation; closely related
  to exhaust gas temperature margin. A persistent rise is one of the clearest
  signs of core deterioration.

## Pressure and flow channels

- **s_7 – P30, HPC outlet total pressure.** Falls as the compressor loses
  efficiency.
- **s_11 – Ps30, HPC outlet static pressure.** Rises with degradation in FD001
  data and is one of the strongest single indicators.
- **s_12 – phi, ratio of fuel flow to Ps30.** Falls with degradation.
- **s_15 – BPR, bypass ratio.** Rises with degradation.
- **s_17 – htBleed, bleed enthalpy.** Rises with degradation; reported as whole
  numbers, so it moves in steps.
- **s_20 – W31, HPT coolant bleed.** Falls with degradation.
- **s_21 – W32, LPT coolant bleed.** Falls with degradation.

## Speed channels

- **s_8 – Nf, physical fan speed.** Rises slightly with degradation.
- **s_9 – Nc, physical core speed.** Trends upward in most engines, but varies
  between engines more than other channels; compare against the engine's own
  early-life baseline rather than the fleet.
- **s_13 – NRf, corrected fan speed.** Rises slightly with degradation.
- **s_14 – NRc, corrected core speed.** Behaves like s_9.

## Reading sensor drift

A single channel moving on its own is more often an instrumentation issue than
real degradation. Real HPC degradation shows up as several channels moving
together in their expected directions: s_3, s_4 and s_11 rising while s_7, s_12,
s_20 and s_21 fall. Use the sensor fault triage procedure (TRB-SENSOR-001) when
only one channel deviates.
