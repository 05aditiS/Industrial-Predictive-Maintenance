---
doc_id: POL-HEALTH-001
title: Health Status Response Policy
category: policy
tags: health score, healthy, warning, critical, escalation, rul, alert, response time
---

## Purpose

This policy defines what the maintenance team does when the monitoring platform
assigns a health status to an engine. The platform combines predicted remaining
useful life (RUL) and anomaly risk into a 0–100 health score. Healthy is a score
of 70 or more, Warning is 30 to under 70, and Critical is under 30.

## Healthy status (score 70 or above)

- No action beyond routine monitoring.
- Review the engine at the normal weekly trend meeting.
- If an isolated anomaly flag appears while the score stays Healthy, log it and
  follow the sensor fault triage procedure (TRB-SENSOR-001) before assuming
  real degradation.

## Warning status (score 30 to under 70)

- Acknowledge the alert within one shift.
- Pull the last 30 cycles of trend data and check which sensors are drifting
  away from their healthy baseline.
- If HPC-related sensors (s_3, s_4, s_7, s_11, s_12) are drifting together,
  open a planned work order under the HPC degradation procedure (SOP-HPC-001).
- Schedule a borescope inspection (SOP-BORE-001) within the next 20 operating
  cycles or at the next planned stop, whichever comes first.
- Increase review frequency for this engine from weekly to daily.

## Critical status (score under 30)

- Notify the shift supervisor and the reliability engineer immediately.
- Do not extend the engine's operating plan without written sign-off from the
  reliability engineer.
- Plan removal or major maintenance before predicted RUL reaches zero; when the
  predicted RUL is 30 cycles or less, treat removal planning as urgent.
- Confirm the alert is not caused by an instrumentation fault (TRB-SENSOR-001)
  in parallel, but do not wait for that check before notifying.
- Record the decision, the predicted RUL, and the health score in the work order.

## RUL bands used for planning

| Predicted RUL | Planning band | Typical action |
| --- | --- | --- |
| above 125 cycles | Long horizon | Routine monitoring |
| 60 to 125 cycles | Medium horizon | Add to next maintenance window plan |
| 30 to 60 cycles | Short horizon | Book parts, labour and a maintenance slot |
| 30 cycles or less | Imminent | Urgent removal / repair planning |

Predicted RUL comes from a statistical model and carries error (see
GUIDE-MODEL-001). Plan with a safety margin, not to the exact predicted cycle.
