---
doc_id: GUIDE-MODEL-001
title: Using Platform Predictions Safely
category: guide
tags: model, prediction, rul, xgboost, isolation forest, health score, uncertainty, limitations, error, trust, confidence
---

## What the platform predicts

- **Predicted RUL** comes from an XGBoost regression model trained on
  run-to-failure engine histories. It estimates how many cycles remain before
  failure.
- **Anomaly score** comes from an Isolation Forest trained on the same
  engines. It measures how unusual the current sensor pattern is.
- **Prediction interval** gives a range around predicted RUL (90% by default).
  It is calibrated on engines held out from training: on unseen engines, about
  9 in 10 true RUL values fall inside it. The range is wide early in life and
  narrows as the engine approaches failure.
- **Health score** blends the two with equal weight. The weighting and the
  125-cycle reference are research choices, not calibrated failure
  probabilities.

## Known limitations

- Predictions for healthy engines early in life are the least accurate. The
  model often under- or over-estimates RUL by tens of cycles when the true RUL
  is high.
- Accuracy improves as the engine approaches failure; errors near the end of
  life are typically a few cycles in validation.
- The model has only seen one operating condition and one fault mode (FD001).
  Engines running in other conditions, or failing in other ways, may not be
  predicted correctly.
- The anomaly detector flags about 5% of normal cycles by design, so isolated
  flags are expected and should be triaged (TRB-SENSOR-001), not acted on
  alone.

## How to use predictions

- Use the trend over several cycles, not a single reading.
- Plan with a margin: treat predicted RUL as a central estimate and schedule
  work well before it reaches zero.
- When a prediction interval is shown, plan against its lower bound. If the
  lower bound is already in the Imminent band (30 cycles or less), treat
  removal planning as urgent even if the central estimate is higher.
- When the prediction disagrees with an inspection finding, the inspection
  finding wins. Record the disagreement so the model can be reviewed.
- Never use the platform as the only basis for a safety-of-flight or
  safety-of-plant decision.
