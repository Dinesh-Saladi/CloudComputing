"""Behavioral Risk Scoring Engine package for BACADAS.

Implements the four-stage risk pipeline described in Section IV of the
BACADAS IEEE paper:
  Stage 1 — Feature engineering (Eq. 1-3)
  Stage 2 — Weighted linear scoring (Eq. 4)
  Stage 3 — Isolation Forest anomaly overlay (Eq. 5)
  Stage 4 — Composite score fusion (Eq. 6)
"""
