"""LungRisk: lung cancer module of the "Advanced Predictive Modeling for Early Disease
Prediction and Cancer Risk Assessment" project.

Stages:
    1. ``lungrisk.clinical``  clinical / tabular risk model
    2. ``lungrisk.ct``        CT imaging model
    3. ``lungrisk.fusion``    clinical + CT fusion
    4. ``lungrisk.explain``   explainability (SHAP, saliency)

Shared utilities (config, logging, metrics, seeds, splits, run tracking) live in
``lungrisk.common``.

Research prototype. Not a medical device; not for clinical use.
"""

__version__ = "0.1.0"
