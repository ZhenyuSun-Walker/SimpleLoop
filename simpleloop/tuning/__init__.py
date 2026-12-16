"""Settings chosen for the machine: the cache of what the engine measured here (``cache``: kernel
choices, measured settings), the hardware profile (``hardware``) and the settings search that measures a
model's settings through the engine and keeps them for later engines (``search``, ``trial``, ``workload``,
``tuned``; ``python -m simpleloop.profile``), and round 3's static probe, calibration and tuning profiles
(see ``scripts/measure_settings.py``, ``scripts/autotune.py`` and ``docs/design/autotuning.md``)."""

from simpleloop.tuning import bootstrap

__all__ = ["bootstrap"]
