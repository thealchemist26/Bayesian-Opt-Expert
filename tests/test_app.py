"""Run with `python -m pytest tests`."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PLOTS = ["Convergence", "Experimental Path", "Surface (2D/3D)", "Parameter Importance"]
FLOW = {"type": "Numerical", "min": 0.5, "max": 2.0, "unit": "mL/min", "step": 0.1}
TEMPERATURE = {"type": "Numerical", "min": 12.0, "max": 28.0, "unit": "C", "step": 10.0}
SOLVENT = {"type": "Categorical", "options": ["ACN", "MeOH"], "unit": ""}


def run(config, experiments):
    np.random.seed(0)
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["vars_config"] = config
    app.session_state["experiments"] = pd.DataFrame(experiments)
    app.run()
    assert not app.exception
    return app


def suggest(app):
    next(button for button in app.button if "Suggest" in button.label).click().run()
    assert not app.exception
    return app.session_state["current_suggestion"]


def test_suggestions_stay_within_limits_and_steps():
    app = run({"temperature": TEMPERATURE, "solvent": SOLVENT},
              {"temperature": [12.0, 22.0, 12.0], "solvent": ["ACN", "MeOH", "MeOH"], "Target": [1.0, 5.0, 3.0]})
    suggestion = suggest(app)
    assert suggestion["temperature"] in (12.0, 22.0)
    assert suggestion["solvent"] in SOLVENT["options"]


def test_finds_an_optimum_with_very_different_units():
    config = {"flow": FLOW, "voltage": {"type": "Numerical", "min": 1000.0, "max": 5000.0, "unit": "V", "step": 100.0}}

    def signal(flow, voltage):
        return 100 * np.exp(-((flow - 1.2) / 0.4) ** 2 - ((voltage - 3600) / 900) ** 2)

    data = pd.DataFrame({"flow": [0.5, 2.0, 1.0], "voltage": [1000.0, 5000.0, 2500.0]})
    data["Target"] = signal(data["flow"], data["voltage"])
    app = run(config, data)
    for _ in range(12):
        point = suggest(app)
        point["Target"] = signal(point["flow"], point["voltage"])
        app.session_state["experiments"] = pd.concat([app.session_state["experiments"], pd.DataFrame([point])], ignore_index=True)
        app.session_state["current_suggestion"] = None
        app.run()
    assert app.session_state["experiments"]["Target"].max() > 95


@pytest.mark.parametrize("config", [{"flow": FLOW}, {"flow": FLOW, "solvent": SOLVENT}])
def test_all_plots_open(config):
    data = {"flow": [0.5, 1.0, 2.0], "solvent": ["ACN", "MeOH", "ACN"], "Target": [1.0, 5.0, 3.0]}
    app = run(config, {name: data[name] for name in [*config, "Target"]})
    app.multiselect[0].set_value(PLOTS).run()
    assert not app.exception
