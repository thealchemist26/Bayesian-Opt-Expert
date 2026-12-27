# Bayesian-Opt-Expert v1.1

A Streamlit app that suggests which experiment to run next. You define the parameters and enter each result, and it uses Bayesian optimisation to look for the settings with the highest outcome.

## What's new in v1.1

- **Better suggestions.** In v1.0 the model did not account for parameters with different units, and with few runs its suggestions were close to random. In a simulated test with two parameters (25 trials of 12 suggested runs), v1.1 reached at least 99% of the best possible result every time. v1.0 got within 5% of the best in 3 of 25 trials.
- **Suggestions stay within your limits.** They start at the minimum and follow your step size. v1.0 could go outside the range.
- Saved sessions with text parameters, such as solvent names, can now be restored.
- The surface plot no longer fails when there is only one parameter.
- The app file is now `app.py`, so the GitHub Codespaces setup can start it.

## Version history

| Version | File | Changes |
| --- | --- | --- |
| v1.1 | `app.py` | Changes listed above |
| v1.0 | [`older_versions/app_v1.0.py`](older_versions/app_v1.0.py) | First version (was `Source code.py`) |

## Getting started

```bash
pip install -r requirements.txt
streamlit run app.py
```

1. Add each parameter in the sidebar, as a numerical range with a step or as a list of options.
2. Enter the results of at least three experiments.
3. Click **Suggest Next Run**, carry out the experiment, and log the outcome.
4. Save the results to CSV. You can restore them later from the sidebar.

## Good to know

- The app looks for the highest outcome. To minimise something, enter it as a negative number.
- A restored session takes each range from the values in the file and sets the step to 1. Check both before asking for a suggestion.
- Data stays in the browser session, so save it before closing the page.

## License

MIT. See [LICENSE](LICENSE).
