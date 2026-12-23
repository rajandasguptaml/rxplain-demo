# Rxplain (demo build)

A research demo that suggests drug classes (ATC level 3) for a hospital admission and shows the reasons behind each
suggestion. **Suggestions only, not for real patients.**

The model in this Space was fitted on the **MIMIC-IV Clinical Database Demo v2.2** (100 patients, open access), so it
has seen very little data and its suggestions are illustrative only. Results on the full credentialed data differ.
No data is sent to an external service, and nothing typed into the form is stored or logged.

This Space runs with `ACCOUNTS=off` and `OLLAMA=off` (set in the `Dockerfile`): there is no sign-in and no account
file, and the optional "rephrase reasons" switch, which needs a local Ollama model, is hidden. Run the app on your own
computer to use either.

## What is in this Space and under which licence

| Part | Licence |
|---|---|
| `code/` | MIT (see `LICENSE`) |
| `data/processed/demo/` (model arrays, code lists, example visits) | Derived from the MIMIC-IV Clinical Database Demo v2.2, Open Database License v1.0 |
| `data/processed/demo/live_model.npz`, array `ddi` | Drug-drug interaction pairs from TWOSIDES as preprocessed by SafeDrug (https://github.com/ycq091044/SafeDrug) |
| `resources/brand/` (Rxplain logos) | Project artwork [author to choose a licence before the Space goes public] |
| `resources/who_eml/` | CC BY-NC-SA 3.0 IGO, adapted from the WHO Model List of Essential Medicines (see `resources/who_eml/README.md`; not endorsed by WHO) |

MIMIC-IV demo citation: Johnson A, Bulgarelli L, Pollard T, Horng S, Celi LA, Mark R. MIMIC-IV Clinical Database Demo
(version 2.2). PhysioNet. https://physionet.org/content/mimic-iv-demo/2.2/

## Hosting on Streamlit Community Cloud

Main file: `streamlit_app.py`. Python 3.12. The app opens behind a password: set `APP_PASSWORD` in the app secrets (without it a default password applies).
