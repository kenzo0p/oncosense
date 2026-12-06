"""Serving trained runs to the API (``api/``) and the Streamlit app (``app/``).

* ``tabular``: the Stage 1 clinical and Stage 3 fusion models (API process; no torch)
* ``ct_service`` + ``ct_worker``: the Stage 2 CT model in a separate worker process
  (torch), so torch and xgboost never share a process (see CLAUDE.md)
* ``registry``: which runs to serve, and whether they fit together
* ``client``: HTTP client used by the Streamlit app

Nothing is imported here, so importing one part never loads another's heavy libraries.
Research prototype. Not a medical device; not for clinical use.
"""
