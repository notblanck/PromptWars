# Working on Floodr

- Read `PLAN.md` for the implementation scope. Run the tests and a local demo before reporting completion.
- Use Python 3.11, typed interfaces and focused pytest tests. Update the pins in `requirements.txt` and `pyproject.toml` when changing dependencies.
- Keep the local demo independent of network access, API keys and model downloads.
- Preserve input provenance across pipeline stages. Label generated files, metadata and documentation as synthetic.
- Use the documented telemetry units and camera conventions. Reject missing measurements or ask for the source data when a conversion needs external context.
