# EVRP Streamlit App

Electric Vehicle Routing Problem solver using:
- OR-Tools (Tabu Search)
- Genetic Algorithm
- OSRM distance & time matrices
- Load-dependent EV energy model

## Run locally
```bash
pip install -r requirements.txt
streamlit run App.py
```

## API secrets
The app reads these values from `.streamlit/secrets.toml` first, then from environment variables:
- `OPENCAGE_API_KEY`
- `OPENAI_NORMALIZER_KEY`

Setup:
```bash
mkdir -p .streamlit
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Then edit `.streamlit/secrets.toml` locally and add your real keys. Do not commit that file.
