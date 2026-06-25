# Automated Mechanic Diagnostic Assistant

A local Streamlit application that helps interpret vehicle symptoms and OBD-II codes using a local FAISS retrieval index and OpenAI-generated responses.

## What It Does

The app accepts a plain-English vehicle complaint, optionally with an OBD-II code, then:

1. Interprets the query into diagnostic search terms.
2. Retrieves relevant OBD-II context from the local FAISS index.
3. Generates a practical diagnostic explanation with OpenAI.
4. Shows optional query interpretation and retrieved context in the UI.

## Architecture

- `app.py` provides the Streamlit UI and first-run API key setup.
- `pipelines/config.py` loads and saves local `.env` settings.
- `pipelines/openai_client.py` wraps OpenAI chat completion calls.
- `pipelines/query_interpreter.py` converts user complaints into structured retrieval plans.
- `pipelines/retriever.py` searches the local FAISS index.
- `pipelines/context_builder.py` combines exact-code, related-code, and semantic retrieval.
- `pipelines/llm_answer_engine.py` generates the final user-facing answer.
- `loader/chunker.py` and `loader/embedder.py` can rebuild the retrieval assets.
- `scraper/` contains the source data collection scripts used to reproduce the dataset.
- `loader/data/obd_faiss.index`, `loader/data/chunk_metadata.json`, and `loader/data/obd_chunks.json` provide the local retrieval data.

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the app:

```bash
streamlit run app.py
```

## First-Run API Key Setup

On first run, if no OpenAI API key is configured, the Streamlit UI asks for your key using a masked password field. After submission, the app creates a project-root `.env` file automatically:

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
```

Future runs reuse that local `.env` file automatically. You do not need to manually edit environment variables for normal local use.

## Example Queries

- `my car shakes when idling and loses power`
- `I have P0171 and the car idles rough`
- `my check engine light is on and the car hesitates`
- `car has rough idle and smells like fuel`
- `P0300 engine misfire and loss of power`

## GitHub Safety

The `.env` file is ignored by Git and should never be committed. Use `.env.example` as the safe template for required settings.

Failed scrape outputs, logs, cache folders, temporary files, and report artifacts are ignored so the repository stays focused on the app and reproducible source pipeline.

## Disclaimer

This is a generic OBD-II diagnostic assistant. It is not a confirmed diagnosis and does not replace a qualified mechanic, scan tool diagnosis, vehicle-specific service information, or professional inspection.
