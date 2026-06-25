import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv, set_key


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


class MissingOpenAIKeyError(RuntimeError):
    """Raised when no local OpenAI API key has been configured."""


def load_local_env() -> None:
    load_dotenv(dotenv_path=ENV_PATH)


def get_openai_api_key() -> Optional[str]:
    load_local_env()
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key and api_key.strip():
        return api_key.strip()
    return None


def get_openai_model() -> str:
    load_local_env()
    model = os.getenv("OPENAI_MODEL")
    if model and model.strip():
        return model.strip()
    return DEFAULT_OPENAI_MODEL


def has_openai_api_key() -> bool:
    return get_openai_api_key() is not None


def save_openai_settings(api_key: str, model: str = DEFAULT_OPENAI_MODEL) -> None:
    cleaned_key = (api_key or "").strip()
    cleaned_model = model.strip() or DEFAULT_OPENAI_MODEL

    if not cleaned_key:
        raise ValueError("OpenAI API key cannot be empty.")

    if not ENV_PATH.exists():
        ENV_PATH.touch()

    set_key(str(ENV_PATH), "OPENAI_API_KEY", cleaned_key)

    load_local_env()
    if not os.getenv("OPENAI_MODEL"):
        set_key(str(ENV_PATH), "OPENAI_MODEL", cleaned_model)

    os.environ["OPENAI_API_KEY"] = cleaned_key
    os.environ.setdefault("OPENAI_MODEL", cleaned_model)


def require_openai_api_key() -> str:
    api_key = get_openai_api_key()

    if not api_key:
        raise MissingOpenAIKeyError(
            "OPENAI_API_KEY was not found. Run `streamlit run app.py` and enter "
            "your API key in the local setup form, or create a project-root "
            "`.env` file with OPENAI_API_KEY."
        )

    return api_key
