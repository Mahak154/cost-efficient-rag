from rag.config import Settings
from rag.llm import OLLAMA_DEFAULT_BASE_URL, llm_client


def test_ollama_uses_local_compatible_endpoint_without_secret():
    client = llm_client(Settings(llm_provider="ollama"))
    assert client is not None
    assert str(client.base_url) == OLLAMA_DEFAULT_BASE_URL


def test_none_provider_disables_generation():
    assert llm_client(Settings(llm_provider="none")) is None
