"""
Configuração centralizada do pipeline de localização.

Analogia: isto é o "painel de controle" do pipeline. Em vez de cada
função ir direto na "gaveta" (os.environ) pegar o que precisa, existe
um lugar só (`Config`) que lê o arquivo `.env` uma vez e expõe tudo já
organizado e validado. O resto do código só faz `from config import config`
e usa `config.llm_provider`, `config.anthropic_api_key`, etc.

Uso:
    1. Copie .env.example para .env
    2. Preencha os valores reais no .env (essa cópia NÃO vai pro git)
    3. O resto do código importa `config` deste módulo e pronto
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Carrega o .env pro ambiente do processo. Se o arquivo não existir,
# não quebra nada — só usa o que já estiver em os.environ (ex: variáveis
# exportadas manualmente no shell, ou definidas no CI).
load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _default_model_for(provider: str) -> str:
    return {
        "anthropic": "claude-sonnet-4-6",
        "gemini": "gemini-2.5-flash",
    }.get(provider, "claude-sonnet-4-6")


@dataclass(frozen=True)
class Config:
    # --- Provedor de LLM ---
    llm_provider: str          # "anthropic" | "gemini"
    llm_model: str
    anthropic_api_key: str | None
    gemini_api_key: str | None

    # --- Caminhos de arquivo ---
    strings_input_path: str
    strings_output_path: str
    glossary_output_path: str
    wiki_dump_path: str

    # --- Comportamento do pipeline ---
    target_lang: str
    max_context_docs: int
    dry_run: bool               # roda sem chamar a API, só pra testar o parsing
    batch_size: int             # quantas strings vão juntas em cada chamada à LLM

    # --- Resiliência: rate limiting e retry ---
    requests_per_minute: int    # limite proativo de chamadas/min (free tier Gemini = 15)
    max_retries: int            # tentativas extras após um erro de rate limit/transiente
    retry_base_delay: float     # segundos, usado no backoff exponencial quando a API não informa um tempo

    def validate(self) -> None:
        """Confere que a config faz sentido antes de rodar o pipeline inteiro."""
        if self.llm_provider not in ("anthropic", "gemini"):
            raise ValueError(
                f"LLM_PROVIDER inválido: {self.llm_provider!r} (use 'anthropic' ou 'gemini')"
            )
        if self.llm_provider == "anthropic" and not self.anthropic_api_key and not self.dry_run:
            raise ValueError("ANTHROPIC_API_KEY não configurada no .env (necessária para provider=anthropic)")
        if self.llm_provider == "gemini" and not self.gemini_api_key and not self.dry_run:
            raise ValueError("GEMINI_API_KEY não configurada no .env (necessária para provider=gemini)")


def load_config() -> Config:
    provider = os.environ.get("LLM_PROVIDER", "anthropic")

    return Config(
        llm_provider=provider,
        llm_model=os.environ.get("LLM_MODEL", _default_model_for(provider)),
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY"),
        gemini_api_key=os.environ.get("GEMINI_API_KEY"),
        strings_input_path=os.environ.get("STRINGS_INPUT_PATH", "strings.json"),
        strings_output_path=os.environ.get("STRINGS_OUTPUT_PATH", "strings_pt-BR.json"),
        glossary_output_path=os.environ.get("GLOSSARY_OUTPUT_PATH", "glossary.json"),
        wiki_dump_path=os.environ.get("WIKI_DUMP_PATH", "wiki_dump.xml"),
        target_lang=os.environ.get("TARGET_LANG", "pt-BR"),
        max_context_docs=int(os.environ.get("MAX_CONTEXT_DOCS", "2")),
        dry_run=_get_bool("DRY_RUN", False),
        batch_size=int(os.environ.get("BATCH_SIZE", "10")),
        requests_per_minute=int(os.environ.get("REQUESTS_PER_MINUTE", "15")),
        max_retries=int(os.environ.get("MAX_RETRIES", "5")),
        retry_base_delay=float(os.environ.get("RETRY_BASE_DELAY", "2")),
    )


# Instância única, criada na importação do módulo — é essa que o resto
# do código deve importar (`from config import config`).
config = load_config()
config.validate()
