"""
Module de tradução via LLM (Claude ou Gemini).

Responsável apenas por:
  - Carregar contexto da wiki (parse do dump XML)
  - Montar o prompt com glossário + contexto
  - Chamar a API (com rate limiting e retry)
  - Validar e retornar traduções

NÃO gerencia glossário — isso é responsabilidade do GlossaryManager.
NÃO gerencia checkpoint — isso é responsabilidade do CheckpointManager.
"""

import json
import random
import re
import time
from collections import deque
from dataclasses import dataclass, field

import mwparserfromhell
import mwxml

from config import config

# ----------------------------------------------------------------------
# 1. Parse do dump da wiki em documentos de contexto
# ----------------------------------------------------------------------

@dataclass
class WikiDoc:
    title: str
    text: str
    infobox: dict = field(default_factory=dict)


def parse_wiki_dump(xml_path: str) -> dict[str, WikiDoc]:
    docs: dict[str, WikiDoc] = {}

    with open(xml_path, "rb") as f:
        dump = mwxml.Dump.from_file(f)

        for page in dump:
            latest_revision = None
            for revision in page:
                latest_revision = revision
            if latest_revision is None or not latest_revision.text:
                continue

            wikicode = mwparserfromhell.parse(latest_revision.text)

            infobox = {}
            for template in wikicode.filter_templates():
                if "infobox" in template.name.lower():
                    for param in template.params:
                        key = str(param.name).strip()
                        value = str(param.value).strip()
                        infobox[key] = value

            clean_text = wikicode.strip_code(normalize=True, collapse=True)
            clean_text = re.sub(r"\n{3,}", "\n\n", clean_text).strip()

            docs[page.title] = WikiDoc(
                title=page.title,
                text=clean_text[:2000],
                infobox=infobox,
            )

    return docs


def find_relevant_docs(
    key: str, value: str, docs: dict[str, WikiDoc], max_docs: int = None
) -> list[WikiDoc]:
    max_docs = config.max_context_docs if max_docs is None else max_docs
    haystack = f"{key} {value}".lower()
    matches = []

    for title, doc in docs.items():
        if title.lower() in haystack:
            matches.append(doc)

    return matches[:max_docs]


# ----------------------------------------------------------------------
# 2. LLM client management (lazy, provider-agnostic)
# ----------------------------------------------------------------------

LLM_PROVIDER = config.llm_provider
LLM_MODEL = config.llm_model

_anthropic_client = None
_gemini_client = None


def _get_anthropic_client():
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic
        _anthropic_client = anthropic.Anthropic(api_key=config.anthropic_api_key)
    return _anthropic_client


def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        _gemini_client = genai.Client(api_key=config.gemini_api_key)
    return _gemini_client


# Schema Gemini — APENAS traduções, sem new_glossary_terms
_GEMINI_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "translation": {"type": "string"},
                },
                "required": ["index", "translation"],
            },
        },
    },
    "required": ["translations"],
}


def _call_llm_once(prompt: str, provider: str, model: str) -> str:
    """Chamada 'crua': fala com o provedor uma única vez, sem retry."""
    if provider == "anthropic":
        response = _get_anthropic_client().messages.create(
            model=model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    elif provider == "gemini":
        response = _get_gemini_client().models.generate_content(
            model=model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_json_schema": _GEMINI_RESPONSE_SCHEMA,
            },
        )
        return response.text

    else:
        raise ValueError(
            f"Provider desconhecido: {provider!r} (use 'anthropic' ou 'gemini')"
        )


# ----------------------------------------------------------------------
# 3. Rate limiter proativo + retry com backoff
# ----------------------------------------------------------------------

class RateLimiter:
    """Janela deslizante de 60s limitando a N chamadas por minuto."""

    def __init__(self, requests_per_minute: int):
        self.requests_per_minute = requests_per_minute
        self._call_timestamps: deque[float] = deque()

    def wait_if_needed(self) -> None:
        now = time.monotonic()

        while self._call_timestamps and now - self._call_timestamps[0] > 60:
            self._call_timestamps.popleft()

        if len(self._call_timestamps) >= self.requests_per_minute:
            oldest = self._call_timestamps[0]
            sleep_for = 60 - (now - oldest) + 0.1
            if sleep_for > 0:
                print(
                    f"[rate limiter] {self.requests_per_minute} req/min atingido, "
                    f"aguardando {sleep_for:.1f}s..."
                )
                time.sleep(sleep_for)

        self._call_timestamps.append(time.monotonic())


_rate_limiter = RateLimiter(config.requests_per_minute)


def _extract_retry_delay_seconds(error: Exception) -> float | None:
    match = re.search(
        r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", str(error)
    )
    return float(match.group(1)) if match else None


def _is_retryable_error(error: Exception) -> bool:
    message = str(error)

    try:
        from google.genai import errors as genai_errors
        if isinstance(error, genai_errors.ClientError):
            return "RESOURCE_EXHAUSTED" in message or "429" in message
    except ImportError:
        pass

    try:
        import anthropic
        if isinstance(error, anthropic.RateLimitError):
            return True
        if (
            isinstance(error, anthropic.APIStatusError)
            and error.status_code in (429, 500, 502, 503, 529)
        ):
            return True
    except ImportError:
        pass

    return (
        "429" in message
        or "RESOURCE_EXHAUSTED" in message
        or "rate limit" in message.lower()
    )


def call_llm(prompt: str, provider: str = None, model: str = None) -> str:
    """
    Wrapper público: aplica rate limiting proativo + retry com backoff
    em cima de `_call_llm_once`.
    """
    provider = LLM_PROVIDER if provider is None else provider
    model = LLM_MODEL if model is None else model

    last_error: Exception | None = None

    for attempt in range(config.max_retries + 1):
        _rate_limiter.wait_if_needed()

        try:
            return _call_llm_once(prompt, provider, model)
        except Exception as error:
            last_error = error

            if not _is_retryable_error(error) or attempt == config.max_retries:
                raise

            delay = _extract_retry_delay_seconds(error)
            if delay is None:
                delay = config.retry_base_delay * (2 ** attempt) + random.uniform(0, 1)

            print(
                f"[retry {attempt + 1}/{config.max_retries}] {provider}/{model} "
                f"rate-limited, aguardando {delay:.1f}s antes de tentar de novo..."
            )
            time.sleep(delay)

    raise last_error


# ----------------------------------------------------------------------
# 4. Construção do prompt e tradução em lote
# ----------------------------------------------------------------------

def build_batch_prompt(
    items: list[tuple[str, str]],
    context_docs: list[WikiDoc],
    glossary: dict[str, str],
    target_lang: str,
) -> str:
    """
    Monta o prompt para o LLM.

    Diferentemente da versão antiga, o JSON de resposta contém APENAS
    traduções — sem `new_glossary_terms`. O glossário é gerenciado
    separadamente pelo GlossaryManager.
    """
    context_block = "\n\n".join(
        f"### {d.title}\n{d.text}" for d in context_docs
    ) or "(sem contexto adicional da wiki para estes itens)"

    glossary_block = "\n".join(
        f"- {k} -> {v}" for k, v in glossary.items()
    ) or "(vazio ainda)"

    items_block = "\n".join(
        f'{i}. CHAVE: "{key}" | TEXTO ORIGINAL: "{value}"'
        for i, (key, value) in enumerate(items)
    )

    return f"""Você é um tradutor especializado em localização de jogos (inglês -> {target_lang}).

GLOSSÁRIO JÁ ESTABELECIDO (use estes termos se aparecerem, para manter consistência):
{glossary_block}

CONTEXTO DA WIKI DO JOGO (use para entender do que se trata os textos abaixo):
{context_block}

TAREFA:
Traduza CADA um dos itens numerados abaixo, de forma independente. Para cada um:
- Preserve EXATAMENTE quaisquer placeholders (%s, {{0}}, [[links]], tags de cor, \n)
- Nomes de pessoas, estúdios e empresas NÃO devem ser traduzidos
- Marcas registradas e modos de jogo que remetam a marcas (ex: "Iron Knuckle", remete ao nome do jogo) mantêm-se em inglês
- Nomes de lugares, áreas, salas, regiões e ambientes DEVEM ser traduzidos para português
  (ex: "Hanging Gardens" → "Jardins Suspensos", "Crystal Throat" → "Garganta de Cristal",
   "Haunted Pier" → "Cais Assombrado", "Service Shaft" → "Poço de Serviço")
- Termos como [REDACTED] devem ser traduzidos (ex: [REDACTED] → [CENSURADO])

Responda APENAS com um JSON no formato (sem markdown, sem texto fora do JSON):
{{
  "translations": [
    {{"index": 0, "translation": "..."}},
    {{"index": 1, "translation": "..."}}
  ]
}}

Inclua uma entrada em "translations" para CADA índice da lista abaixo, na mesma ordem ou não
(o índice é o que importa, não a posição no array de resposta).

ITENS:
{items_block}
"""


def translate_batch(
    items: list[tuple[str, str]],
    docs: dict[str, WikiDoc],
    glossary: dict[str, str],
    target_lang: str = None,
    provider: str = None,
    model: str = None,
) -> list[str]:
    """
    Traduz uma lista de (chave, texto) numa ÚNICA chamada à LLM.

    Retorna as traduções na mesma ordem de `items`.
    NÃO atualiza o glossário — isso é feito pelo GlossaryManager.
    """
    target_lang = config.target_lang if target_lang is None else target_lang
    provider = LLM_PROVIDER if provider is None else provider
    model = LLM_MODEL if model is None else model

    if config.dry_run:
        return [f"[DRY_RUN] {value}" for _, value in items]

    # Contexto da wiki: união de páginas relevantes para todos os itens
    context_by_title: dict[str, WikiDoc] = {}
    for key, value in items:
        for doc in find_relevant_docs(key, value, docs):
            context_by_title[doc.title] = doc
    context_docs = list(context_by_title.values())

    prompt = build_batch_prompt(items, context_docs, glossary, target_lang)

    for _attempt in range(3):
        raw = call_llm(prompt, provider=provider, model=model)
        raw = raw.strip().removeprefix("```json").removesuffix("```").strip()
        try:
            result = json.loads(raw)
            break
        except json.JSONDecodeError as e:
            print(f"[invalid json] {e}")
            start = max(0, e.pos - 200)
            end = min(len(raw), e.pos + 200)
            print(raw[start:end])
            if _attempt == 2:
                raise

    # NÃO extraímos mais new_glossary_terms da resposta

    translations_by_index = {
        t["index"]: t["translation"] for t in result["translations"]
    }

    missing = [i for i in range(len(items)) if i not in translations_by_index]
    if missing:
        print(
            f"[aviso] a LLM não retornou tradução para os índices "
            f"{missing} deste lote"
        )

    return [
        translations_by_index.get(i, items[i][1])  # fallback: original
        for i in range(len(items))
    ]
