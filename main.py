"""
Pipeline de localização de textos de jogo usando contexto de uma Wiki (dump MediaWiki XML)
+ tradução via LLM (Claude ou Gemini, configurável), mantendo consistência terminológica
via glossário incremental.

Dependências:
    pip install mwxml mwparserfromhell anthropic google-genai python-dotenv

    (você só precisa da lib do provedor que for de fato usar: `anthropic` para Claude,
    `google-genai` para Gemini — mas não custa instalar as duas)

Configuração:
    Toda a configuração (provider de LLM, API keys, caminhos de arquivo) fica no
    arquivo `.env` — veja `.env.example` para o template e `config.py` para os
    valores aceitos e seus defaults.

Estrutura esperada:
    strings.json        -> JSON aninhado com o formato exportado do jogo
    wiki_dump.xml        -> export do Miraheze (Special:Export)
"""

import json
import os
import hashlib
import random
import re
import time
from collections import deque
from dataclasses import dataclass, field

import mwparserfromhell
import mwxml

from config import config

# ----------------------------------------------------------------------
# 1. Parsear o dump da wiki em documentos de contexto "limpos"
# ----------------------------------------------------------------------

@dataclass
class WikiDoc:
    title: str
    text: str          # texto corrido, sem markup
    infobox: dict = field(default_factory=dict)


def parse_wiki_dump(xml_path: str) -> dict[str, WikiDoc]:
    docs: dict[str, WikiDoc] = {}

    with open(xml_path, "rb") as f:
        dump = mwxml.Dump.from_file(f)

        for page in dump:
            # pega só a revisão mais recente de cada página
            latest_revision = None
            for revision in page:
                latest_revision = revision
            if latest_revision is None or not latest_revision.text:
                continue

            wikicode = mwparserfromhell.parse(latest_revision.text)

            # extrai infobox (se existir) como dict de campos
            infobox = {}
            for template in wikicode.filter_templates():
                if "infobox" in template.name.lower():
                    for param in template.params:
                        key = str(param.name).strip()
                        value = str(param.value).strip()
                        infobox[key] = value

            # texto limpo, sem templates/tabelas/refs, pra não poluir o contexto
            clean_text = wikicode.strip_code(normalize=True, collapse=True)
            clean_text = re.sub(r"\n{3,}", "\n\n", clean_text).strip()

            docs[page.title] = WikiDoc(
                title=page.title,
                text=clean_text[:2000],  # corta descrições muito longas
                infobox=infobox,
            )

    return docs


# ----------------------------------------------------------------------
# 2. Retrieval simples: acha páginas da wiki relevantes pra uma string
# ----------------------------------------------------------------------

def find_relevant_docs(key: str, value: str, docs: dict[str, WikiDoc], max_docs: int = None) -> list[WikiDoc]:
    """
    Estratégia simples baseada em nome: casa palavras da chave/valor com
    títulos de páginas. Funciona bem quando os nomes dos itens no arquivo
    de strings batem com os títulos da wiki (ex: "beans" -> página "Beans").

    Se isso não for suficiente pro seu caso (nomes muito diferentes),
    troque por embeddings com sentence-transformers.
    """
    max_docs = config.max_context_docs if max_docs is None else max_docs
    haystack = f"{key} {value}".lower()
    matches = []

    for title, doc in docs.items():
        if title.lower() in haystack:
            matches.append(doc)

    return matches[:max_docs]


# ----------------------------------------------------------------------
# 2.5. Percurso do JSON aninhado (a árvore de traduções real do jogo)
# ----------------------------------------------------------------------
#
# Analogia: pense nisso como um `find . -type f` numa árvore de pastas.
# - Cada dict aninhado ({}) é uma "pasta".
# - Cada string folha é um "arquivo" que queremos abrir e traduzir.
# - `path` é o caminho completo até aquele arquivo (ex: "Main-Menu.Old.CREDITS"),
#   usado só pra rastrear onde estamos e aplicar heurísticas por seção.

# Seções cujo NOME de pasta indica "isto é lista de nomes/cargos reais,
# não precisa traduzir" (créditos, estúdios, etc). Ajuste conforme o jogo.
SKIP_SECTION_HINTS = ("samplen", "sampler", "credit", "publishing")


def looks_like_proper_noun_or_code(value: str) -> bool:
    """
    Heurística barata pra não gastar chamada de API à toa em coisas que
    claramente não precisam de tradução: tudo maiúsculo curto (UI, QA),
    ou strings que são idênticas à chave (geralmente placeholders técnicos).
    """
    stripped = value.strip()
    if not stripped:
        return True
    if stripped.isupper() and len(stripped) <= 3:
        return True
    return False


def walk_and_collect_leaves(node, path: tuple = ()) -> list[tuple[tuple, str]]:
    """
    Percorre a árvore recursivamente e retorna [(path, valor_string), ...].

    `path` é uma TUPLA de chaves (ex: ("Main-Menu", "Old", "CREDITS")), não uma
    string com "." — porque as próprias chaves do seu JSON podem conter pontos
    de verdade (frases inteiras usadas como chave), e juntar/separar por "."
    ficaria ambíguo. Uma tupla nunca precisa ser "desfeita" por split, então
    não existe essa ambiguidade.
    """
    leaves = []

    if isinstance(node, dict):
        for key, child in node.items():
            child_path = path + (key,)
            leaves.extend(walk_and_collect_leaves(child, child_path))
    elif isinstance(node, str):
        leaves.append((path, node))
    # (se aparecer lista/número no seu JSON real, adicione um `elif` aqui)

    return leaves


def set_value_at_path(root: dict, path: tuple, value: str) -> None:
    """Escreve `value` de volta na árvore, no mesmo caminho onde a folha original estava."""
    node = root
    for part in path[:-1]:
        node = node[part]
    node[path[-1]] = value


def path_to_display_string(path: tuple, max_len: int = 80) -> str:
    """Só para logging/prints — nunca é usado pra navegar a árvore de volta."""
    joined = " > ".join(str(part) for part in path)
    if len(joined) > max_len:
        joined = joined[:max_len - 1] + "…"
    return joined


def should_skip_translation(path: tuple, value: str) -> bool:
    lower_path = " ".join(str(part) for part in path).lower()
    if any(hint in lower_path for hint in SKIP_SECTION_HINTS):
        return True
    return looks_like_proper_noun_or_code(value)


# ----------------------------------------------------------------------
# 3. Tradução via LLM (Claude ou Gemini), com glossário incremental
# ----------------------------------------------------------------------
#
# Analogia: isto é um "adaptador de tomada". O resto do código (prompt,
# glossário, parsing do JSON de resposta) é a "tomada universal" — não
# importa qual provedor está plugado nela. Só `call_llm()` sabe a
# diferença entre falar com a Anthropic ou com o Google.

# Configuração: agora vem do objeto `config` (lido do .env), não mais
# espalhada em os.environ.get() pelo código.
LLM_PROVIDER = config.llm_provider
LLM_MODEL = config.llm_model

# Os clients são criados sob demanda (lazy), assim você só precisa ter a
# lib/API key do provedor que realmente for usar instalada/configurada.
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


def _call_llm_once(prompt: str, provider: str, model: str) -> str:
    """A chamada 'crua': fala com o provedor uma única vez, sem retry nenhum."""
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
            config={"response_mime_type":"application/json","response_json_schema":{"type":"object","properties":{"translations":{"type":"array","items":{"type":"object","properties":{"index":{"type":"integer"},"translation":{"type":"string"}},"required":["index","translation"]}},"new_glossary_terms":{"type":"object","additionalProperties":{"type":"string"}}},"required":["translations","new_glossary_terms"]}},  # força saída JSON
        )
        return response.text

    else:
        raise ValueError(f"Provider desconhecido: {provider!r} (use 'anthropic' ou 'gemini')")


# ----------------------------------------------------------------------
# 3.1 Resiliência: rate limiter proativo + retry com backoff
# ----------------------------------------------------------------------
#
# Analogia 1 (RateLimiter): é um segurança na porta de uma balada com
# capacidade de "N pessoas por minuto". Antes de deixar você chamar a API,
# ele olha quantas chamadas já saíram no último minuto; se já bateu o
# limite, ele te segura na porta pelo tempo exato que falta, em vez de
# deixar você entrar e levar um "RESOURCE_EXHAUSTED" na cara.
#
# Analogia 2 (retry com backoff): se mesmo assim vier um 429, é como ligar
# pra uma central e ouvirem "estamos ocupados, tente novamente em 46s" —
# em vez de desligar e discar de novo na hora (o que só pioraria a fila),
# a gente anota os 46s, espera exatamente isso, e tenta de novo. Se não
# houver esse tempo informado, usamos backoff exponencial (2s, 4s, 8s...)
# como fallback.

class RateLimiter:
    """Janela deslizante de 60s limitando a N chamadas por minuto."""

    def __init__(self, requests_per_minute: int):
        self.requests_per_minute = requests_per_minute
        self._call_timestamps: deque[float] = deque()

    def wait_if_needed(self) -> None:
        now = time.monotonic()

        # descarta timestamps de chamadas que já "saíram" da janela de 60s
        while self._call_timestamps and now - self._call_timestamps[0] > 60:
            self._call_timestamps.popleft()

        if len(self._call_timestamps) >= self.requests_per_minute:
            oldest = self._call_timestamps[0]
            sleep_for = 60 - (now - oldest) + 0.1  # + margem de segurança
            if sleep_for > 0:
                print(f"[rate limiter] {self.requests_per_minute} req/min atingido, aguardando {sleep_for:.1f}s...")
                time.sleep(sleep_for)

        self._call_timestamps.append(time.monotonic())


_rate_limiter = RateLimiter(config.requests_per_minute)


def _extract_retry_delay_seconds(error: Exception) -> float | None:
    """
    Tenta extrair o tempo de espera que a própria API sugeriu (campo
    `retryDelay` no erro do Gemini, ex: "46.9s"). Se não achar, retorna None
    e quem chamou cai no backoff exponencial.
    """
    match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", str(error))
    return float(match.group(1)) if match else None


def _is_retryable_error(error: Exception) -> bool:
    """Reconhece erros de rate limit / transientes dos dois provedores, sem
    exigir que a lib do provedor esteja instalada (import fica dentro da função)."""
    message = str(error)

    # Gemini: google.genai.errors.ClientError com código 429
    try:
        from google.genai import errors as genai_errors
        if isinstance(error, genai_errors.ClientError):
            return "RESOURCE_EXHAUSTED" in message or "429" in message
    except ImportError:
        pass

    # Anthropic: anthropic.RateLimitError (429) ou APIStatusError transiente (5xx)
    try:
        import anthropic
        if isinstance(error, anthropic.RateLimitError):
            return True
        if isinstance(error, anthropic.APIStatusError) and error.status_code in (429, 500, 502, 503, 529):
            return True
    except ImportError:
        pass

    # fallback textual, caso a lib mude a hierarquia de exceptions no futuro
    return "429" in message or "RESOURCE_EXHAUSTED" in message or "rate limit" in message.lower()


def call_llm(prompt: str, provider: str = None, model: str = None) -> str:
    """
    Wrapper público: aplica rate limiting proativo + retry com backoff em
    cima de `_call_llm_once`. É essa função que o resto do pipeline usa.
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
                # backoff exponencial com jitter: 2s, 4s, 8s... + até 1s aleatório
                delay = config.retry_base_delay * (2 ** attempt) + random.uniform(0, 1)

            print(
                f"[retry {attempt + 1}/{config.max_retries}] {provider}/{model} "
                f"rate-limited, aguardando {delay:.1f}s antes de tentar de novo..."
            )
            time.sleep(delay)

    # nunca deveria chegar aqui, mas por segurança:
    raise last_error


def build_batch_prompt(
    items: list[tuple[str, str]],
    context_docs: list[WikiDoc],
    glossary: dict[str, str],
    target_lang: str,
) -> str:
    context_block = "\n\n".join(
        f"### {d.title}\n{d.text}" for d in context_docs
    ) or "(sem contexto adicional da wiki para estes itens)"

    glossary_block = "\n".join(f"- {k} -> {v}" for k, v in glossary.items()) or "(vazio ainda)"

    # Cada item leva um índice numérico — é por ele que casamos a resposta
    # de volta com o item certo, já que duas chaves diferentes podem ter
    # o mesmo texto (ex: "PLAY" aparecendo em duas telas).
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
- Preserve EXATAMENTE quaisquer placeholders (%s, {{0}}, [[links]], tags de cor, \\n)
- Mantenha nomes próprios de itens/lugares como estão, a menos que o contexto indique
  um nome localizado oficial
- Não traduza nomes de pessoas, estúdios ou empresas

Responda APENAS com um JSON no formato (sem markdown, sem texto fora do JSON):
{{
  "translations": [
    {{"index": 0, "translation": "..."}},
    {{"index": 1, "translation": "..."}}
  ],
  "new_glossary_terms": {{"termo_en": "termo_traduzido"}}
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
    Traduz uma lista de (chave, texto) numa ÚNICA chamada à LLM, em vez de
    uma chamada por item. Retorna as traduções na mesma ordem de `items`.
    """
    target_lang = config.target_lang if target_lang is None else target_lang
    provider = LLM_PROVIDER if provider is None else provider
    model = LLM_MODEL if model is None else model

    if config.dry_run:
        # não chama API nenhuma — útil pra testar o parsing do JSON/wiki sem gastar créditos
        return [f"[DRY_RUN] {value}" for _, value in items]

    # União do contexto relevante de TODOS os itens do lote, sem repetir
    # a mesma página da wiki duas vezes (isso é o que faz o lote valer a
    # pena: 10 itens que citam "Beans" só levam o texto da página 1 vez).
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
            start=max(0,e.pos-200); end=min(len(raw),e.pos+200)
            print(raw[start:end])
            if _attempt==2:
                raise

    glossary.update(result.get("new_glossary_terms", {}))

    translations_by_index = {t["index"]: t["translation"] for t in result["translations"]}

    missing = [i for i in range(len(items)) if i not in translations_by_index]
    if missing:
        # a LLM não devolveu tudo que pedimos (raro, mas acontece em lotes
        # grandes) — melhor avisar alto do que silenciosamente deixar a
        # string original sem tradução.
        print(f"[aviso] a LLM não retornou tradução para os índices {missing} deste lote")

    return [
        translations_by_index.get(i, items[i][1])  # fallback: mantém o original se faltar
        for i in range(len(items))
    ]



def make_progress_key(path, original):
    digest = hashlib.sha256((repr(path)+" "+original).encode("utf-8")).hexdigest()
    return digest

def load_progress():
    if os.path.exists("translation_progress.json"):
        with open("translation_progress.json","r",encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_progress(output_tree, glossary, progress):
    with open(config.strings_output_path,"w",encoding="utf-8") as f:
        json.dump(output_tree,f,ensure_ascii=False,indent=2)
    with open(config.glossary_output_path,"w",encoding="utf-8") as f:
        json.dump(glossary,f,ensure_ascii=False,indent=2)
    with open("translation_progress.json","w",encoding="utf-8") as f:
        json.dump(progress,f,ensure_ascii=False,indent=2)

def get_value_at_path(root, path):
    node=root
    for p in path[:-1]:
        node=node[p]
    return node[path[-1]]

# ----------------------------------------------------------------------
# 4. Loop principal
# ----------------------------------------------------------------------

def main():
    print(
        f"Usando provider={LLM_PROVIDER!r} model={LLM_MODEL!r} "
        f"batch_size={config.batch_size} dry_run={config.dry_run}"
    )

    with open(config.strings_input_path, encoding="utf-8") as f:
        strings_tree = json.load(f)  # a árvore inteira, aninhada, igual ao seu JSON real

    docs = parse_wiki_dump(config.wiki_dump_path)

    if os.path.exists(config.glossary_output_path):
        with open(config.glossary_output_path, encoding="utf-8") as f:
            glossary = json.load(f)
    else:
        glossary = {}
    progress = load_progress()

    # copia profunda simples via round-trip de JSON: escrevemos as traduções
    # em cima dessa cópia, mantendo a MESMA estrutura de pastas do original.
    if os.path.exists(config.strings_output_path):
        with open(config.strings_output_path, encoding="utf-8") as f:
            output_tree=json.load(f)
    else:
        output_tree = json.loads(json.dumps(strings_tree))

    leaves = walk_and_collect_leaves(strings_tree)
    print(f"{len(leaves)} strings encontradas na árvore.")

    # separa o que precisa ser traduzido do que pode ser pulado, ANTES de
    # montar os lotes — assim um lote nunca desperdiça espaço com nomes
    # próprios/siglas que já sabemos que não vão pra LLM
    translatable=[]
    for path,value in leaves:
        if should_skip_translation(path,value):
            continue
        if make_progress_key(path,value) in progress:
            continue
        translatable.append((path,value))
    for path, value in leaves:
        if should_skip_translation(path, value):
            print(f"[skip] {path_to_display_string(path)}: {value}")

    total_batches = (len(translatable) + config.batch_size - 1) // config.batch_size
    print(f"{len(translatable)} strings a traduzir, em {total_batches} lote(s) de até {config.batch_size}.")

    for batch_start in range(0, len(translatable), config.batch_size):
        batch = translatable[batch_start: batch_start + config.batch_size]
        # usa só o último segmento do caminho (a própria chave) como contexto no prompt
        items = [(path[-1], value) for path, value in batch]

        translations = translate_batch(items, docs, glossary)

        for (path, _), translation in zip(batch, translations):
            set_value_at_path(output_tree, path, translation)
            progress[make_progress_key(path, _)] = True
            print(f"{path_to_display_string(path)}: {translation}")
        save_progress(output_tree, glossary, progress)

    with open(config.strings_output_path, "w", encoding="utf-8") as f:
        json.dump(output_tree, f, ensure_ascii=False, indent=2)

    with open(config.glossary_output_path, "w", encoding="utf-8") as f:
        json.dump(glossary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
