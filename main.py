"""
Pipeline de localização de textos de jogo usando contexto de uma Wiki (dump MediaWiki XML)
+ tradução via LLM (Claude ou Gemini, configurável), mantendo consistência terminológica
via glossário incremental.

Arquitetura (três módulos independentes):
  - translator.py   → comunicação com o LLM (prompt, chamada, validação)
  - glossary_manager.py → aprendizado determinístico de terminologia
  - checkpoint_manager.py → checkpointing e resumabilidade

Dependências:
    pip install mwxml mwparserfromhell anthropic google-genai python-dotenv

Configuração:
    Toda a configuração (provider de LLM, API keys, caminhos de arquivo) fica no
    arquivo `.env` — veja `.env.example` para o template e `config.py` para os
    valores aceitos e seus defaults.

Estrutura esperada:
    strings.json        -> JSON aninhado com o formato exportado do jogo
    wiki_dump.xml        -> export do Miraheze (Special:Export)
"""

import json

from checkpoint_manager import CheckpointManager
from config import config
from glossary_manager import GlossaryManager
from translator import LLM_MODEL, LLM_PROVIDER, parse_wiki_dump, translate_batch

# ----------------------------------------------------------------------
# 1. Percurso do JSON aninhado (a árvore de traduções real do jogo)
# ----------------------------------------------------------------------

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
# 2. Loop principal
# ----------------------------------------------------------------------

def main():
    print(
        f"Usando provider={LLM_PROVIDER!r} model={LLM_MODEL!r} "
        f"batch_size={config.batch_size} dry_run={config.dry_run}"
    )

    # --- Carga dos dados de entrada ---
    with open(config.strings_input_path, encoding="utf-8") as f:
        strings_tree = json.load(f)

    docs = parse_wiki_dump(config.wiki_dump_path)

    # --- Módulos independentes ---
    glossary_mgr = GlossaryManager()
    glossary_mgr.load()

    checkpoint_mgr = CheckpointManager()
    checkpoint_mgr.load_progress()

    output_tree = checkpoint_mgr.load_output_tree(strings_tree)

    # --- Preparação dos lotes ---
    leaves = walk_and_collect_leaves(strings_tree)
    print(f"{len(leaves)} strings encontradas na árvore.")

    translatable = []
    for path, value in leaves:
        if should_skip_translation(path, value):
            print(f"[skip] {path_to_display_string(path)}: {value}")
            continue
        if checkpoint_mgr.is_translated(path, value):
            print(f"[resumido] {path_to_display_string(path)}: já traduzido")
            continue
        translatable.append((path, value))

    total_batches = (
        len(translatable) + config.batch_size - 1
    ) // config.batch_size
    print(
        f"{len(translatable)} strings a traduzir, "
        f"em {total_batches} lote(s) de até {config.batch_size}."
    )

    # --- Loop de tradução ---
    for batch_start in range(0, len(translatable), config.batch_size):
        batch = translatable[batch_start: batch_start + config.batch_size]
        items = [(path[-1], value) for path, value in batch]

        # 1. Traduzir (LLM devolve APENAS traduções)
        translations = translate_batch(items, docs, glossary_mgr.glossary)
        print()

        # 2. Escrever na árvore de saída + checkpoint + glossário
        batch_pairs: list[tuple[str, str]] = []

        for (path, original), translation in zip(batch, translations):
            set_value_at_path(output_tree, path, translation)
            checkpoint_mgr.mark_translated(path, original)
            batch_pairs.append((original, translation))
            print(f"{path_to_display_string(path)}: {translation}")

        # 3. Extrair e aprender candidatos a glossário (localmente, sem LLM)
        new_terms = glossary_mgr.learn(batch_pairs)
        if new_terms:
            print(
                f"[glossário] {len(new_terms)} novo(s) termo(s) aprendido(s): "
                f"{', '.join(new_terms)}"
            )

        # 4. Checkpoint completo
        glossary_mgr.save()
        checkpoint_mgr.save_checkpoint(output_tree, glossary_mgr.glossary)

        # Mostrar estatísticas atuais do glossário
        print(f"[glossário] {len(glossary_mgr.glossary)} termos confirmados, "
              f"{glossary_mgr.candidate_count} candidatos em observação")

    # --- Salvamento final ---
    glossary_mgr.save()
    checkpoint_mgr.save_checkpoint(output_tree, glossary_mgr.glossary)

    print("\nPipeline concluído!")
    print(f"Traduções salvas em: {config.strings_output_path}")
    print(f"Glossário salvo em: {config.glossary_output_path}")
    print(f"Total de termos no glossário: {len(glossary_mgr.glossary)}")


if __name__ == "__main__":
    main()
