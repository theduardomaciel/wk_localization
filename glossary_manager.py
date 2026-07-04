"""
Gerenciador de Glossário determinístico.

Aprende terminologia localmente comparando textos originais e traduzidos,
com estatísticas de confiança. Diferentemente da abordagem anterior (que
pedia ao LLM para inventar termos), este módulo usa heurísticas simples
para extrair candidatos e só promove ao glossário após observá-los
consistentemente N+ vezes.

Fluxo:
  1. extract_candidates(original, translation) → dict de {termo: tradução}
  2. learn(pairs) → processa um lote, atualiza estatísticas internas
  3. Termos com contagem >= min_occurrences sobem para o glossário oficial
  4. O glossário é persistido em disco e pode ser carregado na próxima execução
"""

import json
import os
import re

from config import config


class GlossaryManager:
    """Aprende e persiste terminologia com confiança estatística."""

    def __init__(self, glossary_path: str = None, min_occurrences: int = 3):
        self.glossary_path = glossary_path or config.glossary_output_path
        self.min_occurrences = min_occurrences

        # Glossário confirmado: termo → tradução
        self.glossary: dict[str, str] = {}

        # Estatísticas de candidatos ainda não promovidos:
        # termo → {"translation": str, "count": int}
        self._stats: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------

    def load(self) -> dict[str, str]:
        """Carrega glossário e estatísticas do disco."""
        if os.path.exists(self.glossary_path):
            with open(self.glossary_path, encoding="utf-8") as f:
                self.glossary = json.load(f)

        stats_path = self._stats_path()
        if os.path.exists(stats_path):
            with open(stats_path, encoding="utf-8") as f:
                self._stats = json.load(f)

        return self.glossary

    def save(self) -> None:
        """Persiste glossário e estatísticas."""
        with open(self.glossary_path, "w", encoding="utf-8") as f:
            json.dump(self.glossary, f, ensure_ascii=False, indent=2)

        with open(self._stats_path(), "w", encoding="utf-8") as f:
            json.dump(self._stats, f, ensure_ascii=False, indent=2)

    def _stats_path(self) -> str:
        return self.glossary_path.replace(".json", "_stats.json")

    # ------------------------------------------------------------------
    # Formatação para o prompt
    # ------------------------------------------------------------------

    def format_for_prompt(self) -> str:
        """
        Retorna o bloco de glossário para inserir no prompt do LLM.

        IMPORTANTE: Exclui mapeamentos identidade (termo == tradução) para evitar
        um ciclo de reforço negativo: se o LLM deixou "Hanging Gardens" sem traduzir
        e o glossário aprende "Hanging Gardens -> Hanging Gardens", o prompt seguinte
        vai instruir o LLM a manter o termo em inglês — exatamente o oposto do que
        queremos.

        Mapeamentos identidade ainda são armazenados no arquivo de glossário para
        referência, mas não são passados ao LLM.
        """
        entries = [
            f"- {k} -> {v}"
            for k, v in self.glossary.items()
            if k.lower() != v.lower()
        ]
        if not entries:
            return "(vazio ainda)"
        return "\n".join(entries)

    # ------------------------------------------------------------------
    # Extração de candidatos (heurísticas)
    # ------------------------------------------------------------------

    def extract_candidates(self, original: str, translation: str) -> dict[str, str]:
        """
        Extrai candidatos a termos do glossário a partir de um par
        (original, tradução) já confirmado.

        Heurísticas usadas (nesta ordem):
          1. Termos/palavras em Title Case que aparecem idênticos na
             tradução → mapeamento identidade (ex: "Iron Knuckle" ainda
             é "Iron Knuckle" no texto traduzido).
          2. Termos Title Case cuja forma lowercase aparece dentro da
             tradução → extraímos o trecho correspondente
             (ex: "Mass" → "Massa" em "Amortecedor de Massa").
          3. Abreviações em ALL CAPS que aparecem idênticas na tradução.

        Retorna dict {termo: tradução_observada}.
        """
        candidates: dict[str, str] = {}

        # --- 1. Title Case words e multi-word phrases ---
        for term in re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)*\b", original):
            term = term.strip()
            if len(term) < 2:
                continue

            # Caso A: apareceu idêntico → termo próprio (não traduzido)
            if self._has_word_boundary(translation, term):
                candidates[term] = term
                continue

            # Caso B: versão lowercase está contida na tradução
            # Ex: original "Mass" → tradução contém "Massa"
            lower_term = term.lower()
            lower_trans = translation.lower()
            if lower_term in lower_trans:
                idx = lower_trans.index(lower_term)
                matched = translation[idx: idx + len(term)]
                candidates[term] = matched

        # --- 2. ALL CAPS abbreviations (2+ chars) ---
        for term in re.findall(r"\b[A-Z]{2,}\b", original):
            term = term.strip()
            if len(term) < 2:
                continue
            if self._has_word_boundary(translation, term):
                candidates[term] = term

        # --- 3. Bracketed ALL CAPS like [REDACTED], [CENSORED] ---
        for term in re.findall(r"\[[A-Z]{2,}\]", original):
            term = term.strip()
            if term in translation:
                candidates[term] = term

        return candidates

    @staticmethod
    def _has_word_boundary(text: str, word: str) -> bool:
        """Checa se `word` aparece em `text` respeitando boundaries."""
        return bool(re.search(rf"\b{re.escape(word)}\b", text))

    # ------------------------------------------------------------------
    # Aprendizado com confiança
    # ------------------------------------------------------------------

    def learn(self, pairs: list[tuple[str, str]]) -> list[str]:
        """
        Processa um lote de pares (original, tradução) já confirmados.

        Para cada par, extrai candidatos e atualiza as estatísticas
        internas. Quando um termo atinge `min_occurrences` observações
        consistentes (mesma tradução todas as vezes), ele é promovido
        ao glossário oficial.

        Retorna a lista de termos recém-promovidos (pode estar vazia).
        """
        new_terms: list[str] = []

        for original, translation in pairs:
            candidates = self.extract_candidates(original, translation)
            for term, observed_translation in candidates.items():
                if self._observe(term, observed_translation):
                    new_terms.append(term)

        return new_terms

    def _observe(self, term: str, translation: str) -> bool:
        """
        Registra uma observação. Retorna True se o termo acabou de ser
        promovido ao glossário oficial.

        A promoção ocorre quando count >= min_occurrences, inclusive na
        primeira observação se min_occurrences <= 1.
        """
        if term in self.glossary:
            return False  # Já confirmado, nada a fazer

        if term in self._stats:
            stat = self._stats[term]
            if stat["translation"] != translation:
                # Conflito: mesmo termo com tradução diferente.
                # Reiniciamos a contagem com a nova tradução.
                self._stats[term] = {"translation": translation, "count": 1}
                # Se min_occurrences == 1, promove imediatamente mesmo em conflito
                if self.min_occurrences <= 1:
                    self.glossary[term] = translation
                    return True
                return False

            stat["count"] += 1
            if stat["count"] >= self.min_occurrences:
                self.glossary[term] = translation
                del self._stats[term]
                return True
        else:
            self._stats[term] = {"translation": translation, "count": 1}
            if self.min_occurrences <= 1:
                self.glossary[term] = translation
                return True

        return False

    @property
    def candidate_count(self) -> int:
        """Número de candidatos em observação (ainda não confirmados)."""
        return len(self._stats)

    def __repr__(self) -> str:
        return (
            f"GlossaryManager(confirmed={len(self.glossary)}, "
            f"candidates={len(self._stats)})"
        )
