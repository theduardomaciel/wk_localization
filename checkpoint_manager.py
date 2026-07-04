"""
Gerenciador de Checkpoint.

Responsável por:
  - Rastrear quais strings já foram traduzidas (evita retrabalho)
  - Salvar periodicamente a árvore de saída, o glossário e o progresso
  - Carregar o estado salvo ao retomar uma execução interrompida

Independe do Translator e do GlossaryManager — só lida com E/S de arquivos.
"""

import hashlib
import json
import os

from config import config


class CheckpointManager:
    """Persiste e restaura o estado do pipeline de tradução."""

    def __init__(
        self,
        strings_output_path: str = None,
        glossary_output_path: str = None,
    ):
        self.strings_output_path = (
            strings_output_path or config.strings_output_path
        )
        self.glossary_output_path = (
            glossary_output_path or config.glossary_output_path
        )
        self._progress_path = "translation_progress.json"

        # progress: sha256_hash -> True
        self._progress: dict[str, bool] = {}

    # ------------------------------------------------------------------
    # Progresso (quais strings já foram traduzidas)
    # ------------------------------------------------------------------

    def load_progress(self) -> dict[str, bool]:
        """Carrega o dicionário de progresso do disco."""
        if os.path.exists(self._progress_path):
            with open(self._progress_path, "r", encoding="utf-8") as f:
                self._progress = json.load(f)
        return self._progress

    def is_translated(self, path: tuple, original: str) -> bool:
        """Verifica se uma string já foi traduzida."""
        key = self._make_key(path, original)
        return key in self._progress

    def mark_translated(self, path: tuple, original: str) -> None:
        """Marca uma string como traduzida."""
        key = self._make_key(path, original)
        self._progress[key] = True

    @staticmethod
    def _make_key(path, original) -> str:
        return hashlib.sha256(
            (repr(path) + "\x00" + original).encode("utf-8")
        ).hexdigest()

    # ------------------------------------------------------------------
    # Checkpoint completo
    # ------------------------------------------------------------------

    def save_checkpoint(
        self,
        output_tree: dict,
        glossary: dict,
    ) -> None:
        """
        Salva checkpoint completo: árvore traduzida, glossário e progresso.

        Chamado após cada lote processado.
        """
        with open(self.strings_output_path, "w", encoding="utf-8") as f:
            json.dump(output_tree, f, ensure_ascii=False, indent=2)

        with open(self.glossary_output_path, "w", encoding="utf-8") as f:
            json.dump(glossary, f, ensure_ascii=False, indent=2)

        with open(self._progress_path, "w", encoding="utf-8") as f:
            json.dump(self._progress, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Carga inicial da árvore de saída
    # ------------------------------------------------------------------

    def load_output_tree(self, strings_tree: dict) -> dict:
        """
        Carrega a árvore de saída existente (se houver) ou faz uma
        cópia profunda da árvore original para começar do zero.
        """
        if os.path.exists(self.strings_output_path):
            with open(self.strings_output_path, encoding="utf-8") as f:
                return json.load(f)
        # Cópia profunda via round-trip JSON
        return json.loads(json.dumps(strings_tree))

    def __repr__(self) -> str:
        return (
            f"CheckpointManager(progress={len(self._progress)} "
            f"strings, output={self.strings_output_path})"
        )
