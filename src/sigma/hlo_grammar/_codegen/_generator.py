"""HloGrammarGenerator -- orchestrates repo sync, extraction, and EBNF generation."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from dulwich import porcelain
from dulwich.objects import ObjectID
from dulwich.refs import Ref
from dulwich.repo import Repo

from sigma.hlo_grammar._codegen._ebnf_template import render_ebnf
from sigma.hlo_grammar._codegen._extract_attrs import generate_instruction_types, generate_opcode_enum
from sigma.hlo_grammar._codegen._extract_opcode_attrs import (
    TomlValue,
    deep_merge,
    extract_opcode_attrs,
    generate_toml_string,
)
from sigma.hlo_grammar._codegen._extract_opcodes import extract_opcodes
from sigma.hlo_grammar._codegen._extract_proto import extract_primitives
from sigma.hlo_grammar._codegen._extract_stablehlo_ops import extract_stablehlo_ops
from sigma.hlo_grammar._codegen._mlir_template import render_mlir_ebnf
from sigma.hlo_grammar._logging import get_logger

logger = get_logger(__name__)

_TOML_PATH = Path(__file__).parent / "opcode_attrs.toml"
_OVERLAY_PATH = Path(__file__).parent / "opcode_attrs_overlay.toml"
_XLA_URL = "https://github.com/openxla/xla.git"
_STABLEHLO_URL = "https://github.com/openxla/stablehlo.git"

DEFAULT_LOCAL_XLA = Path(".cache/openxla_xla")
DEFAULT_LOCAL_STABLEHLO = Path(".cache/openxla_stablehlo")

DEFAULT_HLO_EBNF_PATH = Path(__file__).resolve().parents[1] / "_parsing" / "hlo.ebnf"
DEFAULT_MLIR_EBNF_PATH = Path(__file__).resolve().parents[1] / "_parsing" / "mlir.ebnf"


class HloGrammarGenerator:
    """Generates a canonical HLO EBNF grammar from XLA sources."""

    def __init__(
        self,
        xla_repo_dir: Path = DEFAULT_LOCAL_XLA,
        stablehlo_repo_dir: Path = DEFAULT_LOCAL_STABLEHLO,
        git_ref: str = "main",
        *,
        update: bool = False,
    ) -> None:
        self.xla_local: Path = Path(xla_repo_dir)
        self.stablehlo_local: Path = Path(stablehlo_repo_dir)
        self.git_ref: str = git_ref
        self.update: bool = update

    def _sync_repo(self, local: Path, remote_url: str) -> str:
        """Clone or update a git repo. Return the HEAD commit SHA."""
        if (local / ".git").exists():
            if self.update:
                result = porcelain.fetch(str(local), remote_url, depth=1)
                target_sha = result.refs.get(Ref(f"refs/heads/{self.git_ref}".encode()))
                if target_sha is not None:
                    porcelain.reset(str(local), "hard", treeish=ObjectID(target_sha))
                else:
                    raise ValueError(f"Git ref '{self.git_ref}' not found in {remote_url}")
            else:
                logger.info("Using cached repo at %s (pass --update to fetch latest)", local)
        else:
            local.mkdir(parents=True, exist_ok=True)
            porcelain.clone(remote_url, str(local), depth=1, branch=self.git_ref.encode())

        with Repo(str(local)) as repo:
            return repo.head().decode()

    def _write_hlo_grammar(self, hlo_out: Path) -> tuple[str, int, int]:
        """Sync XLA repo, extract, render, and write HLO grammar. Return (sha, n_primitives, n_opcodes)."""
        xla_sha = self._sync_repo(self.xla_local, _XLA_URL)
        primitives = extract_primitives(self.xla_local)
        opcodes = extract_opcodes(self.xla_local)
        _ = hlo_out.write_text(render_ebnf(primitives, opcodes, xla_sha), encoding="utf-8")
        return xla_sha, len(primitives), len(opcodes)

    def _write_mlir_grammar(self, mlir_out: Path) -> tuple[str, int]:
        """Sync StableHLO repo, extract, render, and write MLIR grammar. Return (sha, n_ops)."""
        stablehlo_sha = self._sync_repo(self.stablehlo_local, _STABLEHLO_URL)
        stablehlo_ops = extract_stablehlo_ops(self.stablehlo_local)
        _ = mlir_out.write_text(render_mlir_ebnf(stablehlo_ops, stablehlo_sha), encoding="utf-8")
        return stablehlo_sha, len(stablehlo_ops)

    def _write_opcode_attrs(self) -> int:
        """Generate opcode_attrs.toml from XLA source + overlay. Return opcode count."""
        overlay = cast(
            Mapping[str, TomlValue],
            tomllib.loads(_OVERLAY_PATH.read_text(encoding="utf-8")),
        )
        merged = deep_merge(extract_opcode_attrs(self.xla_local), overlay)
        _ = _TOML_PATH.write_text(generate_toml_string(merged), encoding="utf-8")
        return sum(not k.startswith("_") for k in merged)

    def write(self, hlo_out: Path = DEFAULT_HLO_EBNF_PATH, mlir_out: Path = DEFAULT_MLIR_EBNF_PATH) -> None:
        """End-to-end: sync repos, extract, render, write, log summary."""
        xla_sha, n_prims, n_ops = self._write_hlo_grammar(hlo_out)
        stablehlo_sha, n_stablehlo = self._write_mlir_grammar(mlir_out)
        n_opcode_attrs = self._write_opcode_attrs()

        # Generate typed instruction subclasses
        models_dir = Path(__file__).resolve().parents[1] / "_models"
        types_path = models_dir / "_instruction_types.py"
        _ = types_path.write_text(generate_instruction_types(_TOML_PATH), encoding="utf-8")
        opcode_path = models_dir / "_opcode.py"
        _ = opcode_path.write_text(generate_opcode_enum(_TOML_PATH), encoding="utf-8")

        logger.info("XLA commit:       %s", xla_sha[:12])
        logger.info("Primitives:       %d", n_prims)
        logger.info("Opcodes:          %d", n_ops)
        logger.info("HLO output:       %s", hlo_out)
        logger.info("StableHLO commit: %s", stablehlo_sha[:12])
        logger.info("StableHLO ops:    %d", n_stablehlo)
        logger.info("MLIR output:      %s", mlir_out)
        logger.info("Opcode attrs:     %d opcodes (auto-generated + overlay)", n_opcode_attrs)
        logger.info("Types:            %s", types_path)
        logger.info("Opcode enum:      %s", opcode_path)
