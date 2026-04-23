"""Shared helpers for navigating Lark parse trees."""

from __future__ import annotations

from collections.abc import Iterator

from lark import Token, Tree


def child_trees(node: Tree[Token]) -> Iterator[Tree[Token]]:
    """Yield all direct Tree children of *node*."""
    return (c for c in node.children if isinstance(c, Tree))


def first_tree(node: Tree[Token], data: str) -> Tree[Token] | None:
    """Return the first direct Tree child with the given ``data``, or None."""
    return next((c for c in node.children if isinstance(c, Tree) and c.data == data), None)


def first_token(node: Tree[Token], token_type: str) -> Token | None:
    """Return the first direct Token child with the given ``token_type``, or None."""
    return next((c for c in node.children if isinstance(c, Token) and c.type == token_type), None)
