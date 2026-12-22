"""Format the README's display equations for PyPI during packaging only."""

import re
from html import escape
from pathlib import Path
from xml.etree import ElementTree

from latex2mathml.converter import convert


def fraction_part(node):
    # A slash needs explicit grouping where TeX used a fraction bar.
    value = math_html(node)
    if len(node) <= 1 or (node[0].text == "|" and node[-1].text == "|"):
        return value
    return f"({value})"


def math_html(node):
    """Use only the small subset of inline HTML supported by readme-renderer."""
    tag = node.tag.rsplit("}", 1)[-1]
    text = escape(node.text or "")
    if tag in {"math", "mrow"}:
        return "".join(map(math_html, node))
    # Older latex2mathml releases classify some operators as identifiers.
    if tag in {"mi", "mo"} and text in {"+", "−", "=", "≈", "·", "∈", "∣"}:
        return f" {text} "
    if tag == "mi":
        if len(text) == 1 and node.get("mathvariant") != "normal":
            return f"<i>{text}</i>"
        return text + ("\u2009" if text == "exp" else "")
    if tag in {"mo", "mn", "mtext"}:
        return ",\u2009" if text == "," else text
    if tag == "mspace":
        return "\u00a0\u00a0\u00a0\u00a0"
    if tag == "mover":
        accent = {"¯": "\u0304", "^": "\u0302"}[node[1].text]
        return f"<i>{escape(node[0].text)}{accent}</i>"
    if tag == "mfrac":
        top, bottom = map(fraction_part, node)
        slash = " / " if "(" in top or "(" in bottom else "\u202f/\u202f"
        return top + slash + bottom
    if tag in {"msub", "msup", "msubsup"}:
        value = math_html(node[0])
        if tag in {"msub", "msubsup"}:
            value += f"<sub>{math_html(node[1])}</sub>"
        if tag in {"msup", "msubsup"}:
            value += f"<sup>{math_html(node[-1])}</sup>"
        if node[0].text == "∑":
            value += "\u2009"
        return value
    raise ValueError(f"Unsupported math element in README.md: {tag}")


def equation(match):
    expression = ElementTree.fromstring(convert(match[1]))
    return f'<p align="center">{math_html(expression)}</p>'


def description():
    source = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
    return re.sub(r"^```math\n(.+?)\n```$", equation, source, flags=re.M | re.S)


if __name__ == "__main__":
    from setuptools import setup

    setup(long_description=description(), long_description_content_type="text/markdown")
