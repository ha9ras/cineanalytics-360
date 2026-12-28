"""Shared notebook construction helpers."""

import json
import textwrap
from pathlib import Path

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def md_cell(text: str) -> dict:
    """Build a markdown notebook cell from plain text.

    Args:
        text: Markdown source for the cell.

    Returns:
        A notebook cell dictionary containing the markdown source.

    Raises:
        AttributeError: If text does not support splitlines.
    """
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(code: str) -> dict:
    """Build a clean, unexecuted code cell from Python source.

    Args:
        code: Python source for the cell.

    Returns:
        A notebook cell dictionary with no saved output or execution count.

    Raises:
        AttributeError: If code does not support splitlines.
    """
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def spark_code_cell(
    code: str, initialize: bool = False, module_name: str = "Module 1"
) -> dict:
    """Wrap a Spark notebook cell with traceback logging and session cleanup.

    Args:
        code: Python source to execute inside the protected cell.
        initialize: Initialize a safe sentinel before creating Spark.
        module_name: Label included in the logged failure message.

    Returns:
        A notebook code cell that stops Spark and re-raises on failure.

    Raises:
        Exception: Propagates errors raised while wrapping the cell source.
    """
    prefix = "spark = None\n" if initialize else ""
    wrapped = (
        prefix + "try:\n" + textwrap.indent(code, "    ")
        + "\nexcept Exception:\n"
        + "    import logging\n"
        + f"    logging.exception('{module_name} Spark notebook cell failed')\n"
        + "    if spark is not None:\n"
        + "        try:\n"
        + "            spark.stop()\n"
        + "        except Exception:\n"
        + "            logging.exception('Spark cleanup also failed')\n"
        + "    raise"
    )
    return code_cell(wrapped)


def save_nb(filename: str, cells: list[dict]) -> None:
    """Serialize notebook cells to the project notebook directory.

    Args:
        filename: Destination notebook filename inside notebooks/.
        cells: Ordered notebook cell dictionaries.

    Returns:
        None.

    Raises:
        OSError: If the destination notebook cannot be written.
    """
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = NB_DIR / filename
    out.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"✅ Wrote {out}")
