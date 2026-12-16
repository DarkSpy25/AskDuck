"""Turns the catalog into the schema text an LLM reads."""

from askduck.catalog.models import Catalog

MAX_VALUE_SYNONYMS = 2


def render(catalog: Catalog) -> str:
    blocks = []
    for name, table in catalog.tables.items():
        lines = [f"TABLE {name} ({table.rows:,} rows)"]
        if table.description:
            lines[0] += f": {table.description}"
        for column, info in table.columns.items():
            line = f"  {column} {info.type}"
            if info.unique:
                line += ", unique"
            if info.unit:
                line += f", unit: {info.unit}"
            if info.description:
                line += f": {info.description}"
            if info.synonyms:
                line += f" Also called: {', '.join(info.synonyms)}."
            lines.append(line)
            if info.values:
                values = []
                for value, entry in info.values.items():
                    text = repr(value)
                    if entry.meaning:
                        text += f" = {entry.meaning}"
                    if entry.synonyms:
                        text += f" ({', '.join(entry.synonyms[:MAX_VALUE_SYNONYMS])})"
                    values.append(text)
                lines.append("    Values: " + "; ".join(values))
        blocks.append("\n".join(lines))
    if catalog.joins:
        blocks.append("JOINS\n" + "\n".join(f"  {j.left} = {j.right}" for j in catalog.joins))
    return "\n\n".join(blocks)
