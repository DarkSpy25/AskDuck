"""Schema linking: keep only the tables a question needs.

A deliberately simple, free method: a table is kept when a word in the question matches its
name, a column name, a synonym or a value meaning. Tables needed to join the kept tables
are added. Whether this helps is exactly what setup C measures.
"""

import re
import unicodedata
from collections import deque

from askduck.catalog.models import Catalog

STOPWORDS = set(
    """
a an and any are as at be by can did do does each for from has have how i in is it its many
me much of on or our per show that the their them there these they this to was we were what
when where which who with
all average count different first give highest how id last list lowest most number numbers
return top total
""".split()
)


def words(text: str) -> set[str]:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    found = set()
    for word in re.findall(r"[a-z0-9]+", text.replace("_", " ")):
        if len(word) < 3 or word in STOPWORDS or word.isdigit():
            continue
        if word.endswith("ies"):
            word = word[:-3] + "y"
        elif word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        found.add(word)
    return found


def vocabulary(catalog: Catalog, table: str) -> set[str]:
    info = catalog.tables[table]
    text = [table]
    for column, c in info.columns.items():
        text += [column, *c.synonyms]
        for value, v in (c.values or {}).items():
            text += [value, v.meaning or "", *v.synonyms]
    return words(" ".join(text))


def link(question: str, catalog: Catalog) -> Catalog:
    asked = words(question)
    chosen = {name for name in catalog.tables if asked & vocabulary(catalog, name)}
    if not chosen:
        return catalog
    return catalog.subset(connect(chosen, catalog))


def connect(tables: set[str], catalog: Catalog) -> set[str]:
    """Add the tables on the shortest join paths between the chosen ones."""
    neighbours: dict[str, set[str]] = {name: set() for name in catalog.tables}
    for join in catalog.joins:
        a, b = join.tables()
        neighbours[a].add(b)
        neighbours[b].add(a)

    def path(start: str, goal: str) -> list[str]:
        previous, queue = {start: None}, deque([start])
        while queue:
            node = queue.popleft()
            if node == goal:
                steps = []
                while node is not None:
                    steps.append(node)
                    node = previous[node]
                return steps
            for nxt in sorted(neighbours[node]):
                if nxt not in previous:
                    previous[nxt] = node
                    queue.append(nxt)
        return []  # not connected: the model has to manage without a join

    result = set(tables)
    ordered = sorted(tables)
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            result.update(path(a, b))
    return result
