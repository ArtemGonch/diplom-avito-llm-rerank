"""Research gazetteer based on GeoNames RU (CC BY 4.0), no marketplace IDs."""

import io
import re
from collections import defaultdict
from difflib import SequenceMatcher
from zipfile import ZipFile

from avito_text2filter.n7 import near_key

from .rules import norm


class Gazetteer:
    def __init__(self, path):
        candidates = defaultdict(set)
        with ZipFile(path) as z, io.TextIOWrapper(z.open("RU.txt")) as f:
            for line in f:
                row = line.rstrip("\n").split("\t")
                if row[7] == "ADM1":
                    kind = "region"
                elif (
                    row[6] == "P"
                    and int(row[14]) >= 10000
                    and row[7] in ("PPL", "PPLA", "PPLA2", "PPLA3", "PPLC")
                ):
                    kind = "city"
                else:
                    continue
                names = [x for x in [row[1], *row[3].split(",")] if re.fullmatch("[а-яёА-ЯЁ -]{3,50}", x)]
                if not names:
                    continue
                latin = near_key(row[2])
                title = max(
                    names, key=lambda x: (SequenceMatcher(None, latin, near_key(x)).ratio(), len(x))
                )
                if kind == "region":
                    title = next((x for x in names if re.search("область|край|Республика|округ", x)), title)
                if title == "Республика Татарстан":
                    title = "Татарстан"
                for name in names:
                    if kind == "city" and re.search(r"область|край|район|округ|республика", norm(name)):
                        continue
                    if (
                        kind == "region"
                        and len(name.split()) == 1
                        and not re.search("Республика|Татарстан", title)
                    ):
                        continue
                    candidates[norm(name)].add((kind, title))
        self.aliases = {
            k: next(iter(v))
            for k, v in candidates.items()
            if len(v) == 1
            and k
            not in {
                "орел",
                "мирный",
                "бор",
                "азов",
                "волга",
                "урал",
                "союз",
                "победа",
                "октябрьский",
                "лада",
            }
        }
        for city, forms in [
            ("Москва", "москва мск москве москвы"),
            ("Санкт-Петербург", "спб питер питере санкт-петербург"),
        ]:
            for form in forms.split():
                self.aliases[form] = ("city", city)

    def __call__(self, q):
        tokens = list(re.finditer(r"[\w-]+", norm(q)))
        found = []
        i = 0
        while i < len(tokens):
            for j in range(min(i + 4, len(tokens)), i, -1):
                start, end = tokens[i].start(), tokens[j - 1].end()
                evidence = q[start:end]
                if norm(evidence) in self.aliases:
                    kind, v = self.aliases[norm(evidence)]
                    found.append(
                        {"type": kind, "value": v, "evidence": evidence, "start": start, "end": end}
                    )
                    i = j
                    break
            else:
                i += 1
        return found
