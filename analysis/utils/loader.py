from pathlib import Path
import re
from typing import Any


def load_article_from_file(fp: Path) -> tuple[dict[str, Any], str]:
    """
    Загружает из markdown-файла содержимое и разбирает его на yaml-шапку и основной контент

    :param fp: путь к файлу
    :return: словарь из yaml-шапки, основной текст
    """
    with open(fp, "r", encoding="utf-8") as f:
        md_contents = f.read()

    header_contents = re.search(r"(?<=\-{3}\n)(.+?)(?=\-{3}\n)", md_contents, flags=re.DOTALL)
    if header_contents is None:
        raise ValueError("header not found")
    body_contents = md_contents[header_contents.end(1) :]

    header_contents = dict(
        (key, value.strip('" '))
        for key, value in (
            el for el in map(lambda x: x.split(": ", maxsplit=1), header_contents.group(1).split("\n")) if len(el) == 2
        )
    )
    body_contents = "\n".join(
        (
            el.strip("#* ")
            for el in body_contents.split("\n")
            if len(el) > 0 and any(x in el.lower() for x in "йцукенгшщзхъфывапролджэячсмитьбюё")
        )
    )
    return header_contents, body_contents
