from logging import getLogger
from pathlib import Path
import warnings

from natasha import Segmenter, MorphVocab, NewsEmbedding, NewsMorphTagger, NewsNERTagger, Doc
from nltk.corpus import stopwords
import pandas as pd
import stopwords as stopwords_extra


warnings.filterwarnings("ignore", module="pymorphy2")


stop_words = set(stopwords.words("russian")) | set(stopwords_extra.get_stopwords("ru"))

segmenter = Segmenter()
morph_vocab = MorphVocab()
emb = NewsEmbedding()
morph_tagger = NewsMorphTagger(emb)
ner_tagger = NewsNERTagger(emb)


def lemmatize_text(text: str, min_tokens: int | None = None) -> Doc | None:
    """
    Лемматизирует текст с помощью natasha

    Если токенов в тексте меньше заданного числа, он не обрабатывается

    :param text: исходный текст
    :param min_tokens: мин. токенов, чтобы обрабатывать текст
    :return: обработанный док, если текст обработан
    """
    doc = Doc(text)

    doc.segment(segmenter)
    doc.tag_morph(morph_tagger)
    for token in doc.tokens:
        token.lemmatize(morph_vocab)

    if len(doc.tokens) < min_tokens:
        return None

    doc.tag_ner(ner_tagger)
    for span in doc.spans:
        span.normalize(morph_vocab)

    return doc


def extract_lemma_tokens(tokens_df: pd.DataFrame) -> pd.DataFrame:
    """
    Образует широкую плоскую таблицу с признаками токенов из текстов

    :param tokens_df: фрейм с токенами, где токены - доки natasha
    :return: плоская таблица с информацией о токенах
    """
    tokens_df["tokens_lemma"] = tokens_df["docs"].apply(
        lambda doc: [
            {
                "lemma": token.lemma,
                "text": token.text,
                "pos": token.pos,
                "feats": token.feats,
                "start": token.start,
                "stop": token.stop,
            }
            for token in doc.tokens
            if token.lemma not in stop_words
            and len(token.lemma) > 1
            and any(x in token.lemma for x in "эюяиеёаоуы")
            and token.pos not in {"DET", "PRON", "ADP", "CCONJ", "SCONJ", "CONJ", "PUNCT"}
        ]
    )

    lemma_tokens_df = tokens_df[["article_id", "tokens_lemma"]].explode("tokens_lemma").reset_index(drop=True)
    lemma_tokens_df = pd.concat(
        [
            lemma_tokens_df[["article_id"]],
            pd.json_normalize(lemma_tokens_df["tokens_lemma"], max_level=0).add_prefix("token."),
        ],
        axis=1,
    )
    lemma_tokens_df = pd.concat(
        [lemma_tokens_df.drop(columns=["token.feats"]), pd.json_normalize(lemma_tokens_df["token.feats"]).add_prefix("feat.")],
        axis=1,
    )
    return lemma_tokens_df


def extract_ner_tokens(tokens_df: pd.DataFrame) -> pd.DataFrame:
    """
    Образует широкую плоскую таблицу именованных сущностей

    :param tokens_df: таблица токенов, где токен - док natasha
    :return: широкая таблица именованных сущностей и их признаков
    """
    tokens_df["tokens_ner"] = tokens_df["docs"].apply(
        lambda doc: [
            {"text": span.text, "type": span.type, "start": span.start, "stop": span.stop, "lemma": span.normal}
            for span in doc.spans
            if len(span.normal) > 1
        ]
    )

    ner_tokens_df = tokens_df[["article_id", "tokens_ner"]].explode("tokens_ner").reset_index(drop=True)
    ner_tokens_df = pd.concat(
        [ner_tokens_df[["article_id"]], pd.json_normalize(ner_tokens_df["tokens_ner"], max_level=0).add_prefix("ner.")], axis=1
    )

    return ner_tokens_df


def lemmatize_year_month(
    source_fp: Path,
    lemma_tmp_dir: Path,
    ner_tmp_dir: Path,
    year: int,
    month: int,
    min_tokens: int = 50,
) -> None:
    """
    Полный цикл лемматизации одного периода

    :param source_fp: исходный файл
    :param lemma_tmp_dir: временная папка для сохранения широкой таблицы лемм
    :param ner_tmp_dir: временная папка для сохранения широкой таблицы именованных сущностей
    :param year: год периода
    :param month: месяц периода
    :param min_tokens: мин. токенов для включения текста в обработку
    """
    logger = getLogger(__name__)

    tokens_df = pd.read_parquet(
        source_fp,
        engine="pyarrow",
        filters=[[("year", "==", year), ("month", "==", month)]],
        columns=["article_id", "content.body"],
    )
    logger.info("loaded table: year=%s, month=%s, size=%s", year, month, tokens_df.shape[0])

    tokens_df["text"] = tokens_df["content.body"].str.replace(r"\s+", " ", regex=True)
    tokens_df["docs"] = tokens_df["text"].apply(lambda x: lemmatize_text(x, min_tokens=min_tokens))
    tokens_df = tokens_df.dropna(subset=["docs"])
    logger.info("processed docs: year=%s, month=%s, size=%s", year, month, tokens_df.shape[0])

    lemma_tokens_df = extract_lemma_tokens(tokens_df)
    lemma_tokens_df.to_parquet(lemma_tmp_dir / f"{year}_{month}_lemmas.parquet", engine="pyarrow", index=False)
    del lemma_tokens_df

    ner_tokens_df = extract_ner_tokens(tokens_df)
    ner_tokens_df.to_parquet(ner_tmp_dir / f"{year}_{month}_ners.parquet", engine="pyarrow", index=False)
    del ner_tokens_df

    logger.info("finished processing, year=%s, month=%s", year, month)
