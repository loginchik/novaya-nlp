from typing import Any, Type

from bertopic.vectorizers import ClassTfidfTransformer
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics.cluster import silhouette_score, davies_bouldin_score
from umap import UMAP


def get_model_for_params(
    params: dict[str, Any], embeddings_matrix: np.ndarray, cluster_class: Type, cluster_model_constants: dict[str, Any]
) -> dict[str, Any]:
    """
    Строит модели UMAP и заданного класса cluster_class с параметрами из params,
    рассчитывает метрики для оценки кластеризации без исходных лейблов
    (silhouette_score, davies_bouldin_score, noise_ratio) и возвращает
    словарь параметров и метрик

    :param params: параметры
    :param embeddings_matrix: вектора для кластеризации
    :param cluster_class: класс модели кластеризации
    :param cluster_model_constants: постоянные параметры модели кластеризации
    :return: словарь параметров и метрик
    """
    umap_model = UMAP(
        n_neighbors=params["umap__n_neighbors"],
        n_components=params["umap__n_components"],
        metric="cosine",
        min_dist=0.1,
        random_state=42,
        n_jobs=1,
        compatibility_layout=True,
    )
    embeddings_reduced = umap_model.fit_transform(embeddings_matrix)

    cluster_params = {k: v for k, v in params.items() if not k.startswith("umap__")}
    cluster_params.update(cluster_model_constants)

    cluster_model = cluster_class(**cluster_params)
    params_labels = cluster_model.fit_predict(embeddings_reduced)

    params["silhouette_score"] = silhouette_score(
        embeddings_reduced, params_labels, metric="cosine", random_state=42, sample_size=2_000
    )

    mask = params_labels != -1
    params["davies_bouldin_score"] = davies_bouldin_score(embeddings_reduced[mask], params_labels[mask])

    params["noise_ratio"] = mask.sum() / embeddings_reduced.shape[0]
    return params


def get_cluster_centroid(labels: np.ndarray, embeddings_matrix: np.ndarray) -> dict:
    """
    Рассчитывает центроиды кластеров в векторном пространстве

    :param labels: лейблы кластеров
    :param embeddings_matrix: вектора
    :return: словарь (кластер - центроида)
    """
    return {label: np.mean(embeddings_matrix[labels == label], axis=0) for label in np.unique(labels)}


def get_window_embeddings(articles_frame: pd.DataFrame, embeddings_frame: pd.DataFrame, window: list[int]) -> np.ndarray:
    """
    Выделяет эмбеддинги для заданного периода

    :param articles_frame: фрейм с исходными текстами
    :param embeddings_frame: фрейм с эмбеддингами
    :param window: список год-месяцев для фильтрации
    :return: фильтрованные вектора
    """
    ids_ = list(set(articles_frame[articles_frame["yearmonth"].isin(window)]["article_id"].values))
    window_embeddings_frame = embeddings_frame.loc[ids_]
    return window_embeddings_frame


def get_periods_similarity_matrix(
    prev_labels: np.ndarray,
    current_labels: np.ndarray,
    prev_window: list[int],
    current_window: list[int],
    articles_df: pd.DataFrame,
    embeddings_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Рассчитывает матрицу косинусной близости для кластеров в двух периодах

    :param prev_labels: лейблы предыдущего периода
    :param current_labels: лейблы текущего периода
    :param prev_window: год-месяцы предыдущего периода
    :param current_window: год-месяцы текущего периода
    :param articles_df: фрейм с исходными текстами
    :param embeddings_df: фрейм с векторами
    :return: матрица косинусной близости кластеров в двух периодах
    """
    current_period_centers = get_cluster_centroid(
        labels=current_labels, embeddings_matrix=get_window_embeddings(articles_df, embeddings_df, current_window)
    )
    prev_period_centers = get_cluster_centroid(
        labels=prev_labels, embeddings_matrix=get_window_embeddings(articles_df, embeddings_df, prev_window)
    )

    current_cluster_ids = list(current_period_centers.keys())
    prev_cluster_ids = list(prev_period_centers.keys())

    current_centers = np.vstack([current_period_centers[k].values for k in current_cluster_ids])
    prev_centers = np.vstack([prev_period_centers[k].values for k in prev_cluster_ids])

    similarity_matrix = cosine_similarity(current_centers, prev_centers)
    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=current_cluster_ids,
        columns=prev_cluster_ids,
    )

    similarity_df.index.name = "current_cluster"
    similarity_df.columns.name = "previous_cluster"
    return similarity_df


def get_best_matches(similarity_frame: pd.DataFrame) -> pd.DataFrame:
    """
    Выбирает для каждого кластера лучшее совпадение

    :param similarity_frame: матрица соответствия кластеров
    :return: фрейм с лучшими совпадениями
    """
    best_previous = similarity_frame.idxmax(axis=1)
    best_similarity = similarity_frame.max(axis=1)

    matches = pd.DataFrame(
        {
            "previous_cluster": best_previous,
            "similarity": best_similarity,
        }
    )

    return matches


def get_top_words_per_cluster(frame: pd.DataFrame, labels: list[int]) -> pd.DataFrame:
    """
    Рассчитывает через ClassTfidfTransformer наиболее частотные (важные) слова для каждого кластера
    в корпусе

    :param frame: корпус текстов
    :param labels: лейблы кластеров
    :return: фрейм с топ-словами и их важностью
    """
    count_vectorizer = CountVectorizer(ngram_range=(1, 2), min_df=2, stop_words=None, max_df=0.85)
    X = count_vectorizer.fit_transform(frame)
    words = count_vectorizer.get_feature_names_out()

    ctfidf_model = ClassTfidfTransformer(bm25_weighting=True, reduce_frequent_words=True)
    X_ctfidf = ctfidf_model.fit_transform(X)

    results = []
    column_names = []
    for i, cluster_id in enumerate(labels):
        row = X_ctfidf[i].toarray().ravel()
        top_indices = np.argsort(row)[::-1][:15]
        cluster_result = [(words[idx], round(row[idx], 4)) for idx in top_indices if row[idx] > 0]
        results.append([w[0] for w in cluster_result])
        results.append([w[1] for w in cluster_result])
        column_names.extend([f"word_{cluster_id}", f"ratio_{cluster_id}"])

    result_df = pd.DataFrame(results).T
    result_df.columns = column_names
    return result_df
