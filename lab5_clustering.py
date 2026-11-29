# -*- coding: utf-8 -*-
"""
Лабораторная работа №5. Алгоритмы кластеризации данных.
Датасет: Multiple Features (mfeat-*), 2000 рукописных цифр 0-9 (по 200 штук каждой).

Запуск:
    python lab5_clustering.py                # ищет папку ./mfeat, иначе берёт встроенные цифры sklearn
    python lab5_clustering.py путь/к/папке   # папка, где лежат файлы mfeat-fac, mfeat-fou, ...

Что делает скрипт (по шагам, как в задании):
    0. Загружает данные.
    1. Масштабирует признаки (StandardScaler) и показывает, зачем это нужно.
    2. Запускает 4 алгоритма: KMeans, AgglomerativeClustering, GaussianMixture, DBSCAN.
    3. Подбирает параметры каждого, считает метрики качества, рисует графики.
    4. Сравнивает алгоритмы и выбирает лучший.
Все картинки лежат в папке results/, таблицы - в results/*.csv.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # рисуем в файлы, окно открывать не нужно
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_completeness_v_measure,
)
from scipy.cluster.hierarchy import dendrogram, linkage

warnings.filterwarnings("ignore")
RANDOM_STATE = 42          # чтобы результаты повторялись при каждом запуске
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 0. ЗАГРУЗКА ДАННЫХ
# ---------------------------------------------------------------------------
MFEAT_FILES = ["mfeat-fac", "mfeat-fou", "mfeat-kar", "mfeat-mor", "mfeat-pix", "mfeat-zer"]


def load_mfeat(folder):
    """Читает 6 файлов mfeat-* и склеивает их в одну таблицу 2000 x 649."""
    parts = []
    for name in MFEAT_FILES:
        path = os.path.join(folder, name)
        parts.append(np.loadtxt(path))           # каждый файл - 2000 строк чисел через пробел
    X = np.hstack(parts)                         # склеиваем столбцы всех файлов рядом
    # В датасете объекты идут по порядку: первые 200 - цифра 0, следующие 200 - цифра 1 и т.д.
    y = np.repeat(np.arange(10), 200)
    return X, y


def load_data():
    folder = sys.argv[1] if len(sys.argv) > 1 else "mfeat"
    if all(os.path.exists(os.path.join(folder, f)) for f in MFEAT_FILES):
        X, y = load_mfeat(folder)
        return X, y, "Multiple Features (mfeat)"
    # Запасной вариант, чтобы код можно было проверить без файлов:
    from sklearn.datasets import load_digits
    d = load_digits()
    print("!!! Файлы mfeat не найдены, беру встроенный датасет digits (1797 x 64) для проверки кода.")
    return d.data, d.target, "digits (запасной датасет)"


# ---------------------------------------------------------------------------
# Вспомогательные функции: метрики и сохранение графиков
# ---------------------------------------------------------------------------
def evaluate(X, labels, y_true):
    """Считает все метрики для одного результата кластеризации.

    Внутренние метрики (не знают правильных ответов, смотрят на форму кластеров):
        silhouette        [-1..1], больше = лучше
        davies_bouldin    >= 0,    меньше = лучше
        calinski_harabasz >= 0,    больше = лучше
    Внешние метрики (сравнивают с настоящими цифрами y_true):
        ARI  [-1..1], 1 = идеально, 0 = как случайно
        NMI  [0..1],  1 = идеально
        homogeneity / completeness / v_measure  [0..1]
    """
    res = {}
    mask = labels != -1                       # у DBSCAN метка -1 = "шум", в внутренних метриках её не учитываем
    n_clusters = len(set(labels[mask]))
    res["n_clusters"] = n_clusters
    res["noise_share"] = round(float((~mask).mean()), 3)
    if n_clusters >= 2:
        res["silhouette"] = silhouette_score(X[mask], labels[mask])
        res["davies_bouldin"] = davies_bouldin_score(X[mask], labels[mask])
        res["calinski_harabasz"] = calinski_harabasz_score(X[mask], labels[mask])
    else:                                      # метрики не определены для 1 кластера
        res["silhouette"] = res["davies_bouldin"] = res["calinski_harabasz"] = np.nan
    res["ARI"] = adjusted_rand_score(y_true, labels)
    res["NMI"] = normalized_mutual_info_score(y_true, labels)
    h, c, v = homogeneity_completeness_v_measure(y_true, labels)
    res["homogeneity"], res["completeness"], res["v_measure"] = h, c, v
    return res


def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, name), dpi=130)
    plt.close()


def scatter2d(ax, X2, labels, title):
    """Рисует точки в 2D, цвет = номер кластера; шум DBSCAN серым."""
    noise = labels == -1
    ax.scatter(X2[~noise, 0], X2[~noise, 1], c=labels[~noise], cmap="tab10", s=6)
    if noise.any():
        ax.scatter(X2[noise, 0], X2[noise, 1], c="lightgray", s=4)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


# ---------------------------------------------------------------------------
# ГЛАВНАЯ ЧАСТЬ
# ---------------------------------------------------------------------------
def main():
    X_raw, y, dataset_name = load_data()
    n_classes = len(np.unique(y))
    print(f"Датасет: {dataset_name}. Объектов: {X_raw.shape[0]}, признаков: {X_raw.shape[1]}, классов: {n_classes}")

    # ------------------------------------------------------------------
    # ШАГ 1. МАСШТАБИРОВАНИЕ
    # ------------------------------------------------------------------
    scaler = StandardScaler()                  # из каждого признака вычитаем среднее и делим на разброс
    X_scaled = scaler.fit_transform(X_raw)
    print("Диапазоны признаков до масштабирования: min std = %.3g, max std = %.3g"
          % (X_raw.std(axis=0).min(), X_raw.std(axis=0).max()))
    print("После масштабирования у всех признаков среднее 0 и std 1.")

    # Эксперимент 1: влияет ли масштабирование на KMeans?
    rows = []
    for label, data in [("без масштабирования", X_raw), ("со StandardScaler", X_scaled)]:
        km = KMeans(n_clusters=n_classes, n_init=10, random_state=RANDOM_STATE).fit(data)
        m = evaluate(data, km.labels_, y)
        m["вариант"] = label
        rows.append(m)
    scale_df = pd.DataFrame(rows).set_index("вариант")
    scale_df.round(3).to_csv(os.path.join(OUT_DIR, "exp1_scaling.csv"), encoding="utf-8-sig")
    print("\n=== Эксперимент 1. Влияние масштабирования (KMeans, k=%d) ===" % n_classes)
    print(scale_df[["silhouette", "ARI", "NMI"]].round(3))

    # Чтобы нарисовать данные на плоскости, сжимаем до 2 признаков методом PCA.
    pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
    X2 = pca2.fit_transform(X_scaled)

    # Для самих алгоритмов сжимаем до компонент, хранящих 95% информации (разброса).
    # Причина: в пространстве из сотен признаков расстояния "размываются"
    # (проклятие размерности), а GaussianMixture вообще не справится с огромной ковариационной матрицей.
    pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
    X = pca.fit_transform(X_scaled)
    print("\nPCA до 95%% дисперсии: %d признаков -> %d компонент" % (X_scaled.shape[1], X.shape[1]))

    # Эксперимент 1б: масштабирование + PCA
    km = KMeans(n_clusters=n_classes, n_init=10, random_state=RANDOM_STATE).fit(X)
    m = evaluate(X, km.labels_, y)
    print("KMeans на масштабированных данных + PCA: silhouette=%.3f ARI=%.3f NMI=%.3f"
          % (m["silhouette"], m["ARI"], m["NMI"]))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    sc = ax[0].scatter(X2[:, 0], X2[:, 1], c=y, cmap="tab10", s=6)
    ax[0].set_title("Настоящие классы (цифры 0-9)")
    ax[1].bar(["без масштаб.", "StandardScaler"], [scale_df["ARI"].iloc[0], scale_df["ARI"].iloc[1]], color=["#c44", "#4a8"])
    ax[1].set_ylabel("ARI (чем больше, тем лучше)")
    ax[1].set_title("Масштабирование и качество KMeans")
    fig.colorbar(sc, ax=ax[0], label="цифра")
    savefig("fig0_true_classes_and_scaling.png")

    all_results = []   # сюда складываем лучший результат каждого алгоритма
    best_labels = {}   # и лучшие метки кластеров для финальных картинок

    # ------------------------------------------------------------------
    # АЛГОРИТМ 1. K-MEANS
    # ------------------------------------------------------------------
    print("\n=== Алгоритм 1. KMeans ===")
    ks = list(range(2, 16))
    inertias, sils, aris, dbs = [], [], [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(X, km.labels_))
        dbs.append(davies_bouldin_score(X, km.labels_))
        aris.append(adjusted_rand_score(y, km.labels_))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ks, inertias, "o-")
    ax[0].set_title("Метод локтя (inertia)")
    ax[1].plot(ks, sils, "o-", color="g")
    ax[1].set_title("Silhouette (больше - лучше)")
    ax[2].plot(ks, aris, "o-", color="r")
    ax[2].set_title("ARI (по настоящим классам)")
    for a in ax:
        a.set_xlabel("число кластеров k")
        a.grid(alpha=.3)
    savefig("fig1_kmeans_k.png")
    pd.DataFrame({"k": ks, "inertia": inertias, "silhouette": sils, "davies_bouldin": dbs, "ARI": aris}) \
        .round(4).to_csv(os.path.join(OUT_DIR, "exp2_kmeans.csv"), index=False)
    print(pd.DataFrame({"k": ks, "silhouette": np.round(sils, 3), "ARI": np.round(aris, 3)}).to_string(index=False))

    # Эксперимент: способ выбора стартовых центров (init) - случайный или k-means++
    init_rows = []
    for init in ["random", "k-means++"]:
        km = KMeans(n_clusters=n_classes, init=init, n_init=10, random_state=RANDOM_STATE).fit(X)
        r = evaluate(X, km.labels_, y)
        r["init"] = init
        init_rows.append(r)
    pd.DataFrame(init_rows).set_index("init").round(3).to_csv(os.path.join(OUT_DIR, "exp2b_kmeans_init.csv"), encoding="utf-8-sig")

    # Те же настройки (n_init=10), что и в переборе k выше, чтобы цифры в таблицах совпадали
    km = KMeans(n_clusters=n_classes, n_init=10, random_state=RANDOM_STATE).fit(X)
    best_labels["KMeans"] = km.labels_
    r = evaluate(X, km.labels_, y)
    r.update(algorithm="KMeans", params="k=%d, init=k-means++" % n_classes)
    all_results.append(r)

    # ------------------------------------------------------------------
    # АЛГОРИТМ 2. ИЕРАРХИЧЕСКАЯ (AgglomerativeClustering)
    # ------------------------------------------------------------------
    print("\n=== Алгоритм 2. AgglomerativeClustering ===")
    agg_rows = []
    for linkage_type in ["ward", "complete", "average", "single"]:
        for k in [n_classes - 2, n_classes, n_classes + 2]:
            ag = AgglomerativeClustering(n_clusters=k, linkage=linkage_type).fit(X)
            r = evaluate(X, ag.labels_, y)
            r.update(linkage=linkage_type, k=k)
            agg_rows.append(r)
    agg_df = pd.DataFrame(agg_rows)
    agg_df.round(4).to_csv(os.path.join(OUT_DIR, "exp3_agglomerative.csv"), index=False)
    print(agg_df[["linkage", "k", "silhouette", "ARI", "NMI"]].round(3).to_string(index=False))

    pivot = agg_df[agg_df["k"] == n_classes].set_index("linkage")[["ARI", "silhouette"]]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    pivot["ARI"].plot.bar(ax=ax[0], color="#48a", rot=0)
    ax[0].set_title("ARI по типам связи (k=%d)" % n_classes)
    pivot["silhouette"].plot.bar(ax=ax[1], color="#a84", rot=0)
    ax[1].set_title("Silhouette по типам связи (k=%d)" % n_classes)
    savefig("fig2_agglomerative_linkage.png")

    # Дендрограмма строится на случайной подвыборке (на 2000 точках она нечитаема)
    rng = np.random.RandomState(RANDOM_STATE)
    idx = rng.choice(len(X), size=min(150, len(X)), replace=False)
    Z = linkage(X[idx], method="ward")
    plt.figure(figsize=(11, 4.5))
    dendrogram(Z, truncate_mode="lastp", p=20, no_labels=True)
    plt.title("Дендрограмма (метод Уорда, 150 случайных объектов)")
    plt.ylabel("расстояние слияния")
    savefig("fig3_dendrogram.png")

    best_row = agg_df[agg_df["k"] == n_classes].sort_values("ARI", ascending=False).iloc[0]
    ag = AgglomerativeClustering(n_clusters=n_classes, linkage=best_row["linkage"]).fit(X)
    best_labels["Agglomerative"] = ag.labels_
    r = evaluate(X, ag.labels_, y)
    r.update(algorithm="Agglomerative", params="k=%d, linkage=%s" % (n_classes, best_row["linkage"]))
    all_results.append(r)

    # ------------------------------------------------------------------
    # АЛГОРИТМ 3. GAUSSIAN MIXTURE (смесь гауссиан, EM-алгоритм)
    # ------------------------------------------------------------------
    print("\n=== Алгоритм 3. GaussianMixture ===")
    # Полная ковариация в десятках измерений слишком тяжёлая, поэтому для GMM берём первые 30 компонент PCA
    X_gmm = X[:, :min(30, X.shape[1])]
    gmm_rows = []
    for cov in ["spherical", "diag", "tied", "full"]:
        for k in [n_classes - 2, n_classes, n_classes + 2]:
            gm = GaussianMixture(n_components=k, covariance_type=cov, random_state=RANDOM_STATE, n_init=3).fit(X_gmm)
            lab = gm.predict(X_gmm)
            r = evaluate(X_gmm, lab, y)
            r.update(covariance=cov, k=k, BIC=gm.bic(X_gmm))
            gmm_rows.append(r)
    gmm_df = pd.DataFrame(gmm_rows)
    gmm_df.round(4).to_csv(os.path.join(OUT_DIR, "exp4_gmm.csv"), index=False)
    print(gmm_df[["covariance", "k", "BIC", "silhouette", "ARI", "NMI"]].round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for cov in ["spherical", "diag", "tied", "full"]:
        sub = gmm_df[gmm_df["covariance"] == cov]
        ax[0].plot(sub["k"], sub["BIC"], "o-", label=cov)
        ax[1].plot(sub["k"], sub["ARI"], "o-", label=cov)
    ax[0].set_title("BIC (меньше - лучше)")
    ax[1].set_title("ARI (больше - лучше)")
    for a in ax:
        a.set_xlabel("число компонент k")
        a.legend()
        a.grid(alpha=.3)
    savefig("fig4_gmm.png")

    best_row = gmm_df[gmm_df["k"] == n_classes].sort_values("ARI", ascending=False).iloc[0]
    gm = GaussianMixture(n_components=n_classes, covariance_type=best_row["covariance"],
                         random_state=RANDOM_STATE, n_init=5).fit(X_gmm)
    best_labels["GaussianMixture"] = gm.predict(X_gmm)
    r = evaluate(X_gmm, best_labels["GaussianMixture"], y)
    r.update(algorithm="GaussianMixture", params="k=%d, covariance=%s" % (n_classes, best_row["covariance"]))
    all_results.append(r)

    # ------------------------------------------------------------------
    # АЛГОРИТМ 4. DBSCAN
    # ------------------------------------------------------------------
    print("\n=== Алгоритм 4. DBSCAN ===")
    # Как выбрать eps? Для каждой точки смотрим расстояние до её min_samples-го соседа,
    # сортируем и рисуем. Там, где график резко "загибается", лежит хорошее eps.
    min_s = 5
    nn = NearestNeighbors(n_neighbors=min_s).fit(X)
    dist, _ = nn.kneighbors(X)
    kdist = np.sort(dist[:, -1])
    plt.figure(figsize=(7, 4))
    plt.plot(kdist)
    plt.title("k-distance график (k=%d) для выбора eps" % min_s)
    plt.xlabel("точки, отсортированные по расстоянию")
    plt.ylabel("расстояние до %d-го соседа" % min_s)
    plt.grid(alpha=.3)
    savefig("fig5_dbscan_kdist.png")

    # Перебираем eps по всему диапазону k-distance: от 20-го до 98-го процентиля
    eps_grid = np.unique(np.round(np.percentile(kdist, [20, 30, 40, 50, 60, 70, 80, 90, 98]), 3))
    db_rows = []
    for eps in eps_grid:
        for ms in [3, 5, 10]:
            lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
            r = evaluate(X, lab, y)
            r.update(eps=eps, min_samples=ms)
            db_rows.append(r)
    db_df = pd.DataFrame(db_rows)
    db_df.round(4).to_csv(os.path.join(OUT_DIR, "exp5_dbscan.csv"), index=False)
    print(db_df[["eps", "min_samples", "n_clusters", "noise_share", "ARI", "NMI"]].round(3).to_string(index=False))

    heat = db_df.pivot(index="min_samples", columns="eps", values="ARI")
    plt.figure(figsize=(8, 3.5))
    plt.imshow(heat.values, aspect="auto", cmap="viridis")
    plt.xticks(range(len(heat.columns)), heat.columns, rotation=45)
    plt.yticks(range(len(heat.index)), heat.index)
    plt.colorbar(label="ARI")
    plt.xlabel("eps")
    plt.ylabel("min_samples")
    plt.title("DBSCAN: ARI для разных параметров")
    savefig("fig6_dbscan_grid.png")

    # Выбираем лучшие параметры по ARI среди тех, у кого шума < 50% и есть хотя бы 2 кластера
    ok = db_df[(db_df["noise_share"] < 0.5) & (db_df["n_clusters"] >= 2)]
    best_row = (ok if len(ok) else db_df).sort_values("ARI", ascending=False).iloc[0]
    lab = DBSCAN(eps=best_row["eps"], min_samples=int(best_row["min_samples"])).fit_predict(X)
    best_labels["DBSCAN"] = lab
    r = evaluate(X, lab, y)
    r.update(algorithm="DBSCAN", params="eps=%.3f, min_samples=%d" % (best_row["eps"], best_row["min_samples"]))
    all_results.append(r)

    # ------------------------------------------------------------------
    # ИТОГ: СРАВНЕНИЕ АЛГОРИТМОВ
    # ------------------------------------------------------------------
    final = pd.DataFrame(all_results).set_index("algorithm")
    cols = ["params", "n_clusters", "noise_share", "silhouette", "davies_bouldin",
            "calinski_harabasz", "ARI", "NMI", "homogeneity", "completeness", "v_measure"]
    final = final[cols]
    final.round(3).to_csv(os.path.join(OUT_DIR, "final_comparison.csv"), encoding="utf-8-sig")
    print("\n=== ИТОГОВАЯ ТАБЛИЦА ===")
    print(final.round(3).to_string())
    winner = final["ARI"].idxmax()
    print("\nЛучший алгоритм по ARI: %s (%s)" % (winner, final.loc[winner, "params"]))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    final[["ARI", "NMI", "v_measure"]].plot.bar(ax=ax[0], rot=20)
    ax[0].set_title("Внешние метрики (чем больше, тем лучше)")
    final[["silhouette"]].plot.bar(ax=ax[1], rot=20, color="g", legend=False)
    ax[1].set_title("Silhouette (внутренняя метрика)")
    savefig("fig7_final_comparison.png")

    names = list(best_labels.keys())
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(4 * (len(names) + 1), 4))
    scatter2d(axes[0], X2, y, "Настоящие классы")
    for a, nm in zip(axes[1:], names):
        scatter2d(a, X2, best_labels[nm], "%s\nARI=%.2f" % (nm, final.loc[nm, "ARI"]))
    savefig("fig8_clusters_2d.png")

    # Таблица сопоставления: сколько объектов каждой цифры попало в каждый кластер (для лучшего алгоритма)
    ct = pd.crosstab(pd.Series(y, name="настоящая цифра"), pd.Series(best_labels[winner], name="кластер"))
    ct.to_csv(os.path.join(OUT_DIR, "crosstab_best.csv"), encoding="utf-8-sig")
    plt.figure(figsize=(7, 5))
    plt.imshow(ct.values, cmap="Blues", aspect="auto")
    plt.colorbar(label="число объектов")
    plt.xticks(range(ct.shape[1]), ct.columns)
    plt.yticks(range(ct.shape[0]), ct.index)
    plt.xlabel("номер кластера")
    plt.ylabel("настоящая цифра")
    plt.title("Лучший алгоритм (%s): цифры по кластерам" % winner)
    savefig("fig9_crosstab_best.png")
    print("\nГотово. Графики и таблицы лежат в папке '%s'." % OUT_DIR)


if __name__ == "__main__":
    main()
