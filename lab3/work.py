# -*- coding: utf-8 -*-
"""Работа 3. Нестянутая матрица расстояний между кластерами.

Пример запуска: python rabota3_nestyanutaya_matrica.py
Зависимость: numpy (pip install numpy).
"""

import numpy as np


# Задача 1. Класс, принимающий матрицу расстояний и число итоговых кластеров.
class HierarchicalAgglomerativeClustering:
    """Агломеративная кластеризация с пятью правилами межкластерной дистанции."""

    METHODS = ("single", "complete", "average", "method1", "method2")

    def __init__(self, n_clusters=2, method="single"):
        if method not in self.METHODS:
            raise ValueError(f"Метод должен быть одним из: {self.METHODS}")
        self.n_clusters = n_clusters
        self.method = method

    # Проверяем форму, симметрию и допустимость исходной матрицы.
    @staticmethod
    def _validate_matrix(matrix):
        d = np.asarray(matrix, dtype=float)
        if d.ndim != 2 or d.shape[0] != d.shape[1]:
            raise ValueError("Матрица расстояний должна быть квадратной")
        if d.shape[0] == 0 or not np.all(np.isfinite(d)):
            raise ValueError("Матрица пуста или содержит бесконечные/нечисловые значения")
        if np.any(d < 0) or not np.allclose(d, d.T):
            raise ValueError("Расстояния неотрицательны, матрица симметрична")
        if not np.allclose(np.diag(d), 0):
            raise ValueError("На главной диагонали должны стоять нули")
        return d

    # Односвязный метод: минимальное расстояние между объектами кластеров.
    # Полносвязный метод: максимальное расстояние между объектами кластеров.
    # Метод среднего расстояния: среднее арифметическое всех попарных расстояний.
    # Метод 1: полусумма минимального и максимального расстояния.
    # Метод 2: медиана всех попарных расстояний.
    def _cluster_distance(self, a, b):
        pair_distances = self.distance_matrix_[np.ix_(a, b)].ravel()
        if self.method == "single":
            return float(np.min(pair_distances))
        if self.method == "complete":
            return float(np.max(pair_distances))
        if self.method == "average":
            return float(np.mean(pair_distances))
        if self.method == "method1":
            return float((np.min(pair_distances) + np.max(pair_distances)) / 2)
        return float(np.median(pair_distances))

    # Задание 1. Формируем НЕСТЯНУТУЮ матрицу размера n × n.
    # Между объектами одного кластера ставим 0, включая главную диагональ.
    # Для объектов разных кластеров повторяем межкластерное расстояние,
    # вычисленное выбранным методом по ИСХОДНОЙ матрице расстояний.
    def _expanded_distance_matrix(self, clusters):
        n = len(self.distance_matrix_)
        expanded = np.zeros((n, n), dtype=float)
        for i in range(len(clusters) - 1):
            for j in range(i + 1, len(clusters)):
                value = self._cluster_distance(clusters[i], clusters[j])
                expanded[np.ix_(clusters[i], clusters[j])] = value
                expanded[np.ix_(clusters[j], clusters[i])] = value
        return expanded

    # Задание 2. После каждого слияния выводим нестянутую матрицу 8 × 8
    # рядом со списком кластеров и их метками.
    @staticmethod
    def _print_matrix(matrix):
        for row in matrix:
            print("  ".join(f"{value:7.2f}" for value in row))

    def fit_predict(self, distance_matrix, verbose=True):
        self.distance_matrix_ = self._validate_matrix(distance_matrix)
        n = len(self.distance_matrix_)
        if not isinstance(self.n_clusters, (int, np.integer)) or not 1 <= self.n_clusters <= n:
            raise ValueError("n_clusters должно быть целым числом от 1 до числа наблюдений")
        clusters = [[i] for i in range(n)]
        self.history_ = []

        if verbose:
            print(f"\n{'=' * 66}\nМЕТОД: {self.method}; n_clusters={self.n_clusters}")
            print("Исходная матрица расстояний:")
            self._print_matrix(self.distance_matrix_)
            print("Нестянутая матрица до объединений равна исходной:")
            self._print_matrix(self._expanded_distance_matrix(clusters))

        # Находим пару ближайших кластеров и объединяем ее.
        while len(clusters) > self.n_clusters:
            best_distance = float("inf")
            best_pair = None
            for i in range(len(clusters) - 1):
                for j in range(i + 1, len(clusters)):
                    current = self._cluster_distance(clusters[i], clusters[j])
                    if current < best_distance - 1e-12:
                        best_distance, best_pair = current, (i, j)

            i, j = best_pair
            left, right = clusters[i].copy(), clusters[j].copy()
            clusters[i] = sorted(clusters[i] + clusters[j])
            clusters.pop(j)
            labels = np.empty(n, dtype=int)
            for index, cluster in enumerate(clusters):
                labels[cluster] = index

            next_distances = np.zeros((len(clusters), len(clusters)))
            for p in range(len(clusters)):
                for q in range(p + 1, len(clusters)):
                    next_distances[p, q] = next_distances[q, p] = self._cluster_distance(
                        clusters[p], clusters[q]
                    )
            expanded = self._expanded_distance_matrix(clusters)
            self.history_.append({
                "merged": (left, right), "distance": best_distance,
                "clusters": [c.copy() for c in clusters],
                "labels": labels.copy(), "distances": next_distances.copy(),
                "expanded": expanded.copy(),
            })
            if verbose:
                print(f"\nШаг {len(self.history_)}. Объединяются "
                      f"{[x + 1 for x in left]} и {[x + 1 for x in right]}")
                print(f"Минимальное расстояние: {best_distance:.2f}; "
                      f"индексы кластеров: ({i}, {j})")
                print("Метки объектов:", labels)
                print("Текущие кластеры:", [[x + 1 for x in c] for c in clusters])
                print("Обычная (стянутая) матрица расстояний между кластерами:")
                self._print_matrix(next_distances)
                print(f"НЕСТЯНУТАЯ матрица расстояний ({n} x {n}):")
                self._print_matrix(expanded)

        self.labels_ = np.empty(n, dtype=int)
        for index, cluster in enumerate(clusters):
            self.labels_[cluster] = index
        self.clusters_ = [c.copy() for c in clusters]
        if verbose:
            print("Итог:", [[x + 1 for x in c] for c in clusters])
        return self.labels_.copy()


# Данные для повторения эксперимента из работы 2: 8 исходных наблюдений.
# Матрица строится по координатам на числовой прямой: d(i,j)=|x_i-x_j|.
# Поэтому ее элементы легко проверить вручную.
POINTS = np.array([0, 1, 4, 7, 15, 16, 20, 24])
DISTANCE_MATRIX = np.abs(POINTS[:, None] - POINTS[None, :])


def main():
    # Выполняем проверку для всех пяти функций расстояния из задания 1.
    for method in HierarchicalAgglomerativeClustering.METHODS:
        model = HierarchicalAgglomerativeClustering(n_clusters=2, method=method)
        model.fit_predict(DISTANCE_MATRIX, verbose=True)


if __name__ == "__main__":
    main()
