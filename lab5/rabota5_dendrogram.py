# -*- coding: utf-8 -*-
"""Работа 5. Построение дендрограмм.
Зависимости: pip install numpy scipy matplotlib
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram


class HierarchicalAgglomerativeClustering:
    METHODS = ('single', 'complete', 'average', 'method1', 'method2')

    def __init__(self, n_clusters=1, method='single'):
        if method not in self.METHODS:
            raise ValueError(f'Метод должен быть одним из: {self.METHODS}')
        self.n_clusters = n_clusters
        self.method = method

    @staticmethod
    def _validate_matrix(matrix):
        d = np.asarray(matrix, dtype=float)
        if d.ndim != 2 or d.shape[0] != d.shape[1]:
            raise ValueError('Матрица должна быть квадратной')
        if len(d) == 0 or not np.all(np.isfinite(d)):
            raise ValueError('Матрица пуста или содержит недопустимые значения')
        if np.any(d < 0) or not np.allclose(d, d.T):
            raise ValueError('Матрица должна быть симметричной и неотрицательной')
        if not np.allclose(np.diag(d), 0):
            raise ValueError('На главной диагонали должны быть нули')
        return d

    def _cluster_distance(self, a, b):
        distances = self.distance_matrix_[np.ix_(a, b)].ravel()
        if self.method == 'single':
            return float(np.min(distances))
        if self.method == 'complete':
            return float(np.max(distances))
        if self.method == 'average':
            return float(np.mean(distances))
        if self.method == 'method1':
            return float((np.min(distances) + np.max(distances)) / 2)
        return float(np.median(distances))

    def fit_predict(self, distance_matrix, verbose=True):
        self.distance_matrix_ = self._validate_matrix(distance_matrix)
        n = len(self.distance_matrix_)
        if not isinstance(self.n_clusters, (int, np.integer)) or not 1 <= self.n_clusters <= n:
            raise ValueError('Недопустимое число кластеров')
        clusters = [[i] for i in range(n)]
        self.history_ = []
        while len(clusters) > self.n_clusters:
            best_distance = float('inf')
            best_pair = None
            for i in range(len(clusters) - 1):
                for j in range(i + 1, len(clusters)):
                    current = self._cluster_distance(clusters[i], clusters[j])
                    if current < best_distance - 1e-12:
                        best_distance, best_pair = current, (i, j)
            i, j = best_pair
            left, right = clusters[i].copy(), clusters[j].copy()
            clusters[i] = sorted(left + right)
            clusters.pop(j)
            self.history_.append({'merged': (left, right),
                                  'distance': best_distance,
                                  'clusters': [c.copy() for c in clusters]})
            if verbose:
                print(f'Шаг {len(self.history_)}: {[x+1 for x in left]} + '
                      f'{[x+1 for x in right]}, расстояние = {best_distance:.2f}')
        self.clusters_ = [c.copy() for c in clusters]
        self.labels_ = np.empty(n, dtype=int)
        for i, cluster in enumerate(clusters):
            self.labels_[cluster] = i
        return self.labels_.copy()

    def linkage_matrix(self):
        """Преобразуем историю слияний в матрицу Z для дендрограммы."""
        n = len(self.distance_matrix_)
        if n < 2 or len(self.history_) != n - 1:
            raise ValueError('Для дендрограммы нужно минимум 2 объекта и n_clusters=1')
        ids = {(i,): i for i in range(n)}
        rows = []
        for step, record in enumerate(self.history_):
            left, right = record['merged']
            a = ids.pop(tuple(sorted(left)))
            b = ids.pop(tuple(sorted(right)))
            merged = tuple(sorted(left + right))
            rows.append([a, b, record['distance'], len(merged)])
            ids[merged] = n + step
        return np.asarray(rows, dtype=float)


POINTS = np.array([0, 1, 4, 7, 15, 16, 20, 24])
DISTANCE_MATRIX = np.abs(POINTS[:, None] - POINTS[None, :])
NAMES = {'single': 'Односвязный метод', 'complete': 'Полносвязный метод',
         'average': 'Метод среднего расстояния',
         'method1': 'Метод 1: полусумма min и max',
         'method2': 'Метод 2: медиана расстояний'}


def main():
    fig, axes = plt.subplots(3, 2, figsize=(13, 12), layout='constrained')
    for ax, method in zip(axes.flat, HierarchicalAgglomerativeClustering.METHODS):
        print(f'\nМЕТОД: {method}')
        model = HierarchicalAgglomerativeClustering(n_clusters=1, method=method)
        model.fit_predict(DISTANCE_MATRIX)
        z = model.linkage_matrix()
        print('Матрица объединений Z:')
        print(z)
        print('Два кластера:', [[i+1 for i in c] for c in model.history_[-2]['clusters']])
        threshold = (z[-2, 2] + z[-1, 2]) / 2
        dendrogram(z, labels=[str(i+1) for i in range(len(POINTS))],
                   color_threshold=threshold, above_threshold_color='#333333', ax=ax)
        if z[-2, 2] < z[-1, 2] and np.all(np.diff(z[:, 2]) >= -1e-12):
            ax.axhline(threshold, linestyle='--', color='gray', linewidth=1)
        ax.set_title(NAMES[method])
        ax.set_xlabel('Номер объекта')
        ax.set_ylabel('Расстояние объединения')
        ax.set_ylim(0, 26)
        ax.grid(axis='y', alpha=.2)
    axes.flat[-1].axis('off')
    fig.suptitle('Лабораторная работа № 5. Дендрограммы', fontsize=17)
    path = Path(__file__).with_name('dendrograms.png')
    fig.savefig(path, dpi=180)
    print(f'\nГрафики сохранены: {path}')
    plt.show()


if __name__ == '__main__':
    main()
