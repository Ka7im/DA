# -*- coding: utf-8 -*-
"""Лабораторная № 6. Интерфейс иерархической кластеризации.
Запуск: python rabota6_interface.py
Зависимости: pip install numpy scipy matplotlib
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import dendrogram
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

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


METRICS = {'Евклидово': 'euclidean', 'Манхэттенское': 'cityblock', 'Чебышёва': 'chebyshev',
           'Хэмминга (доля несовпадающих признаков)': 'hamming'}
METHODS = {'Односвязный': 'single', 'Полносвязный': 'complete',
           'Среднее расстояние': 'average', 'Метод 1 (полусумма min и max)': 'method1',
           'Метод 2 (медиана расстояний)': 'method2'}
EXAMPLE = np.array([0, 1, 4, 7, 15, 16, 20, 24], dtype=float).reshape(-1, 1)


def load_data(path):
    """Строка — объект, столбец — числовой признак. Заголовок необязателен."""
    for encoding in ('utf-8-sig', 'cp1251'):
        try:
            text = Path(path).read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError('Не удалось прочитать кодировку файла')
    lines = [s.strip() for s in text.splitlines() if s.strip() and not s.lstrip().startswith('#')]
    if not lines:
        raise ValueError('Файл пуст')
    delimiter = next((d for d in (';', '\t', ',') if d in lines[0]), None)
    def split(line):
        return line.split(delimiter) if delimiter else line.split()
    def number(s):
        return float(s.strip().replace(',', '.') if delimiter != ',' else s.strip())
    rows = [split(s) for s in lines]
    # Заголовок допускается, только если все его поля нечисловые.
    def numeric(s):
        try:
            number(s)
            return True
        except ValueError:
            return False
    if all(not numeric(s) for s in rows[0]):
        rows = rows[1:]
    if len(rows) < 2 or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError('Нужно не менее двух объектов с одинаковым числом признаков')
    data = np.array([[number(s) for s in r] for r in rows], dtype=float)
    if not np.all(np.isfinite(data)):
        raise ValueError('Данные должны быть конечными числами')
    return data


def calculate(data, metric, method, k):
    n = len(data)
    if not 1 <= k <= n or n < 2:
        raise ValueError('Число кластеров должно быть от 1 до числа объектов (не менее 2 объектов)')
    d = squareform(pdist(data, metric=metric))
    model = HierarchicalAgglomerativeClustering(n_clusters=1, method=method)
    model.fit_predict(d, verbose=False)
    z = model.linkage_matrix()
    # Лаб. 3–4: нестянутая матрица и разность для выбранного разбиения.
    clusters = [[i] for i in range(n)] if k == n else model.history_[n-k-1]['clusters']
    expanded = np.zeros_like(d)
    for i, a in enumerate(clusters):
        for b in clusters[i+1:]:
            value = model._cluster_distance(a, b)
            expanded[np.ix_(a,b)] = expanded[np.ix_(b,a)] = value
    # Методичка, 2.6: расстояние первого общего слияния каждой пары.
    ultra = np.zeros_like(d)
    for record in model.history_:
        a, b = record['merged']
        ultra[np.ix_(a,b)] = ultra[np.ix_(b,a)] = record['distance']
    idx = np.triu_indices(n, 1)
    x, y = d[idx], ultra[idx]
    error = np.abs(x-y)
    # 2.7: относительный максимум, сумма по упорядоченным парам / N,
    # VAF = 1 - SSE/SST. Нулевые знаменатели обрабатываем явно.
    maximum = None if np.any((x == 0) & (error != 0)) else (float(np.max(error[x != 0]/x[x != 0])) if np.any(x != 0) else None)
    total = 2 * float(np.mean(error))
    denom = np.sum((x-x.mean())**2)
    vaf = None if denom == 0 else float(1-np.sum(error**2)/denom)
    return dict(d=d, expanded=expanded, difference=d-expanded, ultra=ultra,
                ultra_difference=d-ultra, z=z, clusters=clusters, model=model,
                maximum=maximum, total=total, vaf=vaf,
                monotonic=bool(np.all(np.diff(z[:,2]) >= -1e-12)))


class Application:
    def __init__(self, root):
        self.root = root
        root.title('Лабораторная работа № 6 — Иерархическая кластеризация')
        root.geometry('1250x820')
        root.minsize(850, 600)
        self.data = EXAMPLE.copy()
        self.result = None
        self.metric = tk.StringVar(value=next(iter(METRICS)))
        self.method = tk.StringVar(value=next(iter(METHODS)))
        self.k = tk.StringVar(value='2')
        self.status = tk.StringVar(value='')
        self.source = tk.StringVar(value='Пример из лабораторных № 2–5')
        style = ttk.Style(root)
        if 'clam' in style.theme_names():
            style.theme_use('clam')
        style.configure('TButton', padding=6)
        style.configure('Treeview', rowheight=25)
        style.configure('Title.TLabel', font=('TkDefaultFont', 15, 'bold'))
        ttk.Label(root, text='Иерархическая кластеризация', style='Title.TLabel').pack(anchor='w', padx=16, pady=(12,5))
        pane = ttk.Panedwindow(root, orient='horizontal')
        pane.pack(fill='both', expand=True, padx=12, pady=8)
        left = ttk.Frame(pane, padding=8); right = ttk.Frame(pane, padding=8)
        pane.add(left, weight=1); pane.add(right, weight=4)
        ttk.Button(left, text='Загрузить данные…', command=self.open_file).pack(fill='x')
        ttk.Button(left, text='Загрузить учебный пример', command=self.example).pack(fill='x', pady=5)
        ttk.Label(left, textvariable=self.source, wraplength=240).pack(anchor='w', pady=5)
        ttk.Label(left, text='Исходные данные').pack(anchor='w')
        self.data_table = self.make_table(left)
        controls = ttk.LabelFrame(right, text='Параметры кластеризации', padding=10)
        controls.pack(fill='x')
        controls.columnconfigure(1, weight=1)
        for row, (label, var, values) in enumerate([
                ('Расстояние между наблюдениями', self.metric, list(METRICS)),
                ('Расстояние между кластерами', self.method, list(METHODS))]):
            ttk.Label(controls, text=label).grid(row=row, column=0, sticky='w', padx=(0,12), pady=4)
            ttk.Combobox(controls, textvariable=var, values=values, state='readonly').grid(row=row,column=1,sticky='ew',pady=4)
        ttk.Label(controls, text='Количество кластеров').grid(row=2,column=0,sticky='w')
        self.spin = ttk.Spinbox(controls, from_=1, to=len(self.data), textvariable=self.k, width=8)
        self.spin.grid(row=2,column=1,sticky='w')
        ttk.Button(controls, text='Кластеризация', command=self.run).grid(row=3,column=0,columnspan=2,sticky='ew',pady=(8,0))
        self.tabs = ttk.Notebook(right); self.tabs.pack(fill='both',expand=True,pady=8)
        graph = ttk.Frame(self.tabs); self.tabs.add(graph,text='Дендрограмма')
        self.fig = Figure(figsize=(7,4), dpi=100, layout='constrained')
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=graph)
        toolbar = NavigationToolbar2Tk(self.canvas, graph, pack_toolbar=False)
        toolbar.update(); toolbar.pack(side='bottom',fill='x')
        self.canvas.get_tk_widget().pack(fill='both',expand=True)
        mat = ttk.Frame(self.tabs,padding=6); self.tabs.add(mat,text='Матрицы')
        self.matrix_names = {'Исходная D':'d','Нестянутая (лаб. 3)':'expanded','Разность (лаб. 4)':'difference',
                             'Матрица объединений Z':'z'}
        self.matrix_choice = tk.StringVar(value=next(iter(self.matrix_names)))
        cb=ttk.Combobox(mat,textvariable=self.matrix_choice,values=list(self.matrix_names),state='readonly')
        cb.pack(fill='x',pady=4); cb.bind('<<ComboboxSelected>>',lambda e:self.show_matrix())
        step_bar = ttk.Frame(mat)
        step_bar.pack(fill='x', pady=4)
        self.matrix_prev = ttk.Button(step_bar, text='← Назад', command=lambda: self.move_matrix_step(-1))
        self.matrix_prev.pack(side='left')
        ttk.Label(step_bar, text='Шаг:').pack(side='left', padx=(10, 4))
        self.matrix_step = tk.StringVar(value='0')
        self.matrix_step_box = ttk.Combobox(step_bar, textvariable=self.matrix_step, width=7, state='disabled')
        self.matrix_step_box.pack(side='left')
        self.matrix_step_box.bind('<<ComboboxSelected>>', lambda e: self.show_matrix())
        self.matrix_next = ttk.Button(step_bar, text='Вперёд →', command=lambda: self.move_matrix_step(1))
        self.matrix_next.pack(side='left', padx=8)
        self.matrix_step_info = tk.StringVar(value='')
        ttk.Label(mat, textvariable=self.matrix_step_info, wraplength=700).pack(anchor='w', pady=4)
        self.matrix_table=self.make_table(mat)
        hist=ttk.Frame(self.tabs,padding=6); self.tabs.add(hist,text='Шаги объединения')
        self.history_table=self.make_table(hist)
        ttk.Label(root,textvariable=self.status,relief='sunken',anchor='w').pack(fill='x',side='bottom')
        self.set_data(self.data, self.source.get()); self.run()

    @staticmethod
    def make_table(parent):
        frame=ttk.Frame(parent); frame.pack(fill='both',expand=True)
        tree=ttk.Treeview(frame,show='headings')
        sy=ttk.Scrollbar(frame,orient='vertical',command=tree.yview)
        sx=ttk.Scrollbar(frame,orient='horizontal',command=tree.xview)
        tree.configure(yscrollcommand=sy.set,xscrollcommand=sx.set)
        tree.grid(row=0,column=0,sticky='nsew'); sy.grid(row=0,column=1,sticky='ns'); sx.grid(row=1,column=0,sticky='ew')
        frame.rowconfigure(0,weight=1); frame.columnconfigure(0,weight=1)
        return tree

    @staticmethod
    def fill_table(tree, headers, rows):
        tree.delete(*tree.get_children())
        cols=[str(i) for i in range(len(headers))]; tree.configure(columns=cols)
        for c,h in zip(cols,headers):
            tree.heading(c,text=h); tree.column(c,width=max(70,min(240,len(h)*9)),anchor='center',stretch=False)
        for row in rows:
            tree.insert('', 'end',values=list(row))

    def set_data(self,data,name):
        self.data=data; self.source.set(name); self.spin.configure(to=len(data)); self.k.set(str(min(2,len(data))))
        self.fill_table(self.data_table,['№']+[f'X{i+1}' for i in range(data.shape[1])],
                        ([i+1]+[f'{x:g}' for x in row] for i,row in enumerate(data)))
        self.result=None
        self.matrix_step.set('0')
        self.matrix_step_box.configure(values=(), state='disabled')
        self.matrix_prev.configure(state='disabled')
        self.matrix_next.configure(state='disabled')
        self.matrix_step_info.set('Нажмите «Кластеризация» для просмотра шагов')
        self.ax.clear(); self.ax.set_title('Нажмите «Кластеризация»'); self.canvas.draw()
        for tree in (self.matrix_table,self.history_table): tree.delete(*tree.get_children())
        self.status.set(f'Объектов: {len(data)} | Признаков: {data.shape[1]}')

    def example(self):
        self.set_data(EXAMPLE.copy(),'Пример из лабораторных № 2–5')

    def open_file(self):
        path=filedialog.askopenfilename(filetypes=[('Числовые данные','*.csv *.txt *.tsv'),('Все файлы','*')])
        if path:
            try: self.set_data(load_data(path),Path(path).name)
            except (ValueError,OSError) as exc: messagebox.showerror('Ошибка загрузки',str(exc))

    def run(self):
        try:
            k=int(self.k.get()); n=len(self.data)
            self.result=calculate(self.data,METRICS[self.metric.get()],METHODS[self.method.get()],k)
            r=self.result; z=r['z']; self.ax.clear()
            # Цвета задаются по фактическому составу кластеров, даже при равных высотах.
            membership={i:j for j,c in enumerate(r['clusters']) for i in c}
            node_sets={i:{membership[i]} for i in range(n)}
            for i,(a,b,_,_) in enumerate(z): node_sets[n+i]=node_sets[int(a)]|node_sets[int(b)]
            def color(node):
                s=node_sets[node]
                return f'C{next(iter(s))%10}' if len(s)==1 else '#444444'
            dendrogram(z,labels=[str(i+1) for i in range(n)],ax=self.ax,link_color_func=color,leaf_rotation=90 if n>25 else 0)
            if 1<k<n and r['monotonic'] and z[n-k-1,2]<z[n-k,2]:
                self.ax.axhline((z[n-k-1,2]+z[n-k,2])/2,ls='--',color='gray')
            self.ax.set(title=self.method.get(),xlabel='Номер объекта',ylabel='Расстояние объединения'); self.ax.grid(axis='y',alpha=.2); self.canvas.draw()
            self.fill_table(self.history_table,['Шаг','Кластер A','Кластер B','Расстояние','Объектов'],
                            ([i+1,', '.join(str(x+1) for x in h['merged'][0]),', '.join(str(x+1) for x in h['merged'][1]),f"{h['distance']:.6g}",sum(map(len,h['merged']))] for i,h in enumerate(r['model'].history_)))
            self.matrix_step_box.configure(values=tuple(range(n)), state='readonly')
            self.matrix_step.set(str(n-k))
            self.show_matrix(); self.tabs.select(0); self.status.set('Кластеризация завершена | '+self.metric.get()+' | '+self.method.get())
        except (ValueError,OverflowError) as exc: messagebox.showerror('Ошибка кластеризации',str(exc))

    def move_matrix_step(self, delta):
        if self.result is None:
            return
        last = len(self.result['z'])
        self.matrix_step.set(str(max(0, min(last, int(self.matrix_step.get()) + delta))))
        self.show_matrix()

    def show_matrix(self):
        if self.result is None:
            return
        r = self.result
        step = int(self.matrix_step.get())
        n = len(r['d'])
        clusters = [[i] for i in range(n)] if step == 0 else r['model'].history_[step-1]['clusters']
        key = self.matrix_names[self.matrix_choice.get()]
        if key == 'd':
            m = r['d']
        elif key == 'z':
            m = r['z'][:step]
        else:
            expanded = np.zeros_like(r['d'])
            for i, a in enumerate(clusters):
                for b in clusters[i+1:]:
                    value = r['model']._cluster_distance(a, b)
                    expanded[np.ix_(a, b)] = expanded[np.ix_(b, a)] = value
            m = expanded if key == 'expanded' else r['d'] - expanded
        self.matrix_prev.configure(state='normal' if step > 0 else 'disabled')
        self.matrix_next.configure(state='normal' if step < n-1 else 'disabled')
        info = f'Шаг {step} из {n-1} | Кластеров: {len(clusters)}'
        if step == 0:
            info += ' | До первого объединения'
        else:
            record = r['model'].history_[step-1]
            left, right = record['merged']
            info += f" | Объединены {[i+1 for i in left]} и {[i+1 for i in right]}, расстояние: {record['distance']:.6g}"
        if key == 'd':
            info += '\nИсходная матрица одинакова на всех шагах.'
        elif key == 'z':
            info += '\nПоказаны объединения до выбранного шага включительно.'
        self.matrix_step_info.set(info)
        headers=['Шаг','ID A','ID B','Высота','Размер'] if key=='z' else ['№']+[str(i+1) for i in range(n)]
        self.fill_table(self.matrix_table,headers,([i+1]+[f'{x:.6g}' for x in row] for i,row in enumerate(m)))


def main():
    root=tk.Tk(); Application(root); root.mainloop()


if __name__=='__main__':
    main()
