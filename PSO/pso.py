import numpy as np
import time
import random
import matplotlib.pyplot as plt
import sys
from tqdm import tqdm
from typing import Tuple, Dict

def funcao_W25(x0, y0):
    """Função W25"""
    x = x0/250
    y = y0/250
    
    z = -x0 * np.sin(np.sqrt(np.abs(x0))) - y0 * np.sin(np.sqrt(np.abs(y0)))
    r1 = (y - x**2)**2 + (1 - x)**2
    rd = 1 + r1

    w23 = z / rd
    w25 = (x + y) * w23
    
    return w25

def grafico_funcao_W25(N):
    """Gera a superfície da função W25"""
    x_vals = np.linspace(-500, 500, N)
    y_vals = np.linspace(-500, 500, N)

    X, Y = np.meshgrid(x_vals, y_vals)

    W = funcao_W25(X, Y)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot_surface(X, Y, W, linewidth=0, antialiased=True)

    ax.set_title("Função W25")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("W25")

    plt.show()
    
class ParticleSwarmOptimizer:
    def __init__(
        self,
        func: function,                                             # Função a ser minimizada
        bounds: Tuple[Tuple[float, float], Tuple[float, float]],    # Limites X e Y da função
        n_particles: int,                                           # Número de Partículas
        max_iters: int,                                             # Número máximo de iterações
        w: float,                                                   # Fator de inércia
        c1: float,                                                  # Coeficiente cognitivo
        c2: float,                                                  # Coeficiente social
        vmax_fac: float,                                            # Fator de escala para velocidade
        patience: int,                                              # Paciência
        seed: int
        ):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        self.func = func
        (self.xmin, self.xmax), (self.ymin, self.ymax) = bounds
        self.n_particles = n_particles
        self.max_iters = max_iters
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.vmax_fac = vmax_fac
        self.patience = patience
        self.dim = 2
        
        span_x = self.xmax - self.xmin
        span_y = self.ymax - self.ymin
        self.vmax = np.array([vmax_fac * span_x, vmax_fac * span_y])
        
        # Containers iniciais
        self.pos = None
        self.vel = None
        self.pbest_pos = None
        self.pbest_val = None
        self.gbest_pos = None
        self.gbest_val = None
        
        # Metricas
        self.evaluations = 0
        self.history = []
    
    def init_swarm(self):
        """ Inicializa posições inicias """
        self.pos = np.zeros((self.n_particles, self.dim))
        self.pos[:, 0] = np.random.uniform(self.xmin, self.xmax, self.n_particles)
        self.pos[:, 1] = np.random.uniform(self.ymin, self.ymax, self.n_particles)
        
        # Velocidades inicias
        self.vel = np.random.uniform(
            low=-0.1 * (self.xmax - self.xmin),
            high=0.1 * (self.xmax - self.xmin),
            size=(self.n_particles, self.dim)
        )
        
        # pbest = posicoes iniciais
        self.pbest_pos = self.pos.copy()
        vals = np.array([self.func(px, py) for px, py in self.pos])
        self.evaluations = self.n_particles
        self.pbest_val = vals.copy()
        
        # gbest
        idx = int(np.argmin(self.pbest_val))
        self.gbest_pos = self.pbest_pos[idx].copy()
        self.gbest_val = float(self.pbest_val[idx])
        
        # Historico
        self.history = [self.gbest_val]
        self.fitness_history = [vals.copy()]
        self.history_coords = [tuple(self.gbest_pos.tolist())]
        self.history_all_points = [list(zip(self.pos[:, 0].tolist(), self.pos[:, 1].tolist(), vals.tolist()))]

    
    def step(self):
        """Uma iteração do PSO: atualiza velocidade, posicao, pbest e gbest"""
        r1 = np.random.rand(self.n_particles, self.dim)
        r2 = np.random.rand(self.n_particles, self.dim)
        
        self.vel = (
            self.w * self.vel +
            self.c1 * r1 * (self.pbest_pos - self.pos) +
            self.c2 * r2 * (self.gbest_pos - self.pos)
        )
        
        self.pos = self.pos + self.vel
        
        # Clip de posição
        self.pos[:, 0] = np.clip(self.pos[:, 0], self.xmin, self.xmax)
        self.pos[:, 1] = np.clip(self.pos[:, 1], self.ymin, self.ymax)
        
        # Avalicao
        vals = np.array([self.func(px, py) for px, py in self.pos])
        self.evaluations += self.n_particles
        
        # Atualizacao de pbest e gbest
        improved = vals < self.pbest_val
        if np.any(improved):
            self.pbest_pos[improved] = self.pos[improved]
            self.pbest_val[improved] = vals[improved]
            
        cur_idx = int(np.argmin(self.pbest_val))
        cur_val = float(self.pbest_val[cur_idx])
        
        if cur_val < self.gbest_val:
            self.gbest_val = cur_val
            self.gbest_pos = self.pbest_pos[cur_idx].copy()
        
        # Registrar no historico
        self.history.append(self.gbest_val)
        self.fitness_history.append(vals.copy())
        self.history_coords.append(tuple(self.gbest_pos.tolist()))
        self.history_all_points.append(list(zip(self.pos[:, 0].tolist(), self.pos[:, 1].tolist(), vals.tolist())))

    
    def run(self, verbose: bool = False) -> Dict:
        """Executa o PSO completo. Retorna dicionário de resultados"""
        t0 = time.perf_counter()
        self.init_swarm()
        
        no_improve = 0
        best_prev = self.gbest_val
        
        for it in range(1, self.max_iters + 1):
            self.step()
            
            if self.gbest_val < best_prev:
                best_prev = self.gbest_val
                no_improve = 0
            else:
                no_improve += 1
        
            if verbose and (it % 50 == 0 or no_improve == 0):
                print(f"Iteracao {it}/{self.max_iters}  gbest = {self.gbest_val:.6f}  evals = {self.evaluations}")

            # Critério de convergencia
            if no_improve >= self.patience:
                converged_iter = it
                if verbose:
                    print(f"Convergência detectada na iteração {it} (sem melhora por {self.patience} iterações).")
                break
        else:
            converged_iter = self.max_iters
            if verbose:
                print("Máximo de iterações atingido")
        
        tempo_total = time.perf_counter() - t0
        
        result = {
            "best_x": float(self.gbest_pos[0]),
            "best_y": float(self.gbest_pos[1]),
            "best_value": float(self.gbest_val),
            "generations": converged_iter,
            "evaluations": self.evaluations,
            "history": self.history,                                            # melhor por iteração
            "fitness_history": [arr.copy() for arr in self.fitness_history],    # fitness de toda a pop por iteração
            "history_coords": list(self.history_coords),                        # coordenadas do gbest por iteração
            "history_all_points": list(self.history_all_points),                # todos os pontos avaliados por iteração
            "tempo_execucao": tempo_total
        }
        return result
    
    def plot_convergence(self,
                        results: Dict,
                        show_mean: bool = True,
                        show_std: bool = True,
                        show_median: bool = False,
                        show_worst: bool = False
                        ) -> None:
        """Plota a curva de convergência."""
        history_best = np.asarray(results['history'], dtype=float)
        generations = np.arange(len(history_best))
        
        fh = results['fitness_history']
        pop_fitness_by_gen = [np.asarray(arr) for arr in fh]
        
        plt.figure(figsize=(10,5))
        plt.plot(generations, history_best, label='Melhor por geração', linewidth=2, color='black')
        
        means = np.array([np.mean(arr) for arr in pop_fitness_by_gen], dtype=float)
        stds = np.array([np.std(arr, ddof=0) for arr in pop_fitness_by_gen], dtype=float)
        medians = np.array([np.median(arr) for arr in pop_fitness_by_gen], dtype=float)
        worsts = np.array([np.max(arr) for arr in pop_fitness_by_gen], dtype=float)
        
        if show_mean:
            plt.plot(generations, means, label='Média da população', linestyle='--', linewidth=1.5, color='tab:blue')
            
        if show_std and show_mean:
            upper = means + stds
            lower = means - stds
            plt.fill_between(generations, lower, upper, color='tab:blue', alpha=0.18,
                             label=r'$\pm 1\, \sigma$ (desvio-padrão)')
            
        if show_median:
            plt.plot(generations, medians, label='Mediana da população', linestyle=':', color='tab:orange')
            
        if show_worst:
            plt.plot(generations, worsts, label='Pior da população', linestyle='-.', linewidth=1.2, color='tab:red', alpha=0.9)
        
        plt.xlabel('Iteração')
        plt.ylabel('Valor da função W25')
        plt.title('Convergência do Algoritmo PSO')
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.legend()
        plt.tight_layout()
        plt.show()   
        
    def plot_3d_w25(self, 
                    results: Dict, 
                    grid_points: int = 200, 
                    elev: float = 45, 
                    azim: float = 45,
                    max_points_to_plot: int = 2000,
                    sample_seed: int = 0
                    ) -> None:
        """Plota superfície da função com todos pontos encontrados"""
        xs = np.linspace(self.xmin, self.xmax, grid_points)
        ys = np.linspace(self.ymin, self.ymax, grid_points)
        X, Y = np.meshgrid(xs, ys)

        Z_flat = self.func(X.ravel(), Y.ravel())
        Z = Z_flat.reshape(X.shape)

        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')

        # Superfície da função
        surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8, linewidth=0)
        fig.colorbar(surf, shrink=0.5, aspect=12, pad=0.1)

        # history_all_points é uma lista de listas: cada elemento é a lista de (x,y,z) de UMA iteração
        all_pts_nested = results.get('history_all_points', None)
        all_pts = []
        for gen_pts in all_pts_nested:
            for pt in gen_pts:
                px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
                all_pts.append((px, py, pz))

            total_points = len(all_pts)
            
            sampled = all_pts

            # plot dos pontos amostrados
            xs_pts = [p[0] for p in sampled]
            ys_pts = [p[1] for p in sampled]
            zs_pts = [p[2] for p in sampled]
            ax.scatter(xs_pts, ys_pts, zs_pts, color='red', s=8, alpha=0.45)


        # Trajetória do melhor por geração
        coords = results["history_coords"]
        vals = results["history"]
        hx = np.array([c[0] for c in coords])
        hy = np.array([c[1] for c in coords])
        hz = np.array(vals)

        ax.plot(hx, hy, hz, color='black', linewidth=2, label="Melhor por geração")
        ax.scatter([results['best_x']], [results['best_y']], [results['best_value']],
                marker='X', s=80, color='black')

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("f(x,y)")
        ax.set_title("Superfície da função com TODOS os pontos avaliados")
        ax.view_init(elev=elev, azim=azim)
        ax.legend()
        plt.tight_layout()
        plt.show()
        
    def plot_3d_w25_melhores(self,
                             results: Dict,
                             grid_points: int = 200,
                             elev: float = 45,
                             azim: float = 45
                             ) -> None:
        """Plota a superfície da função com os melhores pontos encontrados"""
        xs = np.linspace(self.xmin, self.xmax, grid_points)
        ys = np.linspace(self.ymin, self.ymax, grid_points)
        X, Y = np.meshgrid(xs, ys)

        Z_flat = self.func(X.ravel(), Y.ravel())
        Z = Z_flat.reshape(X.shape)

        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')

        # Superfície da função
        surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.5, linewidth=0)
        fig.colorbar(surf, shrink=0.5, aspect=12, pad=0.1)

        # Melhor por geração
        coords = results["history_coords"]
        vals = results["history"]
        hx = np.array([c[0] for c in coords], dtype=float)
        hy = np.array([c[1] for c in coords], dtype=float)
        hz = np.array(vals, dtype=float)
        
        # Scatter dos melhores pontos
        sc = ax.scatter(hx, hy, hz, s=45, depthshade=True, label="Melhor por geração")
        
        # Linha conectando os melhores
        line_objs = ax.plot(hx, hy, hz, color='black', linewidth=1.8, label="Trajetória dos melhores")
        
        # Destaque do melhor
        ax.scatter([results['best_x']], [results['best_y']], [results['best_value']],
                   marker='X', s=200, color='black', label='Melhor final')
        
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("f(x,y)")
        ax.set_title("Superfície da função - Melhores por geração")
        ax.view_init(elev=elev, azim=azim)

        ax.legend()
        plt.tight_layout()
        plt.show()
        

def multiple_runs_pso(
    pso_params: dict,
    verbose: bool = False,
    n_runs: int=50
) -> Dict:
    """Realiza n_runs do algoritmo PSO e retorna dicionário de resultados"""
    inicio = time.perf_counter()
    
    results = []
    all_histories = []
    
    iterator = tqdm(range(n_runs), desc='Executando múltiplas runs')
    
    for i in iterator:
        if verbose:
            iterator.set_postfix(run=i+1)
        
        # Preparar parâmetros por run (seed diferentes)
        pso_run = ParticleSwarmOptimizer(**pso_params)
        pso_run.seed = i+1
        
        # Resultado
        res = pso_run.run(verbose=False)
        results.append(res)
        
        # Coleta de histórico
        all_histories.append(res.get('history', []))
    
    max_len = max(len(h) for h in all_histories)
    padded_histories = []
    for h in all_histories:
        if len(h) < max_len:
            h_padded = h + [h[-1]] * (max_len - len(h))
        else:
            h_padded = h
        padded_histories.append(h_padded)
    
    # Estatísticas
    tempo_final = time.perf_counter() - inicio
    gens = [r['generations'] for r in results]
    evals = [r['evaluations'] for r in results]
    best_vals = [r['best_value'] for r in results]
    best_xy = [(r['best_x'], r['best_y']) for r in results]
    
    # Tempo médio
    tempo_medio = 0.0
    for r in results:
        tempo_medio += r['tempo_execucao']
    tempo_medio = tempo_medio / n_runs
    
    # Melhor global
    global_best_val = np.min(best_vals)
    global_best_indices = [i for i, v in enumerate(best_vals) if np.isclose(v, global_best_val, atol=1e-9)]
    frequency_global_best = len(global_best_indices) / n_runs

    summary = {
        "n_runs": n_runs,
        "generations_list": gens,
        "evaluations_list": evals,
        "best_values_list": best_vals,
        "best_xy_list": best_xy,
        "global_best_value": float(global_best_val),
        "global_best_frequency": frequency_global_best,
        "tempo_medio": tempo_medio,
        "tempo_total": tempo_final,
        "results": results,
        "all_histories_padded": padded_histories
    }

    return summary

def plot_convergence_multiple(
    summary: Dict,
    show_individual: bool = True,
    show_mean: bool = True,
    show_std: bool = True,
    show_median: bool = True,
    show_best_worst: bool = True,
    individual_alpha: float = 0.18,
    figsize: Tuple[int, int] = (10, 5)
) -> None:
    """Plota a convergência agregada de múltiplas runs do PSO"""

    histories = [np.asarray(h, dtype=float) for h in summary['all_histories_padded']]
    
    # converter para array (n_runs, n_gens)
    H = np.vstack(histories)
    n_runs, n_gens = H.shape

    gens = np.arange(n_gens)

    # estatísticas por geração
    mean_curve = np.nanmean(H, axis=0)
    std_curve = np.nanstd(H, axis=0, ddof=0)
    median_curve = np.nanmedian(H, axis=0)
    best_curve = np.nanmin(H, axis=0)   # melhor entre runs por geração (menor valor)
    worst_curve = np.nanmax(H, axis=0)  # pior entre runs por geração

    # --- plot ---
    plt.figure(figsize=figsize)

    # curvas individuais (faint)
    if show_individual:
        for i in range(n_runs):
            plt.plot(gens, H[i], linewidth=1.0, alpha=individual_alpha, label='_nolegend_')

    # Melhor trajetória observada entre todas as runs:
    plt.plot(gens, best_curve, color='black', linewidth=2.0, label='Melhor entre runs (por iteração)')

    # média e banda ±1σ
    if show_mean:
        plt.plot(gens, mean_curve, linestyle='--', linewidth=1.6, label='Média entre runs')
        if show_std:
            upper = mean_curve + std_curve
            lower = mean_curve - std_curve
            plt.fill_between(gens, lower, upper, alpha=0.22, label=r'$\pm 1\sigma$ (desvio-padrão)')

    # mediana
    if show_median:
        plt.plot(gens, median_curve, linestyle=':', linewidth=1.4, label='Mediana entre runs')

    # pior entre runs
    if show_best_worst:
        plt.plot(gens, worst_curve, linestyle='-.', linewidth=1.2, label='Pior entre runs')

    plt.xlabel('Iteração')
    plt.ylabel('Melhor valor da função objetivo')
    plt.title(f'Convergência agregada ({n_runs} runs)')
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    original_stdout = sys.stdout

    pso_kwargs = {
        "func": funcao_W25,
        "bounds": ((-500.0, 500.0), (-500.0, 500.0)),
        "n_particles": 50,
        "max_iters": 500,
        "w": 0.7,
        "c1": 1.5,
        "c2": 1.5,
        "vmax_fac": 0.2,
        "patience": 50,
        "seed": None
    }

    if len(sys.argv) >= 2:
        versao = int(sys.argv[1])
    else:
        versao = 1
    
    if len(sys.argv) == 3:
        n_runs = int(sys.argv[2])
    else:
        n_runs = 50

    match versao:
        case 1:
            pso = ParticleSwarmOptimizer(**pso_kwargs)
            
            res = pso.run(verbose=True)
            print("Melhor posição (x, y):", res["best_x"], res["best_y"])
            print("Melhor valor:", res["best_value"])
            print("Avaliações:", res["evaluations"])
            print("Tempo (s):", res["tempo_execucao"])
            
            pso.plot_convergence(results=res, show_mean=True, show_median=True, show_std=True, show_worst=True)
            pso.plot_3d_w25(results=res)
            pso.plot_3d_w25_melhores(results=res)
        
        case 2:
            summary = multiple_runs_pso(pso_params=pso_kwargs, verbose=True, n_runs=n_runs)
            
            with open(f'pso_log_{n_runs}_runs.txt', 'w') as f:
                sys.stdout = f
                
                print("RESUMO DE MÚLTIPLA RUNS:")
                
                print(f"Quantidade de runs: {summary['n_runs']}")
                
                # Melhor valor global e frequencia
                print("\nMelhor valor global entre repetições = {:.3f}".format(summary['global_best_value']))
                print("Frequência de ocorrência desse melhor valor = {:.1f}%".format(summary['global_best_frequency'] * 100))
                
                # Coordenada do melhor valor global
                global_best_index = summary["best_values_list"].index(summary["global_best_value"])
                best_x, best_y = summary["best_xy_list"][global_best_index]
                print(f"Coordenadas do melhor valor global (X, Y): ({best_x:.3f}, {best_y:.3f})")
                
                # Tempos
                if summary['tempo_medio'] > 60:
                    print(f"Tempo médio de execução para cada run = {(summary['tempo_medio']/60):.0f} minutos e {summary['tempo_medio']%60:.0f} segundos")
                else:
                    print(f"Tempo médio de execução para cada run = {summary['tempo_medio']:.0f} segundos")
                    
                if summary['tempo_total'] > 60:
                    print(f"Tempo_total de execução = {(summary['tempo_total']/60):.0f} minutos e {summary['tempo_total']%60:.0f} segundos")
                else:
                    print(f"Tempo_total de execução = {summary['tempo_total']:.0f} segundos")
                    
                print("\nPARAMETROS\n")
                print(pso_kwargs)
                
                plot_convergence_multiple(summary=summary,
                                        show_best_worst=1,
                                        show_median=1,
                                        show_individual=1,
                                        show_mean=1,
                                        show_std=1)
                
                plot_convergence_multiple(summary=summary,
                                        show_best_worst=0,
                                        show_median=0,
                                        show_individual=1,
                                        show_mean=0,
                                        show_std=0)
                
                plot_convergence_multiple(summary=summary,
                                        show_best_worst=0,
                                        show_median=0,
                                        show_individual=0,
                                        show_mean=1,
                                        show_std=1)
                
                sys.stdout = original_stdout