import numpy as np
import time
import random
import matplotlib.pyplot as plt
import sys
from tqdm import tqdm
from typing import Tuple, Dict


def funcao_W25(x0, y0):
    x = x0/250
    y = y0/250
    
    z = -x0 * np.sin(np.sqrt(np.abs(x0))) - y0 * np.sin(np.sqrt(np.abs(y0)))
    r1 = (y - x**2)**2 + (1 - x)**2
    rd = 1 + r1

    w23 = z / rd
    w25 = (x + y) * w23
    
    return w25

def grafico_funcao_W25(N):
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

class GeneticAlgorithm:
    def __init__(
        self,
        func: function,         # Função do problema
        pop_size: int,          # Tamanho de individuos na pop
        chrom_bits: int,        # Bits por variável X e Y
        lower: float,           # Menor valor do domínio
        upper: float,           # Maior valor do domínio
        crossover_rate: float,  # Taxa de cruzamento
        mutation_rate: float,   # Taxa de mutacao
        elitism: bool,          # Existencia de elitismo
        elitism_size: int,      # Tamanho da elite
        max_gens: int,          # Quant max de gerações
        patience: int,          # Paciencia
        max: bool,
        seed: int
    ):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        self.func = func
        self.pop_size = pop_size
        self.chrom_bits = chrom_bits
        self.total_bits = chrom_bits * 2 # X + Y
        self.lower = lower
        self.upper = upper
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elitism = elitism
        self.max_gens = max_gens
        self.patience = patience
        self.elitism_size = elitism_size
        self.max = max
        
        # Numero max de representações discretas
        self.levels = 2**chrom_bits - 1
    
    def init_population(self) -> np.ndarray:
        """Gera pop indEicial: Matriz de tamnaho (pop_size, total_bits)"""
        return np.random.randint(0, 2, size=(self.pop_size, self.total_bits), dtype=np.int8)
    
    def decode_individual(self,
                          indiv_bits: np.ndarray
                          ) -> Tuple[float, float]:
        """Decodificacao de individuo (array de chrom_bits) para (x,y) arrendondando a 3 casas decimais"""
        bx = indiv_bits[:self.chrom_bits]
        by = indiv_bits[self.chrom_bits:]
        
        ix = int("".join(bx.astype(str)), 2)
        iy = int("".join(by.astype(str)), 2)
        
        # mapeamento linear
        x = self.lower + (ix / self.levels) * (self.upper - self.lower)
        y = self.lower + (iy / self.levels) * (self.upper - self.lower)
        
        # arredonda para 3 decimais
        x = np.round(x, 3)
        y = np.round(y, 3)
        
        return x, y
    
    def evaluate_population(self,
                            population: np.ndarray
                            ) -> np.ndarray:
        """Avalia toda uma população e retorna os valores da função para cada indivíduo"""
        xs = np.zeros(self.pop_size)
        ys = np.zeros(self.pop_size)
        
        for i in range(self.pop_size):
            x, y = self.decode_individual(indiv_bits=population[i])
            xs[i] = x
            ys[i] = y
        
        Z = self.func(xs, ys)
        
        if self.max == True:
            return -Z
        else:
            return Z

    def roulette_selection(self,
                           objectives: np.ndarray) -> np.ndarray:
        """
        Realiza seleção por roleta
        
        Menor objetivo -> Maior probabilidade na roleta
        """
        # Transformação para fitness positiva: fitness = (max_obj - obj) + eps
        max_obj = np.max(objectives)
        fitness = (max_obj - objectives) + 1e-12
        
        # Probabilidade para cada individuo
        probs = fitness / np.sum(fitness)
        
        # Random choice da roleta
        chosen_indices = np.random.choice(self.pop_size, size=self.pop_size, replace = True, p = probs)
        
        return chosen_indices

    def crossover(self,
                  parent1: np.ndarray,
                  parent2: np.ndarray
                  ) -> Tuple[np.nndarray, np.ndarray]:
        """Realiza crossover de 1 ponto entre dois indivíduos"""
        if np.random.rand() < self.crossover_rate:
            pt = np.random.randint(1, self.total_bits)
            child1 = np.concatenate([parent1[:pt], parent2[pt:]])
            child2 = np.concatenate([parent2[:pt], parent1[pt:]])
            
            return child1, child2
        else:
            return parent1.copy(), parent2.copy()
        
    def mutate(self,
               individuo: np.ndarray
               ) -> np.ndarray:
        """Realiza mutação bitflip"""
        mask = np.random.rand(self.total_bits) < self.mutation_rate 
        
        individuo[mask] = 1 - individuo[mask]
        
        return individuo
    
    def run(self,
            verbose: bool = False
            ) -> Dict:
        """
        Executa uma run do AG
        
        Retorna um dicionário com resultados coletados
        """
        inicio = time.perf_counter()
               
        pop = self.init_population()
        evaluations = 0
        
        # objs = valor interno para minimização
        objs = self.evaluate_population(population=pop)
        evaluations += self.pop_size
        
        # valor real
        orig_objs = -objs if self.max else objs
        
        # Variáveis de histórico
        history_best = []
        history_all_points = []
        fitness_history = []
        history_coords = []

        # Armazena os pontos da população inicial
        pop_x = []
        pop_y = []
        for ind in pop:
            x, y = self.decode_individual(ind)
            pop_x.append(x)
            pop_y.append(y)
        
        # melhor internal
        best_idx = np.argmin(objs)
        best_internal = float(objs[best_idx])
        best_indiv = pop[best_idx].copy()
        
        # melhor real
        best_val = float(orig_objs[best_idx])
        
        # Historico inicial
        history_best.append(best_val)
        fitness_history.append(orig_objs.copy())
        history_all_points.append((np.array(pop_x), np.array(pop_y), objs.copy()))
        
        bx, by = self.decode_individual(best_indiv)
        history_coords = [(float(bx), float(by))]
        
        no_improve_count = 0
        
        for gen in range(1, self.max_gens + 1):
            # Seleção por roleta
            parents_idx = self.roulette_selection(objectives=objs)
            parent_pool = pop[parents_idx]
            
            # Criacao de nova pop via crossover + mutacao
            new_pop = np.zeros_like(pop)
            
            i = 0
            while i < self.pop_size:
                p1 = parent_pool[i]
                if i+1 < self.pop_size:
                    p2 = parent_pool[i+1]
                else:
                    # se ímpar escolhe outro aleatoriamente
                    p2 = parent_pool[np.random.randint(0, self.pop_size)]
            
                c1, c2 = self.crossover(parent1=p1, parent2=p2)
                
                # Mutação dos filhos
                c1 = self.mutate(individuo=c1)
                c2 = self.mutate(individuo=c2)
                
                new_pop[i] = c1
                if i+1 < self.pop_size:
                    new_pop[i+1] = c2
                
                i += 2
        
            # Elitismo
            if self.elitism:         
                # Indice dos melhores da pop atual      
                elites_idx = np.argsort(objs)[:self.elitism_size]
                elites = pop[elites_idx].copy()
                
                # Substitui as ult posicoes pelos elites
                insert_positions = np.arange(self.pop_size - self.elitism_size, self.pop_size)
                new_pop[insert_positions] = elites
            
            # Atualizacao da pop
            pop = new_pop
            
            # Avalicao interna
            objs = self.evaluate_population(population=pop)
            evaluations += self.pop_size
            
            # Avaliacao real
            orig_objs = -objs if self.max else objs
            
            # Aptidoes reais no historico
            fitness_history.append(orig_objs.copy())
            
            # Armazena TODOS os indivíduos avaliados nesta geração
            gen_x = []
            gen_y = []
            for ind in pop:
                x, y = self.decode_individual(ind)
                gen_x.append(x)
                gen_y.append(y)

            history_all_points.append((np.array(gen_x), np.array(gen_y), objs.copy()))
            
            # Atualização do melhor
            cur_best_idx = np.argmin(objs)
            cur_best_internal = float(objs[cur_best_idx])
            cur_best_orig = float(orig_objs[cur_best_idx])
            
            if cur_best_internal < best_internal:
                best_internal = cur_best_internal
                best_val = cur_best_orig
                best_indiv = pop[cur_best_idx].copy()
                no_improve_count = 0
            else:
                no_improve_count += 1
            
            # Registro nos históricos
            history_best.append(best_val)
            
            bx, by = self.decode_individual(indiv_bits=best_indiv)
            history_coords = [(float(bx), float(by))]
            
            # print(f"Geração {gen} finalizado | Melhor atual: {best_val}")
            
            # Criterio de convergencia
            if no_improve_count >= self.patience:
                converged_gen = gen
                if verbose:
                    print(f"Convergência detectada na geração {gen} (sem melhora por {self.patience} gerações).")
                break
        else:
            converged_gen = self.max_gens
            if verbose:
                print("Máximo de gerações atingido sem atingir critério de 'patience'.")
        
        # Valor final real
        best_x, best_y = self.decode_individual(indiv_bits=best_indiv)
        best_value = best_val
        
        tempo_final = time.perf_counter() - inicio
        
        result = {
            "best_x": float(best_x),
            "best_y": float(best_y),
            "best_value": float(best_value),
            "geracao_convergencia": converged_gen,
            "evaluations": evaluations,
            "history_best": history_best,
            "history_coords": history_coords,
            "fitness_history": fitness_history,
            "history_all_points": history_all_points,
            "population_final": pop,
            "tempo_execucao": tempo_final
        }
        
        return result
    
    def plot_convergence(self,
                         results: Dict,
                         show_mean: bool = True,
                         show_std: bool = True,
                         show_median: bool = False,
                         show_worst: bool = False
                         ) -> None:
        """Plota um gráfico de convergência com curvas opcionais"""
        history_best = np.asarray(results['history_best'], dtype=float)
        generations = np.arange(len(history_best))
        
        fh = results['fitness_history']
        pop_fitness_by_gen = [np.asarray(arr) for arr in fh]
        
        plt.figure(figsize=(10, 5))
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
        
        plt.xlabel('Geração')
        plt.ylabel('Valor da função W25')
        plt.title('Convergência do Algoritmo Genético')
        plt.grid(True, linestyle='--', alpha=0.4)
        plt.legend()
        plt.tight_layout()
        plt.show()        
        
    
    def plot_3d_w25(self,
                    results: Dict,
                    grid_points: int = 200,
                    elev: float = 45,
                    azim: float = 45
                    ) -> None:
        """Plota a superfície da função com todos os pontos encontrados das gerações"""
        xs = np.linspace(self.lower, self.upper, grid_points)
        ys = np.linspace(self.lower, self.upper, grid_points)
        X, Y = np.meshgrid(xs, ys)

        Z_flat = self.func(X.ravel(), Y.ravel())
        Z = Z_flat.reshape(X.shape)

        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')

        # Superfície da função
        surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8, linewidth=0)
        fig.colorbar(surf, shrink=0.5, aspect=12, pad=0.1)

        # Marca TODOS os pontos avaliados (todas as gerações)
        for (px, py, pz) in results['history_all_points']:
            ax.scatter(px, py, pz, color='red', s=10, alpha=0.5)

        # Trajetória do melhor por geração
        coords = results["history_coords"]
        vals = results["history_best"]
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
        """Plota a superfície da função com o caminho dos melhores pontos"""
        xs = np.linspace(self.lower, self.upper, grid_points)
        ys = np.linspace(self.lower, self.upper, grid_points)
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
        vals = results["history_best"]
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

    
def multiple_runs_ga(
                    ga_params: dict,
                    verbose: bool = False,
                    n_runs: int = 50
                    ) -> Dict:
    """Realiza n_runs do algoritmo genético e retorna dicionario de resultados"""
    inicio = time.perf_counter()
    results = []
    all_histories = []
    
    iterator = tqdm(range(n_runs), desc="Executando múltiplas runs")
    
    for i in iterator:
        if verbose:
            iterator.set_postfix(run=i+1)
        
        # Algoritmo genetico para cada run
        ga_run = GeneticAlgorithm(**ga_params)
        ga_run.seed = i+1
        
        res = ga_run.run(verbose=False)
        results.append(res)
        
        # Coletar history_best de cada run
        all_histories.append(res['history_best'])
        
    # Padding do historico para ter todos o mesmo tamanho
    max_len = max(len(h) for h in all_histories)
    padded_histories =[]
    for h in all_histories:
        if len(h) < max_len:
            h_padded = h + [h[-1]] * (max_len - len(h))
        else:
            h_padded = h
        padded_histories.append(h_padded)
    
    # Estatísticas
    tempo_final = time.perf_counter() - inicio
    gens = [r["geracao_convergencia"] for r in results]
    evals = [r["evaluations"] for r in results]
    best_vals = [r["best_value"] for r in results]
    best_xy = [(r["best_x"], r["best_y"]) for r in results]
    
    tempo_medio = 0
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
    """Plota a convergência agregada de múltiplas runs do GA"""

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

# Main
if __name__ == "__main__":
    original_stdout = sys.stdout
    
    # parâmetros
    ga_params = {
        "func": funcao_W25,
        "pop_size": 100,
        "chrom_bits": 16,
        "lower": -500.0,
        "upper": 500.0,
        "crossover_rate": 0.9,
        "mutation_rate": 1/32,
        "elitism": True,
        "elitism_size": 5,
        "max_gens": 500,
        "patience": 50,
        "seed": None,
        "max": 1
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
        case 0:
            grafico_funcao_W25(1000)
        
        case 1:
            # Executa uma run e mostra resultados
            ga = GeneticAlgorithm(**ga_params)
    
            inicio = time.perf_counter()
            result = ga.run(verbose=True)
            fim = time.perf_counter()
            
            tempo_total = fim - inicio
            
            if tempo_total > 60:
                print(f"Tempo de execução: {(tempo_total / 60):.2f} minutos e {(tempo_total % 60):.2f} segundos")
            else:
                print(f"Tempo de execução: {tempo_total:.2f} segundos")
            
            print(f"X = {result['best_x']:.3f}, Y = {result['best_y']:.3f}")
            print(f"Valor objetivo W25 = {result['best_value']:.3f}")
            print(f"Geração de convergência = {result['geracao_convergencia']}")
            print(f"Avaliações da função objetivo = {result['evaluations']}")
            
            # print(result['history_best'])
            
            ga.plot_convergence(results=result, show_median=True, show_worst=True)
            
            ga.plot_3d_w25(result, grid_points=40, elev=45, azim=45)
            
            ga.plot_3d_w25_melhores(results=result, grid_points=200, elev=45, azim=45)
        case 2:        
            # Execução de múltiplas runs
            summary = multiple_runs_ga(n_runs=n_runs, ga_params=ga_params, verbose=True)
            
            with open(f'genetico_log_{n_runs}_runs.txt', 'w') as f:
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
                print(ga_params)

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
