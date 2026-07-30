"""
Graph dataset utilities.
Generates synthetic graphs (ER, BA, WS) and loads SNAP real datasets.
Also provides target node selection strategies.
"""

import networkx as nx
import numpy as np
import os
import random
import urllib.request
import gzip
import shutil
from typing import List, Tuple, Optional, Dict



def generate_erdos_renyi(n: int, p: float, seed: int = None) -> nx.Graph:
    """Erdős–Rényi random graph G(n, p)."""
    G = nx.erdos_renyi_graph(n, p, seed=seed)
    # Ensure connected
    while not nx.is_connected(G):
        G = nx.erdos_renyi_graph(n, p, seed=seed + 1 if seed else None)
        if seed:
            seed += 1
    return G


def generate_barabasi_albert(n: int, m: int = 2, seed: int = None) -> nx.Graph:
    """Barabási–Albert preferential attachment graph."""
    return nx.barabasi_albert_graph(n, m, seed=seed)


def generate_watts_strogatz(n: int, k: int = 4, p: float = 0.1, seed: int = None) -> nx.Graph:
    """Watts–Strogatz small-world graph."""
    G = nx.watts_strogatz_graph(n, k, p, seed=seed)
    while not nx.is_connected(G):
        G = nx.watts_strogatz_graph(n, k, p + 0.05, seed=seed)
        p += 0.05
    return G


def generate_graph_collection(
    graph_type: str,
    sizes: List[int],
    n_per_size: int = 10,
    seed_base: int = 42,
    **kwargs,
) -> List[Tuple[nx.Graph, str]]:
    """Generate a collection of graphs of a given type."""
    graphs = []
    for n in sizes:
        for i in range(n_per_size):
            seed = seed_base + n * 1000 + i
            if graph_type == "ER":
                p = kwargs.get("p", max(0.1, 3 * np.log(n) / n))
                G = generate_erdos_renyi(n, p, seed=seed)
                name = f"ER_n{n}_p{p:.2f}_{i}"
            elif graph_type == "BA":
                m = kwargs.get("m", 2)
                G = generate_barabasi_albert(n, m, seed=seed)
                name = f"BA_n{n}_m{m}_{i}"
            elif graph_type == "WS":
                k = kwargs.get("k", 4)
                p = kwargs.get("p", 0.1)
                G = generate_watts_strogatz(n, k, p, seed=seed)
                name = f"WS_n{n}_k{k}_p{p:.1f}_{i}"
            else:
                raise ValueError(f"Unknown graph type: {graph_type}")
            graphs.append((G, name))
    return graphs



SNAP_DATASETS = {
    "email-eu-core": {
        "url": "https://snap.stanford.edu/data/email-Eu-core.txt.gz",
        "filename": "email-Eu-core.txt.gz",
        "directed": True,
    },
    "ca-grqc": {
        "url": "https://snap.stanford.edu/data/ca-GrQc.txt.gz",
        "filename": "ca-GrQc.txt.gz",
        "directed": False,
    },
    "ca-hepth": {
        "url": "https://snap.stanford.edu/data/ca-HepTh.txt.gz",
        "filename": "ca-HepTh.txt.gz",
        "directed": False,
    },
}


def load_snap_graph(name: str, data_dir: str = "data") -> Optional[nx.Graph]:
    """Load a SNAP graph from file (downloads if not cached)."""
    if name not in SNAP_DATASETS:
        raise ValueError(f"Unknown dataset: {name}. Choose from {list(SNAP_DATASETS.keys())}")

    info = SNAP_DATASETS[name]
    os.makedirs(data_dir, exist_ok=True)
    gz_path = os.path.join(data_dir, info["filename"])
    txt_path = gz_path.replace(".gz", "")

    if not os.path.exists(txt_path):
        if not os.path.exists(gz_path):
            print(f"Downloading {name}...")
            try:
                urllib.request.urlretrieve(info["url"], gz_path)
            except Exception as e:
                print(f"Download failed: {e}. Using synthetic fallback.")
                return None

        print(f"Extracting {gz_path}...")
        with gzip.open(gz_path, "rb") as f_in, open(txt_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)

    G_raw = nx.DiGraph() if info["directed"] else nx.Graph()
    with open(txt_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    u, v = int(parts[0]), int(parts[1])
                    G_raw.add_edge(u, v)
                except ValueError:
                    pass

    # Convert directed to undirected if needed
    if info["directed"]:
        G_raw = G_raw.to_undirected()

    # Take largest connected component
    components = sorted(nx.connected_components(G_raw), key=len, reverse=True)
    G = G_raw.subgraph(components[0]).copy()
    G = nx.convert_node_labels_to_integers(G)
    print(f"Loaded {name}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def extract_subgraph(
    G: nx.Graph,
    target_size: int = 100,
    seed: int = 42,
    method: str = "bfs",
) -> nx.Graph:
    """Extract a connected subgraph of approximately target_size nodes."""
    rng = random.Random(seed)
    nodes = list(G.nodes())

    if len(nodes) <= target_size:
        return G.copy()

    if method == "bfs":
        start = rng.choice(nodes)
        bfs_nodes = list(nx.bfs_tree(G, start).nodes())[:target_size]
        sub = G.subgraph(bfs_nodes)
    elif method == "random_walk":
        current = rng.choice(nodes)
        visited = {current}
        while len(visited) < target_size:
            neighbors = list(G.neighbors(current))
            if not neighbors:
                break
            current = rng.choice(neighbors)
            visited.add(current)
        sub = G.subgraph(visited)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Ensure connectivity
    if not nx.is_connected(sub):
        components = sorted(nx.connected_components(sub), key=len, reverse=True)
        sub = sub.subgraph(components[0])

    return nx.convert_node_labels_to_integers(sub.copy())



def select_target_node(
    G: nx.Graph,
    strategy: str = "median_bc",
    seed: int = 42,
) -> int:
    """
    Select target node for BC maximization.

    Strategies:
    - median_bc: node with median BC (not already a hub, room to grow)
    - low_bc: node with BC in lower quartile (maximum potential)
    - random: random node
    - degree_mid: node with median degree
    """
    rng = random.Random(seed)
    nodes = list(G.nodes())

    if strategy == "random":
        return rng.choice(nodes)

    bc = nx.betweenness_centrality(G, normalized=True)
    bc_values = [(v, bc[v]) for v in nodes]
    bc_values.sort(key=lambda x: x[1])

    if strategy == "low_bc":
        # Lower quartile but with BC > 0 (meaningful room to grow)
        nonzero = [(v, b) for v, b in bc_values if b > 1e-9]
        if not nonzero:
            # Fallback: any node
            return rng.choice(nodes)
        nonzero.sort(key=lambda x: x[1])
        q1_idx = max(1, len(nonzero) // 4)
        candidates = nonzero[:q1_idx]
        return rng.choice(candidates)[0]

    elif strategy == "median_bc":
        # Around median
        mid = len(bc_values) // 2
        lo = max(0, mid - len(bc_values) // 10)
        hi = min(len(bc_values), mid + len(bc_values) // 10)
        candidates = bc_values[lo:hi]
        return rng.choice(candidates)[0] if candidates else bc_values[mid][0]

    elif strategy == "degree_mid":
        deg = dict(G.degree())
        nodes_by_deg = sorted(nodes, key=lambda x: deg[x])
        mid = len(nodes_by_deg) // 2
        return nodes_by_deg[mid]

    else:
        raise ValueError(f"Unknown strategy: {strategy}")



def build_training_dataset(
    sizes: List[int] = [20, 30, 40, 50],
    n_per_config: int = 50,
    seed_base: int = 0,
) -> List[Tuple[nx.Graph, int, str]]:
    """
    Build training dataset of (graph, target_node, graph_name) tuples.
    Mix of ER, BA, WS graphs.
    """
    dataset = []
    configs = [
        ("ER", {"p": 0.15}),
        ("ER", {"p": 0.25}),
        ("BA", {"m": 2}),
        ("BA", {"m": 3}),
        ("WS", {"k": 4, "p": 0.1}),
        ("WS", {"k": 6, "p": 0.2}),
    ]

    for gtype, params in configs:
        for n in sizes:
            for i in range(n_per_config):
                seed = seed_base + hash((gtype, n, str(params), i)) % 100000
                try:
                    if gtype == "ER":
                        G = generate_erdos_renyi(n, params["p"], seed=seed)
                    elif gtype == "BA":
                        G = generate_barabasi_albert(n, params["m"], seed=seed)
                    elif gtype == "WS":
                        G = generate_watts_strogatz(n, params["k"], params["p"], seed=seed)

                    target = select_target_node(G, strategy="low_bc", seed=seed)
                    name = f"{gtype}_n{n}_{i}"
                    dataset.append((G, target, name))
                except Exception:
                    continue

    return dataset


def build_test_dataset(
    sizes: List[int] = [30, 50, 80, 100],
    n_per_config: int = 20,
    seed_base: int = 99999,
) -> Dict[str, List[Tuple[nx.Graph, int, str]]]:
    """Build test datasets by graph type."""
    datasets = {}

    for gtype in ["ER", "BA", "WS"]:
        data = []
        params_list = {
            "ER": [{"p": 0.10}, {"p": 0.20}],
            "BA": [{"m": 2}, {"m": 3}],
            "WS": [{"k": 4, "p": 0.1}, {"k": 6, "p": 0.2}],
        }[gtype]

        for params in params_list:
            for n in sizes:
                for i in range(n_per_config):
                    seed = seed_base + hash((gtype, n, str(params), i)) % 100000
                    try:
                        if gtype == "ER":
                            G = generate_erdos_renyi(n, params["p"], seed=seed)
                        elif gtype == "BA":
                            G = generate_barabasi_albert(n, params["m"], seed=seed)
                        elif gtype == "WS":
                            G = generate_watts_strogatz(n, params["k"], params["p"], seed=seed)

                        target = select_target_node(G, strategy="low_bc", seed=seed)
                        p_str = "_".join(f"{k}{v}" for k, v in params.items())
                        name = f"{gtype}_{p_str}_n{n}_{i}"
                        data.append((G, target, name))
                    except Exception:
                        continue
        datasets[gtype] = data

    return datasets
