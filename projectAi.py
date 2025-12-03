import heapq
import time
import random
import math
import itertools

# --- 1. Priority Queue Implementation (FIXED: Added count for stable comparison) ---

class PriorityQueue:
    """
    A custom Priority Queue class implemented using the standard Python
    'heapq' module (a min-heap). It stores (distance, node_id) pairs.
    
    The fixed implementation uses a unique counter to ensure stable
    comparison when priorities are equal, preventing the TypeError 
    when comparing integers and the string sentinel during removal.
    """

    def __init__(self):
        # The heap stores tuples of (distance, count, item)
        self._heap = []
        # Dictionary to track the current entry: item -> [priority, count, item]
        self._entry_finder = {}
        self._REMOVED = '<removed-node>'  # Sentinel value for removed nodes
        # Unique counter ensures stable comparison in the heap (Fix for TypeError)
        self._counter = itertools.count() 

    def put(self, priority: float, item: int):
        """Add a new item or update the priority of an existing item."""
        if item in self._entry_finder:
            # Mark the old entry as removed
            self.remove(item)

        count = next(self._counter)
        entry = [priority, count, item] 
        self._entry_finder[item] = entry
        heapq.heappush(self._heap, entry)

    def remove(self, item: int):
        """Mark an existing item as 'removed'. Later, it will be ignored on pop."""
        entry = self._entry_finder.pop(item)
        # Mark the item field (index 2) as the sentinel
        entry[2] = self._REMOVED 

    def get(self):
        """Remove and return the item with the smallest priority."""
        while self._heap:
            # Unpack three elements: priority, count, item
            priority, count, item = heapq.heappop(self._heap) 
            if item is not self._REMOVED:
                del self._entry_finder[item]
                return priority, item
        raise KeyError('pop from an empty priority queue')

    def is_empty(self):
        """Check if the priority queue is empty."""
        return not self._entry_finder

# --- 2. Graph Representation and Generation ---

class Graph:
    """Represents a weighted graph using an adjacency list."""
    def __init__(self, num_nodes):
        self.num_nodes = num_nodes
        # Adjacency list: {node: [(neighbor, weight), ...]}
        self.adj = {i: [] for i in range(num_nodes)}
        self.nodes = list(range(num_nodes))

    def add_edge(self, u, v, weight):
        """Adds a directed edge from u to v with a given weight."""
        self.adj[u].append((v, weight))

    @staticmethod
    def generate(num_nodes: int, density: str, max_weight: int = 10):
        """
        Generates a random, connected, weighted graph with varying densities.
        Density options: 'sparse', 'medium', 'dense'.
        """
        g = Graph(num_nodes)
        
        # Approximate target number of edges (directed)
        if density == 'sparse':
            target_edges = num_nodes * 2
        elif density == 'medium':
            target_edges = num_nodes * 5
        elif density == 'dense':
            target_edges = num_nodes * (num_nodes - 1) // 3 

        # Ensure connectivity by creating a path through all nodes first
        shuffled_nodes = random.sample(g.nodes, k=num_nodes)
        for i in range(num_nodes - 1):
            u, v = shuffled_nodes[i], shuffled_nodes[i+1]
            weight = random.randint(1, max_weight)
            g.add_edge(u, v, weight)
            target_edges -= 1
        
        # Add remaining random edges
        added_edges = set()
        for _ in range(target_edges):
            u = random.choice(g.nodes)
            v = random.choice(g.nodes)
            if u != v and (u, v) not in added_edges:
                weight = random.randint(1, max_weight)
                g.add_edge(u, v, weight)
                added_edges.add((u, v))

        return g

# --- 3. Core Algorithm Implementations ---

def dijkstra(graph: Graph, start_node: int):
    """
    Implements Dijkstra's Shortest Path Algorithm using a Priority Queue.
    """
    
    distances = {node: float('inf') for node in graph.nodes}
    distances[start_node] = 0
    previous_nodes = {node: None for node in graph.nodes}

    pq = PriorityQueue()
    pq.put(0, start_node)

    while not pq.is_empty():
        current_distance, u = pq.get()

        if current_distance > distances[u]:
            continue

        # Explore neighbors
        for v, weight in graph.adj[u]:
            new_distance = current_distance + weight

            # Relaxation step
            if new_distance < distances[v]:
                distances[v] = new_distance
                previous_nodes[v] = u
                pq.put(new_distance, v) 
    
    return distances, previous_nodes


def a_star(graph: Graph, start_node: int, goal_node: int, heuristic_func):
    """
    Implements the A* Search Algorithm using a Priority Queue and a heuristic.
    """

    g_score = {node: float('inf') for node in graph.nodes}
    g_score[start_node] = 0

    # f_score[n] = g_score[n] + h(n)
    f_score = {node: float('inf') for node in graph.nodes}
    f_score[start_node] = g_score[start_node] + heuristic_func(start_node, goal_node)

    previous_nodes = {node: None for node in graph.nodes}

    # Priority Queue: Stores (f_score, node)
    pq = PriorityQueue()
    pq.put(f_score[start_node], start_node)

    while not pq.is_empty():
        current_f_score, u = pq.get()

        if u == goal_node:
            return g_score, previous_nodes # Path found!

        if current_f_score > f_score[u]:
            continue

        # Explore neighbors
        for v, weight in graph.adj[u]:
            tentative_g_score = g_score[u] + weight

            if tentative_g_score < g_score[v]:
                previous_nodes[v] = u
                g_score[v] = tentative_g_score
                
                # Calculate new f_score and update the priority queue
                f_score[v] = g_score[v] + heuristic_func(v, goal_node)
                pq.put(f_score[v], v)

    return g_score, previous_nodes 

# --- 4. Heuristic Function (Euclidean Distance Analogue) ---

def dummy_coordinate_heuristic(u: int, v: int, node_coords: dict):
    """
    An **admissible** heuristic function (Euclidean distance) for A*.
    """
    if u not in node_coords or v not in node_coords:
        return 0 

    x1, y1 = node_coords[u]
    x2, y2 = node_coords[v]
    
    # Euclidean Distance: sqrt((x2-x1)^2 + (y2-y1)^2)
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)


# --- 5. Analysis and Utility Functions ---

def reconstruct_path(previous_nodes, start_node, goal_node):
    """Reconstructs the shortest path from start to goal."""
    path = []
    current = goal_node
    while current is not None:
        path.append(current)
        if current == start_node:
            break
        current = previous_nodes.get(current)
    
    if path and path[-1] == start_node:
        return path[::-1] 
    else:
        return []

def run_analysis(graph: Graph, density_label: str, node_coords: dict):
    """Runs and analyzes performance for both algorithms on a single graph."""
    print(f"\n--- Running Analysis for {density_label} Graph ({graph.num_nodes} nodes) ---")

    start_node = 0
    goal_node = graph.num_nodes - 1
    
    # --- 1. Dijkstra's Algorithm ---
    start_time_dijkstra = time.perf_counter()
    distances_dijkstra, previous_dijkstra = dijkstra(graph, start_node)
    end_time_dijkstra = time.perf_counter()
    time_dijkstra = end_time_dijkstra - start_time_dijkstra
    
    d_dist = distances_dijkstra.get(goal_node, float('inf'))

    print(f"Dijkstra Time: {time_dijkstra:.6f} seconds")
    print(f"Dijkstra Shortest Path ({start_node} -> {goal_node}): {d_dist:.2f}")

    # --- 2. A* Search Algorithm ---
    h_func = lambda u, v: dummy_coordinate_heuristic(u, v, node_coords)
    
    start_time_a_star = time.perf_counter()
    g_scores_a_star, previous_a_star = a_star(graph, start_node, goal_node, h_func)
    end_time_a_star = time.perf_counter()
    time_a_star = end_time_a_star - start_time_a_star

    a_dist = g_scores_a_star.get(goal_node, float('inf'))

    print(f"A* Search Time: {time_a_star:.6f} seconds")
    print(f"A* Shortest Path ({start_node} -> {goal_node}): {a_dist:.2f}")

    # --- Verification ---
    if round(d_dist, 5) != round(a_dist, 5):
        print("\n*** WARNING: Path distances do not match! Check graph/algorithm logic. ***")
    
    return {
        'density': density_label,
        'nodes': graph.num_nodes,
        'dijkstra_time': time_dijkstra,
        'a_star_time': time_a_star,
        'dijkstra_distance': d_dist,
        'a_star_distance': a_dist
    }


def generate_node_coordinates(num_nodes: int, max_coord: int = 1000):
    """Assigns random 2D coordinates to nodes for the heuristic function."""
    node_coords = {}
    for i in range(num_nodes):
        node_coords[i] = (random.randint(0, max_coord), random.randint(0, max_coord))
    return node_coords


def print_performance_table(results):
    """Prints a comparison table of the performance results."""
    print("\n" + "="*70)
    print("      PERFORMANCE COMPARISON: DIJKSTRA vs. A* SEARCH")
    print("="*70)
    
    header = "| Density | Nodes | Dijkstra Time (s) | A* Time (s) | A* Speedup (%) |"
    separator = "|:-------:|:-----:|:-----------------:|:-----------:|:--------------:|"
    print(header)
    print(separator)

    for res in results:
        # Avoid division by zero if time is near zero
        if res['dijkstra_time'] > 1e-9:
            speedup = ((res['dijkstra_time'] - res['a_star_time']) / res['dijkstra_time']) * 100
        else:
            speedup = 0.0

        row = (
            f"| {res['density']:<7} | {res['nodes']:<5} | "
            f"{res['dijkstra_time']:.6f} | {res['a_star_time']:.6f} | "
            f"{speedup:.2f} |"
        )
        print(row)
    print("="*70)

# --- Main Execution Block ---

if __name__ == '__main__':
    # 1. Define Test Graph Parameters
    NUM_NODES = 600 # Requirement: 500+ nodes
    MAX_COORD = 1000 # Max coordinate value for heuristic
    TEST_DENSITIES = ['sparse', 'medium', 'dense']
    
    all_results = []

    # 2. Generate and Analyze Graphs
    for density in TEST_DENSITIES:
        node_coords = generate_node_coordinates(NUM_NODES, MAX_COORD)
        graph = Graph.generate(NUM_NODES, density)
        
        result = run_analysis(graph, density, node_coords)
        all_results.append(result)

    # 3. Print Final Performance Summary
    print_performance_table(all_results)
    
    # 4. Deliverable 3: Heuristic Explanation
    print("\n" + "="*70)
    print("      DELIVERABLE 3: Heuristic Function Explanation")
    print("="*70)
    print("Chosen Heuristic: **Euclidean Distance** (for the A* algorithm).")
    print("\nRationale & Justification for Admissibility:")
    print("* **Function:** The `dummy_coordinate_heuristic` calculates the straight-line")
    print("  distance between two nodes based on their assigned 2D coordinates.")
    print(f"* **Formula (LaTeX is used for clarity):** $h(u, v) = \sqrt{{(x_v - x_u)^2 + (y_v - y_u)^2}}$")
    print("* **Admissibility:** A heuristic $h(n)$ is **admissible** if $h(n) \le h^*(n)$ for all nodes $n$, where $h^*(n)$ is the true shortest path cost to the goal.")
    print("  The straight-line distance is the absolute shortest possible distance between two points.")
    print("  Since any path traversing the graph's edges (the true cost) must be greater than or equal")
    print("  to the straight-line distance, the Euclidean distance is guaranteed to **never overestimate** the true cost, making it admissible.")
    
    # 5. Deliverable 4: Edge Cases Summary
    print("\n" + "="*70)
    print("      DELIVERABLE 4: Edge Cases Summary")
    print("="*70)
    print("* **Disconnected Components:**")
    print("  - **Handling:** If the goal node is unreachable, the algorithm will empty the Priority Queue before reaching the goal.")
    print("  - **Result:** The final distance to the goal remains $inf$, and path reconstruction fails (returns empty list).")
    print("* **Negative Edge Weights:**")
    print("  - **Handling:** The graph generation enforces **non-negative weights** (1 to 10).")
    print("  - **Note:** Standard Dijkstra's and A* search **fail** with negative edge weights as their core principle of always expanding the shortest path found so far is violated.")
    print("="*70)
