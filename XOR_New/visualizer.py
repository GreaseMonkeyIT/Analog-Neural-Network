import re
import networkx as nx
from pyvis.network import Network

def parse_spice(file):
    components = []

    with open(file, 'r') as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith('*'):
                continue

            tokens = line.split()

            name = tokens[0]

            if name[0] in ['R', 'V', 'E', 'B']:
                # take first 2 nodes only (safe baseline)
                if len(tokens) >= 3:
                    n1 = tokens[1]
                    n2 = tokens[2]
                    components.append((name, (n1, n2)))

    return components


def build_graph(components):
    G = nx.Graph()

    for name, nodes in components:
        n1, n2 = nodes

        G.add_node(n1)
        G.add_node(n2)
        G.add_edge(n1, n2, label=name)

    return G


def visualize_graph(G):
    net = Network(notebook=False)

    for node in G.nodes():
        net.add_node(node, label=node)

    for u, v, data in G.edges(data=True):
        net.add_edge(u, v, label=data['label'])

    net.show("circuit.html")


if __name__ == "__main__":
    comps = parse_spice("neuron_main.net")
    G = build_graph(comps)
    visualize_graph(G)
    print("Parsed components:", len(comps))