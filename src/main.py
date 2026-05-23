"""Exemplo mínimo para montar uma MLP e executar forward."""
from src.layers import DenseLayer
from src.mlp import MLP

def build_example_model():
	l1 = DenseLayer(in_dim=3, out_dim=4)
	l2 = DenseLayer(in_dim=4, out_dim=2)
	return MLP([l1, l2])

def run_demo():
	model = build_example_model()
	# Dummy batch com 2 exemplos
	x = [[1.0, 0.0, -1.0], [0.5, 0.5, 0.0]]
	y = model.forward(x)
	print('Output:', y)

if __name__ == '__main__':
	run_demo()
