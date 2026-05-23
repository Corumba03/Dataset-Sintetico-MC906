"""Exemplo mínimo para montar uma MLP e executar forward."""
from src.layers import ActivatedDenseLayer, DenseLayer, SoftmaxLayer
from src.mlp import MLP

def build_example_model():
    l1 = ActivatedDenseLayer(in_dim=3, out_dim=4)   # hidden com ReLU
    l2 = DenseLayer(in_dim=4, out_dim=2)             # logits
    l3 = SoftmaxLayer(dim=2)                         # saída com softmax
    return MLP([l1, l2, l3])

def run_demo():
	model = build_example_model()
	# Dummy batch com 2 exemplos
	x = [[1.0, 0.0, -1.0], [0.5, 0.5, 0.0]]
	y = model.forward(x)
	print('Output:', y)

if __name__ == '__main__':
	run_demo()
