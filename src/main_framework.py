import torch
import torch.nn as nn
from layers_framework import ActivatedDenseLayerFramework
from mlp_framework import MLPCustomFramework

def build_framework_model():
    l1 = ActivatedDenseLayerFramework(in_dim=3, out_dim=4)
    l2 = ActivatedDenseLayerFramework(in_dim=4, out_dim=2, activation_fn=nn.Identity())
    
    return MLPCustomFramework([l1, l2])

def run_framework_demo():
    model = build_framework_model()
    
    #Dummy batch com 2 exemplos
    x_list = [[1.0, 0.0, -1.0], [0.5, 0.5, 0.0]]

    # Conversão da lista de listas do Python para um Tensor do PyTorch
    x_tensor = torch.tensor(x_list, dtype=torch.float32)
    
    #Forward Pass
    output_logits = model(x_tensor)
    
    #Softmax
    probabilities = torch.softmax(output_logits, dim=1)
    
    print("--- FRAMEWORK DEMO ---")
    print('Raw Logits Output:\n', output_logits)
    print('Probabilities (Softmax):\n', probabilities)

if __name__ == '__main__':
    run_framework_demo()