"""Objetivo dos testes deste módulo:

- Verificar operações matriciais fundamentais usadas pela rede: `matmul` e `add_vector_to_rows`.
"""

import unittest
from src.linops import matmul, add_vector_to_rows


class TestLinops(unittest.TestCase):
    def test_matmul_simple(self):
        """Verifica multiplicação matricial em um caso simples 2x2."""
        a = [[1,2],[3,4]]
        b = [[5,6],[7,8]]
        res = matmul(a,b)
        self.assertEqual(res, [[19,22],[43,50]])

    def test_add_vector_to_rows(self):
        """Verifica se um vetor é corretamente somado a todas as linhas da matriz."""
        mat = [[1,2],[3,4]]
        vec = [10, 100]
        res = add_vector_to_rows(mat, vec)
        self.assertEqual(res, [[11,102],[13,104]])


if __name__ == '__main__':
    unittest.main()
