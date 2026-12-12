"""Funcoes compartilhadas pelo app e pelo script de teste.

Usar a MESMA preparacao de imagem nos dois garante que a "certeza" mostrada
no app seja igual a do resultados.csv.
"""
import numpy as np
from PIL import Image

# Mude para True se o seu modelo (ex.: o da Lista 8) devolver P(gato)
# em vez de P(cachorro).
INVERTER = False


def tamanho_do_modelo(modelo):
    """Le o tamanho de entrada (lado) direto do modelo carregado."""
    return int(modelo.input_shape[1])


def preparar(img_pil, tam):
    """PIL -> array (1, tam, tam, 3) float32 em 0-255, redimensionado em bilinear
    (o mesmo metodo usado no treino). Sem esticar contraste."""
    img = img_pil.convert("RGB").resize((tam, tam), Image.BILINEAR)
    return np.expand_dims(np.asarray(img, dtype="float32"), 0)


def prob_cachorro(modelo, img_pil):
    """Devolve a probabilidade (0 a 1) de a imagem ser um cachorro."""
    x = preparar(img_pil, tamanho_do_modelo(modelo))
    p = float(modelo.predict(x, verbose=0)[0][0])
    return 1 - p if INVERTER else p
