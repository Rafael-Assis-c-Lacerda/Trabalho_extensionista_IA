import numpy as np
from PIL import Image


INVERTER = False


def tamanho_do_modelo(modelo):
    return int(modelo.input_shape[1])


def preparar(img_pil, tam):
    img = img_pil.convert("RGB").resize((tam, tam), Image.BILINEAR)
    return np.expand_dims(np.asarray(img, dtype="float32"), 0)


def prob_cachorro(modelo, img_pil):
    x = preparar(img_pil, tamanho_do_modelo(modelo))
    p = float(modelo.predict(x, verbose=0)[0][0])
    return 1 - p if INVERTER else p
