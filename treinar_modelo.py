"""Treina um classificador de gatos e cachorros (saida sigmoid = P(cachorro)).

Uso:
  # modelo normal (baixa o dataset Cats vs Dogs automaticamente)
  python treinar_modelo.py

  # se o download falhar, use um zip baixado manualmente
  python treinar_modelo.py --zip cats_and_dogs.zip

  # modelo enviesado a partir de uma pasta sua, com transfer learning
  # (recomendado quando ha poucas fotos: ~100-200)
  python treinar_modelo.py --pasta meus_dados --saida modelo_enviesado.keras --transfer

A pasta precisa ter duas subpastas: "gato" e "cachorro". A ordem das classes
e fixada no codigo (gato = 0, cachorro = 1).

--transfer usa a MobileNetV2 com pesos do ImageNet. Os pesos sao baixados na
primeira execucao, entao rode uma vez COM internet antes da oficina.
"""
import argparse
import os
import shutil
import zipfile

import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

CLASSES = ["gato", "cachorro"]  # gato = 0, cachorro = 1
LOTE = 32
# Fontes tentadas em ordem. A da Microsoft (25 mil fotos) saiu do ar (404);
# a do Google (3 mil fotos) e a usada nos tutoriais do TensorFlow.
URLS = [
    "https://download.mlcc.google.com/mledu-datasets/cats_and_dogs_filtered.zip",
]
EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def organizar_zip(zip_path, destino):
    """Extrai um zip qualquer de gatos/cachorros e junta as imagens em
    destino/gato e destino/cachorro (aceita Cat/Dog, cat/dog, cats/dogs,
    inclusive separadas em train/validation)."""
    tmp = destino + "_tmp"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
    cont = {"gato": 0, "cachorro": 0}
    for raiz, _, arquivos in os.walk(tmp):
        pai = os.path.basename(raiz).lower()
        if pai in ("cat", "cats", "gato", "gatos"):
            classe = "gato"
        elif pai in ("dog", "dogs", "cachorro", "cachorros"):
            classe = "cachorro"
        else:
            continue
        os.makedirs(os.path.join(destino, classe), exist_ok=True)
        for nome in arquivos:
            if nome.lower().endswith(EXT):
                cont[classe] += 1
                novo = f"{cont[classe]:06d}_{nome}"
                shutil.move(os.path.join(raiz, nome),
                            os.path.join(destino, classe, novo))
    shutil.rmtree(tmp, ignore_errors=True)
    if not all(cont.values()):
        shutil.rmtree(destino, ignore_errors=True)
        raise SystemExit("Nao encontrei pastas de gatos e cachorros no zip.")
    print(f"Dataset organizado: {cont['gato']} gatos, "
          f"{cont['cachorro']} cachorros.")


def baixar_dataset(zip_local=None):
    """Prepara o dataset em dados_caes_gatos/{gato,cachorro}."""
    destino = "dados_caes_gatos"
    if os.path.isdir(destino):
        return destino
    if zip_local:
        organizar_zip(zip_local, destino)
        return destino
    erros = []
    for url in URLS:
        try:
            zip_path = keras.utils.get_file(os.path.basename(url),
                                            origin=url, extract=False)
        except Exception as e:
            erros.append(f"- {url}\n    {e}")
            continue
        organizar_zip(zip_path, destino)
        return destino
    raise SystemExit(
        "Nao consegui baixar o dataset por nenhuma fonte:\n"
        + "\n".join(erros)
        + "\n\nBaixe um zip de gatos e cachorros manualmente (ex.: 'Cats vs "
        "Dogs' no Kaggle) e rode:\n  python treinar_modelo.py --zip "
        "caminho/do/arquivo.zip")


def remover_corrompidas_dataset(pasta):
    """SO PARA O DATASET BAIXADO: remove arquivos que nao sao JPEG com JFIF
    (o dataset tem alguns corrompidos). Nunca use na sua propria pasta."""
    removidas = 0
    for sub in os.listdir(pasta):
        caminho_sub = os.path.join(pasta, sub)
        if not os.path.isdir(caminho_sub):
            continue
        for nome in os.listdir(caminho_sub):
            p = os.path.join(caminho_sub, nome)
            try:
                with open(p, "rb") as f:
                    cab = f.read(10)
                    ok = b"JFIF" in cab or b"Exif" in cab
            except OSError:
                ok = False
            if not ok:
                os.remove(p)
                removidas += 1
    print(f"Imagens removidas do dataset baixado: {removidas}")


def separar_invalidas(pasta):
    """Para a SUA pasta: nao apaga nada. Imagens que o PIL nao consegue abrir
    sao MOVIDAS para '<pasta>_invalidas' (fora da pasta de treino)."""
    destino = pasta.rstrip("/\\") + "_invalidas"
    movidas = 0
    for sub in os.listdir(pasta):
        caminho_sub = os.path.join(pasta, sub)
        if not os.path.isdir(caminho_sub):
            continue
        for nome in os.listdir(caminho_sub):
            p = os.path.join(caminho_sub, nome)
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception:
                os.makedirs(os.path.join(destino, sub), exist_ok=True)
                shutil.move(p, os.path.join(destino, sub, nome))
                movidas += 1
    if movidas:
        print(f"{movidas} arquivo(s) invalido(s) movido(s) para {destino}")


def construir_modelo_simples(tam):
    aumento = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])
    entrada = keras.Input(shape=(tam, tam, 3))
    x = aumento(entrada)
    x = layers.Rescaling(1.0 / 255)(x)
    for filtros in (32, 64, 128):
        x = layers.Conv2D(filtros, 3, activation="relu", padding="same")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation="relu")(x)
    saida = layers.Dense(1, activation="sigmoid")(x)  # P(cachorro)
    return keras.Model(entrada, saida)


def construir_modelo_transfer(tam):
    """MobileNetV2 congelada + cabeca nova. Funciona bem com poucas fotos."""
    base = keras.applications.MobileNetV2(
        input_shape=(tam, tam, 3), include_top=False, weights="imagenet")
    base.trainable = False
    aumento = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
    ])
    entrada = keras.Input(shape=(tam, tam, 3))
    x = aumento(entrada)
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)  # 0-255 -> -1..1
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    saida = layers.Dense(1, activation="sigmoid")(x)  # P(cachorro)
    return keras.Model(entrada, saida)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default=None)
    ap.add_argument("--saida", default="modelo_caes_gatos.keras")
    ap.add_argument("--epocas", type=int, default=15)
    ap.add_argument("--zip", default=None,
                    help="zip de gatos/cachorros ja baixado (pula o download)")
    ap.add_argument("--transfer", action="store_true",
                    help="usa MobileNetV2 pre-treinada (bom p/ poucas fotos)")
    args = ap.parse_args()

    tam = 160 if args.transfer else 128

    if args.pasta:
        pasta = args.pasta
        separar_invalidas(pasta)
    else:
        pasta = baixar_dataset(args.zip)
        remover_corrompidas_dataset(pasta)

    comum = dict(validation_split=0.2, seed=42, image_size=(tam, tam),
                 batch_size=LOTE, label_mode="binary", class_names=CLASSES)
    treino = keras.utils.image_dataset_from_directory(
        pasta, subset="training", **comum)
    val = keras.utils.image_dataset_from_directory(
        pasta, subset="validation", **comum)
    print("Classes (0, 1):", treino.class_names)

    treino = treino.prefetch(tf.data.AUTOTUNE)
    val = val.prefetch(tf.data.AUTOTUNE)

    modelo = (construir_modelo_transfer(tam) if args.transfer
              else construir_modelo_simples(tam))
    modelo.compile(optimizer="adam", loss="binary_crossentropy",
                   metrics=["accuracy"])
    modelo.fit(treino, validation_data=val, epochs=args.epocas)
    modelo.save(args.saida)
    print("Modelo salvo em", args.saida)
    print("TensorFlow usado no treino:", tf.__version__,
          "(use a mesma versao no notebook da oficina)")


if __name__ == "__main__":
    main()
