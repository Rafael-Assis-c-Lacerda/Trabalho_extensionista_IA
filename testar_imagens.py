"""Testa todas as imagens de uma pasta e gera uma tabela (CSV) para o relatorio.

Uso:
  python testar_imagens.py imagens_candidatas
  python testar_imagens.py imagens_candidatas --modelo modelo_caes_gatos.keras

Nomeie os arquivos pelo que realmente sao (raposa1.jpg, lobo2.jpg, carro.jpg,
desenho_cachorro.png...). A coluna o_que_e sai do nome (sem numeros no fim).
O CSV sai ordenado por certeza (maior primeiro): os erros mais confiantes
ficam no topo, os melhores para a mensagem "nem sabe que errou".
Guarde as 8 a 10 melhores na pasta imagens_oficina.
"""
import argparse
import csv
import os
import re

from PIL import Image
from tensorflow import keras

from util import prob_cachorro

ap = argparse.ArgumentParser()
ap.add_argument("pasta")
ap.add_argument("--modelo", default="modelo_caes_gatos.keras")
ap.add_argument("--saida", default="resultados.csv")
args = ap.parse_args()

modelo = keras.models.load_model(args.modelo)
linhas = []
for nome in sorted(os.listdir(args.pasta)):
    if not nome.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
        continue
    with Image.open(os.path.join(args.pasta, nome)) as img:
        p = prob_cachorro(modelo, img)
    resposta = "cachorro" if p >= 0.5 else "gato"
    certeza = round(p if p >= 0.5 else 1 - p, 4)
    o_que_e = re.sub(r"[\d_\-\s]+$", "", os.path.splitext(nome)[0])
    linhas.append((nome, o_que_e, resposta, certeza))

linhas.sort(key=lambda l: l[3], reverse=True)
for nome, o_que_e, resposta, certeza in linhas:
    print(f"{nome:35s} ({o_que_e}) -> {resposta:9s} {certeza:.0%}")

with open(args.saida, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["imagem", "o_que_e", "resposta_da_ia", "certeza"])
    w.writerows(linhas)
print("\nTabela salva em", args.saida)
