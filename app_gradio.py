"""Interface da oficina "A IA acerta, erra... e nem sabe que errou".

Roda offline (depois de instalar as dependencias e ter o modelo salvo):
  python app_gradio.py

Se existir tambem "modelo_enviesado.keras", aparece uma opcao para
alternar entre o modelo normal e o enviesado (demonstracao bonus).

Os uploads temporarios ficam em ./tmp_oficina: apague essa pasta ao final.
"""
import os

# Precisa vir ANTES de importar o gradio.
os.environ.setdefault("GRADIO_TEMP_DIR", os.path.abspath("tmp_oficina"))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
from PIL import Image
from tensorflow import keras

from util import prob_cachorro

CAMINHOS = {
    "Modelo normal": "modelo_caes_gatos.keras",
    "Modelo enviesado (bonus)": "modelo_enviesado.keras",
}
modelos = {nome: keras.models.load_model(c)
           for nome, c in CAMINHOS.items() if os.path.exists(c)}
if not modelos:
    raise SystemExit("Nenhum modelo encontrado. Rode treinar_modelo.py antes.")

PASTA_EXEMPLOS = "imagens_oficina"
exemplos = []
if os.path.isdir(PASTA_EXEMPLOS):
    exemplos = [[os.path.join(PASTA_EXEMPLOS, f)]
                for f in sorted(os.listdir(PASTA_EXEMPLOS))
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]


def classificar(imagem, qual_modelo):
    if imagem is None:
        return None, ""
    modelo = modelos.get(qual_modelo) or next(iter(modelos.values()))
    p_cachorro = prob_cachorro(modelo, Image.fromarray(imagem))
    p_gato = 1 - p_cachorro
    if p_cachorro >= 0.5:
        frase = f"Eu acho que é um CACHORRO, com {p_cachorro:.0%} de certeza."
    else:
        frase = f"Eu acho que é um GATO, com {p_gato:.0%} de certeza."
    return {"Cachorro": p_cachorro, "Gato": p_gato}, frase


with gr.Blocks(title="A IA acerta, erra... e nem sabe que errou",
               analytics_enabled=False) as demo:
    gr.Markdown("# 🐶🐱 Cachorro ou gato?\n"
                "Mostre uma imagem e veja o que a IA responde.")
    with gr.Row():
        with gr.Column():
            entrada = gr.Image(type="numpy", label="Imagem",
                               sources=["upload", "webcam"])
            escolha = gr.Radio(list(modelos.keys()),
                               value=list(modelos.keys())[0],
                               label="Qual IA usar?",
                               visible=len(modelos) > 1)
        with gr.Column():
            saida_label = gr.Label(label="Certeza da IA")
            saida_texto = gr.Textbox(label="Resposta", lines=2)
    if exemplos:
        gr.Examples(exemplos, inputs=entrada, label="Imagens preparadas")
    # Sem botao: a resposta aparece ao enviar a imagem ou trocar a IA.
    entrada.change(classificar, [entrada, escolha], [saida_label, saida_texto])
    escolha.change(classificar, [entrada, escolha], [saida_label, saida_texto])

if __name__ == "__main__":
    demo.launch(share=False)
