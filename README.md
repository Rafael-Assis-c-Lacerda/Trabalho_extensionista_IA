# A IA acerta, erra... e nem sabe que errou

Pacote da oficina de extensão (Inteligência Artificial): classificador de cães e
gatos com interface simples (Gradio) que funciona offline.

## Arquivos

| Arquivo | Para que serve |
|---|---|
| `treinar_modelo.py` | Treina o modelo (saída sigmoid) e salva. Também treina a versão enviesada (bônus), de preferência com `--transfer`. |
| `app_gradio.py` | Interface da oficina: o público envia/escolhe uma foto e vê a resposta e a "certeza". |
| `testar_imagens.py` | Testa uma pasta de imagens e gera `resultados.csv` (ordenado por certeza) para escolher as melhores e montar o relatório. |
| `util.py` | Preparação de imagem única, usada pelo app e pelo teste (garante o mesmo resultado nos dois). |
| `requirements.txt` | Dependências. Fixe as versões depois que tudo funcionar. |

> **Modelo da Lista 8:** salve como `modelo_caes_gatos.keras`. O tamanho de entrada
> é lido do próprio modelo. Se a saída dele for P(gato) em vez de P(cachorro),
> troque `INVERTER = True` em `util.py`. O código assume que o modelo recebe
> pixels em 0-255 (com `Rescaling` dentro do modelo); se o seu espera 0-1, adicione
> uma camada `Rescaling` ao modelo ou ajuste `preparar` em `util.py`.

## Passo a passo

1. **Instalar** (com internet, antes do dia): `pip install -r requirements.txt`
2. **Treinar**: `python treinar_modelo.py` (baixa o dataset; no Colab com GPU é bem mais rápido). Gera `modelo_caes_gatos.keras`.
   O download da Microsoft (25 mil fotos) saiu do ar (404). O script tenta a seguir o espelho do Google
   usado nos tutoriais do TensorFlow (3 mil fotos; a precisão fica um pouco menor, ~75-80% com a CNN simples).
   Se nenhuma fonte funcionar, baixe um zip de gatos e cachorros (ex.: "Cats vs Dogs" no Kaggle, que tem 25 mil fotos)
   e rode `python treinar_modelo.py --zip caminho/do/arquivo.zip`. O script organiza as pastas sozinho.
3. **Escolher imagens**: junte ~30 imagens difíceis em `imagens_candidatas/` e rode
   `python testar_imagens.py imagens_candidatas`. No `resultados.csv`, os erros mais
   confiantes aparecem no topo. Copie 8 a 10 para `imagens_oficina/` (viram exemplos clicáveis no app).
4. **Rodar a oficina**: `python app_gradio.py` e abra o endereço mostrado
   (normalmente http://127.0.0.1:7860). **Teste com o Wi-Fi desligado antes.**
5. **Bônus (viés)**: monte `meus_dados/gato` e `meus_dados/cachorro` com um
   conjunto propositalmente enviesado (ex.: só cães pretos) e rode
   `python treinar_modelo.py --pasta meus_dados --saida modelo_enviesado.keras --transfer`.
   Com poucas fotos, o `--transfer` (MobileNetV2) é o que faz o modelo acertar bem o
   grupo mostrado e errar o excluído; uma CNN do zero erraria tudo. Rode uma vez com
   internet para baixar os pesos. Com os dois modelos na pasta, o app mostra um
   seletor (trocar o modelo refaz a previsão da imagem atual).
   Imagens que não abrem são movidas para `meus_dados_invalidas/`, nunca apagadas.
6. **Versões**: depois de tudo funcionando, fixe as versões no `requirements.txt` e use no
   notebook o mesmo TensorFlow do treino (o script mostra a versão no final).
7. **Ensaio**: teste com fotos de celular de pets reais. Uma CNN simples costuma ficar em
   ~80-85%, então confirme que o momento "acerta" funciona antes do dia.

## Sugestão de imagens para os erros garantidos

- **Limite (não sabe dizer "não sei")**: raposa, lobo, coelho, pessoa, carro, prato de comida.
- **Conceito vs. fotos**: desenho e pelúcia de cachorro/gato.
- **Qualidade dos dados**: foto escura, borrada ou cortada.
- **Viés**: cão de pelagem clara (se o enviesado só viu pretos), gato na rua (se só viu dentro de casa).

Para cada imagem, pergunte ao público antes: *"O que vocês acham que ela vai responder?"*

## Roteiro rápido (30 a 40 min)

1. **Apresentação (5 min)**: "Ensinamos este programa a diferenciar cães de gatos mostrando milhares de fotos. Vamos ver se aprendeu?" Mostre algumas fotos da base de treino.
2. **A IA acerta (5 min)**: fotos dos pets do público (celular) ou da pasta. Efeito "uau".
3. **A IA erra: limites (10 min)**: imagens preparadas, uma a uma. Mensagem: *estar muito confiante não é o mesmo que estar certo.*
4. **A IA erra: viés (10 min)**: modelo normal vs. enviesado (bônus) ou discussão sobre de onde vieram as fotos de treino.
5. **Conversa final (5 a 10 min)**: (a) confiaria numa IA para decidir algo importante sobre você? (b) o que verificar antes de usar? (c) quem é responsável quando erra?
   Frase para levar: *"A IA é uma ferramenta poderosa, mas ela só sabe o que mostramos a ela e não sabe quando não sabe."*

Linguagem sem termos técnicos: "certeza" (em vez de sigmoid/confiança), "padrões" (convolução), "acertos" (acurácia).

## Cuidados éticos

- Fotos que o público mostrar pelo celular **não devem ser guardadas**. O app salva os uploads só temporariamente, na pasta `tmp_oficina` (ao lado do app). **Apague essa pasta ao final da oficina.**
- Não identifique participantes nas fotos ou no relatório sem autorização.

## Para o relatório

Use o `resultados.csv` (imagem, o_que_e, resposta da IA, certeza como número, que dá para ordenar na planilha) e acrescente, para cada imagem, uma frase de reflexão: o que a IA respondeu e o que isso ensina.

## Checklist antes da oficina

- [ ] Treinou e a saída `Classes (0, 1): ['gato', 'cachorro']` apareceu
- [ ] Ensaio com fotos de celular de pets reais
- [ ] Imagens difíceis testadas e 8-10 copiadas para `imagens_oficina/`
- [ ] Versões fixadas no `requirements.txt` (mesmo TensorFlow do treino)
- [ ] App testado com o Wi-Fi desligado
- [ ] Pasta `tmp_oficina` apagada ao final
