# Detecção de Câncer de Pele com Transfer Learning e Redes Neurais Artificiais

Sistema automatizado para detecção de melanoma, desenvolvido para a disciplina de Inteligência Artificial do Curso de Engenharia de Software da UNDB (2026.1). O pipeline integra Transfer Learning (ResNet18 pré-treinada no ImageNet) como extrator de características e uma Rede Neural Artificial Multilayer Perceptron (MLP) treinada com Backpropagation para classificação binária (melanoma vs não-melanoma).

Trabalho orientado pela Prof.ª Tayná Cristina Sousa Silva.

## Autores

Gustavo Pereira Sousa, Raphael Belfort, Hassan Campos, Maxwell Leão, João Guilherme, Gabriel Neves

## Motivação

O melanoma é a forma mais letal de câncer de pele, e o diagnóstico precoce é decisivo para a sobrevida do paciente. Abordagens tradicionais de IA aplicadas a esse problema (como Barros et al., 2017) dependem de descritores clínicos extraídos manualmente (método ABCD), o que limita a generalização em bases de dados maiores e mais diversas. Este projeto substitui a extração manual por Transfer Learning, usando a ResNet18 como extratora automática de características profundas.

## Dataset

**HAM10000** (Human Against Machine with 10000 training images), de Tschandl, Rosendahl e Kittler (2018), publicado na Scientific Data (Nature).

- 10.015 imagens dermatoscópicas
- 7 classes diagnósticas originais, convertidas em classificação binária: **melanoma** vs **não-melanoma**
- Coletado na Medical University of Vienna e no Hospital Clínic de Barcelona

> O dataset **não está incluído neste repositório** por conta do tamanho (imagens + metadados somam alguns gigabytes). Baixe diretamente na fonte oficial:
>
> - Harvard Dataverse: https://doi.org/10.7910/DVN/DBW86T
> - ISIC Archive: https://www.isic-archive.com/
>
> Após o download, organize os arquivos na raiz do projeto seguindo a estrutura:
>
> ```
> HAM10000/
> ├── GroundTruth.csv
> └── images/
>     ├── ISIC_0024306.jpg
>     ├── ISIC_0024307.jpg
>     └── ...
> ```
>
> O `GroundTruth.csv` precisa conter, no mínimo, as colunas `image` e `MEL` (formato one-hot das classes diagnósticas), usadas por `carregar_labels()` para gerar os rótulos binários.

## Pipeline

O projeto é dividido em duas fases:

### Fase 1: Pré-processamento e armazenamento

1. Leitura dos rótulos (`GroundTruth.csv`) e conversão para classificação binária
2. Redimensionamento para 224x224 (padrão exigido pela ResNet)
3. Conversão para escala de cinza, filtro Gaussiano, binarização Otsu e morfologia matemática (abertura + fechamento)
4. Aplicação da máscara resultante sobre a imagem colorida original
5. Data Augmentation: 5 transformações geométricas (rotações de 90°, 180°, 270°, flip horizontal e flip vertical), expandindo o conjunto de 10.015 para 60.090 amostras
6. Armazenamento de todas as versões (original, cinza, binarizada, com morfologia, mascarada, normalizada e aumentada) no MongoDB via GridFS

### Fase 2: Transfer Learning + Classificação

1. Extração de 512 características por imagem via ResNet18 pré-treinada no ImageNet (camada final removida)
2. Divisão do dataset por imagem original (`base_id`), evitando vazamento de dados entre splits: 70% treino, 15% validação, 15% teste
3. Normalização das features (MinMaxScaler, ajustado apenas no treino)
4. Balanceamento de classes via SMOTE, aplicado exclusivamente no conjunto de treino
5. Treinamento da MLP (arquitetura 512 → 256 → 128 → 2, ativação sigmoide, solver Adam, learning rate 0,001)
6. Avaliação no conjunto de teste isolado (9.014 imagens) e no conjunto de validação
7. Persistência do modelo treinado, do scaler e das métricas no MongoDB

## Resultados

| Métrica | Artigo Base (Barros et al., 2017) | Modelo Proposto |
|---|---|---|
| Dataset | PH2 (200 imagens) | HAM10000 (teste: 9.014 imagens) |
| Acurácia | 90,0% | 91,6% |
| Especificidade | 90,9% | 95,5% |
| Sensibilidade | 87,5% | 60,5% |
| Precisão | Não reportado | 62,7% |
| F1-Score | Não reportado | 61,6% |

O modelo superou o artigo base em acurácia e especificidade, mas apresentou queda relevante de sensibilidade. Essa diferença é discutida em detalhe no artigo completo e nas limitações abaixo; ela reflete a transição de um cenário controlado (200 imagens do PH2) para um cenário de maior escala e variabilidade clínica real (HAM10000).

## Limitações conhecidas e melhorias futuras

1. **Segmentação Otsu antes da extração de features.** O pipeline aplica limiarização Otsu e máscara binária na imagem antes de extrair as 512 features via ResNet18. Como a ResNet foi pré-treinada em imagens naturais do ImageNet, a máscara pode remover informação de borda da lesão (característica central no diagnóstico de melanoma) e afastar a distribuição de pixels do que a rede aprendeu a reconhecer. Um teste de controle recomendado é extrair features da imagem colorida sem máscara e comparar a sensibilidade resultante.
2. **Função de ativação sigmoide.** A topologia profunda (512→256→128→2) combinada com sigmoide pode favorecer saturação de gradiente. Substituir por ReLU nas camadas ocultas é um próximo passo natural.
3. **Cost-Sensitive Learning.** Aplicar penalização assimétrica no erro para a classe minoritária (melanoma), complementando o SMOTE já utilizado no treino.
4. **Diversidade de fototipos de pele.** O HAM10000 tem baixa representatividade de peles mais escuras. Testes cruzados com datasets como PAD-UFES-20 ou DDI ajudariam a validar a robustez do modelo para a população brasileira.

## Estrutura do projeto

```
.
├── Deteccao_ResNet.py          # Pipeline completo (Fase 1 e Fase 2)
├── HAM10000/                    # Não versionado (ver seção Dataset acima)
│   ├── GroundTruth.csv
│   └── images/
├── requirements.txt
└── README.md
```

## Como executar

### Pré-requisitos

- Python 3.9+
- MongoDB rodando localmente (padrão: `mongodb://localhost:27017/`)
- Dataset HAM10000 baixado e organizado em `./HAM10000/images/` com `GroundTruth.csv` na raiz de `./HAM10000/`

### Instalação

```bash
pip install -r requirements.txt
```

### Execução

```bash
python Deteccao_ResNet.py
```

O script executa automaticamente a Fase 1 (pré-processamento e armazenamento no MongoDB) seguida da Fase 2 (extração de features, treinamento e avaliação da MLP).

## Tecnologias utilizadas

- Python
- PyTorch / torchvision (ResNet18 pré-treinada)
- scikit-learn (MLPClassifier, métricas, MinMaxScaler)
- imbalanced-learn (SMOTE)
- OpenCV (pré-processamento de imagens)
- MongoDB + GridFS (armazenamento das imagens e do modelo treinado)
- pandas / numpy

## Referência de comparação

BARROS, W. K. P.; MORAIS, D. S.; FERNANDES, M. A. C. Detecção de câncer de pele com redes neurais artificiais. In: Congresso Brasileiro de Inteligência Computacional, 13., 2017, Niterói. Anais [...]. Niterói: CBIC, 2017.

## Aviso

Este é um projeto acadêmico desenvolvido para fins de estudo e pesquisa. Não foi validado clinicamente e não deve ser utilizado como ferramenta de diagnóstico real.
