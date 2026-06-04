import os
import cv2
import numpy as np
import pymongo
import gridfs
import pickle
import pandas as pd
from datetime import datetime
from pathlib import Path

# Transfer Learning — ResNet18
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from torch import nn

# Fase 2 — MLP + Avaliação
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE


# CONFIGURAÇÕES

DATASET_PATH = "./HAM10000"
IMG_SIZE     = (224, 224)        # tamanho exigido pela ResNet
MONGO_URI    = "mongodb://localhost:27017/"
DB_NAME      = "cancer_pele_db"
COLLECTION   = "imagens_processadas"


# RESNET — Carrega uma única vez na memória
# A ResNet18 pré-treinada no ImageNet extrai 512 features


print("🔄 Carregando ResNet18 pré-treinada...")
_resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
_resnet = nn.Sequential(*list(_resnet.children())[:-1])  # remove a camada final
_resnet.eval()

# Transforma a imagem para o formato que a ResNet espera
_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],   # média do ImageNet
        std =[0.229, 0.224, 0.225]    # desvio padrão do ImageNet
    )
])
print("✅ ResNet18 carregada!\n")


# FASE 1
# Pré-processamento e Armazenamento do HAM10000


def carregar_labels(dataset_path):
    """
    Lê o GroundTruth.csv do HAM10000.
    Formato one-hot: image, MEL, NV, BCC, AKIEC, BKL, DF, VASC
    MEL = 1  →  Melanoma  (label 1)
    Outros   →  Não-Melanoma (label 0)
    """
    csv_path = Path(dataset_path) / "GroundTruth.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV não encontrado: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"📋 CSV carregado: {len(df)} linhas | Colunas: {list(df.columns)}")

    labels = {}
    for _, row in df.iterrows():
        img_id = str(row["image"]).strip()
        mel    = int(row["MEL"]) if "MEL" in df.columns else 0

        if mel == 1:
            label  = 1
            classe = "Melanoma"
        else:
            label  = 0
            classe = "Nao-Melanoma"

        labels[img_id] = {"classe": classe, "label": label}

    melanomas     = sum(1 for v in labels.values() if v["label"] == 1)
    nao_melanomas = sum(1 for v in labels.values() if v["label"] == 0)

    print(f"✅ Labels carregados: {len(labels)} imagens")
    print(f"   Melanomas     : {melanomas}")
    print(f"   Não-Melanomas : {nao_melanomas}\n")
    return labels


def conectar_mongo():
    print("🔌 Conectando ao MongoDB...")
    try:
        client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        client.server_info()
        db  = client[DB_NAME]
        fs  = gridfs.GridFS(db)
        col = db[COLLECTION]
        print("✅ MongoDB conectado!\n")
        return client, db, fs, col
    except Exception as e:
        print(f"❌ Erro ao conectar no MongoDB: {e}")
        exit(1)


def preprocessar_imagem(img_path):
    """
    Pipeline de pré-processamento (Barros et al.):
    1. Redimensionar para 224x224  (exigido pela ResNet)
    2. Escala de cinza
    3. Filtro Gaussiano (remoção de ruído)
    4. Binarização Otsu
    5. Morfologia — abertura + fechamento
    6. Máscara na imagem colorida
    7. Normalização 0-1
    """
    img_original = cv2.imread(str(img_path))
    if img_original is None:
        return None

    img_resized  = cv2.resize(img_original, IMG_SIZE)
    img_gray     = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    img_denoised = cv2.GaussianBlur(img_gray, (5, 5), 0)

    _, img_binary = cv2.threshold(
        img_denoised, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    img_opened = cv2.morphologyEx(img_binary, cv2.MORPH_OPEN,  kernel)
    img_closed = cv2.morphologyEx(img_opened, cv2.MORPH_CLOSE, kernel)

    mask_3ch   = cv2.cvtColor(img_closed, cv2.COLOR_GRAY2BGR)
    img_masked = cv2.bitwise_and(img_resized, mask_3ch)
    img_norm   = img_resized.astype(np.float32) / 255.0

    return {
        "original":   img_resized,
        "gray":       img_gray,
        "denoised":   img_denoised,
        "binary":     img_binary,
        "morphology": img_closed,
        "masked":     img_masked,
        "normalized": img_norm,
    }


def augmentar(img):
    """
    Gera 5 variações por imagem:
    Rotações 90°, 180°, 270° + Flip horizontal + Flip vertical
    Total: 1 original + 5 augmentadas = 6 por imagem
    """
    augmentadas = []
    h, w   = img.shape[:2]
    centro = (w // 2, h // 2)

    for angulo in [90, 180, 270]:
        M   = cv2.getRotationMatrix2D(centro, angulo, 1.0)
        rot = cv2.warpAffine(img, M, (w, h))
        augmentadas.append(("rot_" + str(angulo), rot))

    augmentadas.append(("flip_h", cv2.flip(img, 1)))
    augmentadas.append(("flip_v", cv2.flip(img, 0)))
    return augmentadas


def salvar_no_mongo(col, fs, img_id, info_label, imgs_dict, aug_list):
    def serializar(arr):
        return pickle.dumps(arr)

    def para_jpg_bytes(img):
        if img.dtype == np.float32:
            img = (img * 255).astype(np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        return buf.tobytes()

    doc = {
        "nome":          img_id,
        "label":         info_label["label"],
        "classe":        info_label["classe"],
        "is_augmented":  False,
        "aug_type":      "original",
        "img_size":      list(IMG_SIZE),
        "data_processo": datetime.now(),
        "gray":          serializar(imgs_dict["gray"]),
        "binary":        serializar(imgs_dict["binary"]),
        "morphology":    serializar(imgs_dict["morphology"]),
        "masked":        serializar(imgs_dict["masked"]),
        "normalized":    serializar(imgs_dict["normalized"]),
    }
    grid_id          = fs.put(
        para_jpg_bytes(imgs_dict["original"]),
        filename=img_id + "_original.jpg"
    )
    doc["gridfs_id"] = grid_id
    col.insert_one(doc)

    for aug_type, aug_img in aug_list:
        aug_norm = aug_img.astype(np.float32) / 255.0
        aug_doc  = {
            "nome":          img_id + "_" + aug_type,
            "label":         info_label["label"],
            "classe":        info_label["classe"],
            "is_augmented":  True,
            "aug_type":      aug_type,
            "img_size":      list(IMG_SIZE),
            "data_processo": datetime.now(),
            "masked":        serializar(aug_img),
            "normalized":    serializar(aug_norm),
        }
        aug_grid_id          = fs.put(
            para_jpg_bytes(aug_img),
            filename=img_id + "_" + aug_type + ".jpg"
        )
        aug_doc["gridfs_id"] = aug_grid_id
        col.insert_one(aug_doc)


def executar_fase1():
    print("=" * 60)
    print("  FASE 1 — Pré-processamento HAM10000")
    print("  Projeto: Detecção de Câncer de Pele | UNDB 2026.1")
    print("=" * 60 + "\n")

    labels              = carregar_labels(DATASET_PATH)
    client, db, fs, col = conectar_mongo()

    print("🗑️  Limpando coleção anterior no MongoDB...")
    col.drop()
    print("✅ Pronto.\n")

    images_root = Path(DATASET_PATH) / "images"
    imgs_paths  = list(images_root.rglob("*.jpg")) + list(images_root.rglob("*.png"))
    total       = len(imgs_paths)

    print(f"📁 Imagens encontradas: {total}\n")
    if total == 0:
        print("❌ Nenhuma imagem encontrada em ./HAM10000/images/")
        client.close()
        return

    sucesso = erros = melanomas = nao_melanom = 0

    for i, img_path in enumerate(sorted(imgs_paths), 1):
        img_id     = img_path.stem
        info_label = labels.get(img_id)

        if info_label is None:
            erros += 1
            continue

        if i % 100 == 0 or i == 1:
            print(f"[{i:05d}/{total}] {img_id} | {info_label['classe']:<15} | label={info_label['label']}")

        imgs_dict = preprocessar_imagem(img_path)
        if imgs_dict is None:
            erros += 1
            continue

        aug_list = augmentar(imgs_dict["masked"])
        salvar_no_mongo(col, fs, img_id, info_label, imgs_dict, aug_list)

        sucesso += 1
        if info_label["label"] == 1:
            melanomas   += 1
        else:
            nao_melanom += 1

    print(f"\n{'=' * 60}")
    print(f"  ✅ FASE 1 CONCLUÍDA")
    print(f"  Originais  : {sucesso} imagens")
    print(f"  Com aug.   : {sucesso * 6} imagens totais no MongoDB")
    print(f"  Melanomas  : {melanomas}")
    print(f"  Não-Mel.   : {nao_melanom}")
    print(f"  Erros      : {erros}")
    print(f"{'=' * 60}\n")
    client.close()



# FASE 2
# Transfer Learning (ResNet18) + MLP-BP + Avaliação
#
# FLUXO:
# Imagem → ResNet18 (512 features) → MLP-BP → Resultado
#
# A ResNet substitui o MEC manual de 9 descritores.
# Ela extrai automaticamente 512 características profundas
# aprendidas em milhões de imagens (ImageNet).


def extrair_features_resnet(img_colorida):
    """
    Transfer Learning — ResNet18 pré-treinada.

    Substitui completamente o MEC manual (9 descritores).
    A ResNet extrai 512 features automáticas e profundas
    a partir da imagem colorida 224x224.

    Processo:
    1. Converte imagem BGR (OpenCV) para RGB (PyTorch)
    2. Aplica as transformações do ImageNet (normalização)
    3. Passa pela ResNet sem a última camada
    4. Retorna vetor de 512 features
    """
    # OpenCV usa BGR, PyTorch usa RGB — precisa converter
    img_rgb = cv2.cvtColor(img_colorida, cv2.COLOR_BGR2RGB)

    # Garante que a imagem está em uint8 para o transform
    if img_rgb.dtype != np.uint8:
        img_rgb = (img_rgb * 255).astype(np.uint8)

    # Aplica transformações do ImageNet
    img_tensor = _transform(img_rgb).unsqueeze(0)  # adiciona dimensão batch

    # Extrai features sem gradiente (não está treinando a ResNet)
    with torch.no_grad():
        features = _resnet(img_tensor)

    # Retorna vetor de 512 números
    return features.squeeze().numpy()


def carregar_dados_treino_resnet(col, batch_size=500):
    """
    Carrega imagens do MongoDB em LOTES (batches) para evitar MemoryError.
    Processa batch_size documentos por vez, liberando memória entre os lotes.
    Extrai 512 features via ResNet18 para cada imagem.
    """
    print("📦 Carregando imagens do MongoDB em lotes...")
    print(f"   🔄 Extraindo 512 features via ResNet18...")
    print(f"   📦 Tamanho do lote: {batch_size} imagens por vez\n")

    total = col.count_documents({})
    print(f"   Total de documentos: {total}\n")

    X     = []
    y     = []
    erros = 0
    i     = 0

    # Processa em lotes usando skip/limit — nunca carrega tudo na RAM
    for offset in range(0, total, batch_size):
        lote = list(col.find({}).skip(offset).limit(batch_size))

        for doc in lote:
            i += 1
            try:
                img_masked = pickle.loads(doc["masked"])

                # Garante tamanho 224x224 para a ResNet
                if img_masked.shape[:2] != (224, 224):
                    img_masked = cv2.resize(img_masked, (224, 224))

                # Extrai 512 features via ResNet (Transfer Learning)
                features = extrair_features_resnet(img_masked)

                X.append(features)
                y.append(doc["label"])

            except Exception:
                erros += 1

        print(f"   [{min(offset + batch_size, total):05d}/{total}] features extraídas...")

        # Libera memória do lote processado
        del lote

    print(f"\n✅ Features extraídas: {len(X)} imagens | Erros: {erros}")
    print(f"   Shape de cada amostra: 512 features (ResNet18)\n")
    return np.array(X), np.array(y)


def treinar_mlp_resnet(X_treino, y_treino):
    """
    MLP-BP adaptado para receber 512 features da ResNet.

    Arquitetura:
    512 entradas (ResNet) → [256] → [128] → 2 saídas

    Camadas maiores que o artigo original porque
    agora temos 512 features ao invés de 9 descritores.
    """
    print("⚖️  Aplicando SMOTE para balancear melanomas...")
    print(f"   Antes  → Melanomas: {np.sum(y_treino==1)} | Não-mel: {np.sum(y_treino==0)}")

    smote        = SMOTE(random_state=42)
    X_bal, y_bal = smote.fit_resample(X_treino, y_treino)

    print(f"   Depois → Melanomas: {np.sum(y_bal==1)} | Não-mel: {np.sum(y_bal==0)}\n")

    print("🧠 Treinando MLP-BP com features da ResNet18...")
    print("   Fluxo       : Imagem → ResNet18 (512) → MLP-BP → Resultado")
    print("   Arquitetura : 512 → [256] → [128] → 2")
    print("   Solver      : Adam")
    print("   Ativação    : Sigmoid")
    print("   Learning    : 0.001\n")

    mlp = MLPClassifier(
        hidden_layer_sizes = (256, 128),   # maior que o artigo pois temos 512 entradas
        activation         = "logistic",   # sigmoid — mesmo do artigo
        solver             = "adam",
        learning_rate_init = 0.001,
        tol                = 0.000001,     # mesmo critério de parada do artigo
        max_iter           = 50000,        # mesmo máximo de épocas do artigo
        random_state       = 42,
        verbose            = False
    )

    mlp.fit(X_bal, y_bal)

    print(f"✅ Treinamento concluído!")
    print(f"   Épocas necessárias : {mlp.n_iter_}")
    print(f"   Loss final         : {mlp.loss_:.6f}\n")
    return mlp


def avaliar_modelo(mlp, X_teste, y_teste):
    print("📊 Avaliando o modelo...")
    y_pred = mlp.predict(X_teste)

    acuracia = accuracy_score(y_teste, y_pred)
    precisao = precision_score(y_teste, y_pred, zero_division=0)
    recall   = recall_score(y_teste, y_pred, zero_division=0)
    f1       = f1_score(y_teste, y_pred, zero_division=0)
    cm       = confusion_matrix(y_teste, y_pred)

    if cm.shape == (2, 2):
        VN = cm[0][0]; FP = cm[0][1]
        FN = cm[1][0]; VP = cm[1][1]
        especificidade = VN / (VN + FP) if (VN + FP) > 0 else 0
        sensibilidade  = VP / (VP + FN) if (VP + FN) > 0 else 0
    else:
        especificidade = 0
        sensibilidade  = recall

    print("\n" + "=" * 60)
    print("  📈 RESULTADOS — ResNet18 + MLP-BP | HAM10000")
    print("=" * 60)
    print(f"  Acurácia       : {acuracia * 100:.1f}%")
    print(f"  Precisão       : {precisao * 100:.1f}%")
    print(f"  Sensibilidade  : {sensibilidade * 100:.1f}%")
    print(f"  Especificidade : {especificidade * 100:.1f}%")
    print(f"  F1-Score       : {f1 * 100:.1f}%")
    print("=" * 60)
    print(f"\n  Referência do artigo base (PH2 + 9 descritores):")
    print(f"  Precisão 90% | Especificidade 90.9% | Sensibilidade 87.5%")
    print("\n  Matriz de Confusão:")
    print(f"  {'':>15} Pred. Não-Mel.  Pred. Melanoma")
    print(f"  {'Real Não-Mel.':>15}      {cm[0][0]:>6}          {cm[0][1]:>6}")
    print(f"  {'Real Melanoma':>15}      {cm[1][0]:>6}          {cm[1][1]:>6}")
    print("\n" + classification_report(
        y_teste, y_pred,
        target_names=["Não-Melanoma", "Melanoma"],
        zero_division=0
    ))

    return {
        "acuracia":        acuracia,
        "precisao":        precisao,
        "sensibilidade":   sensibilidade,
        "especificidade":  especificidade,
        "f1":              f1,
        "matriz_confusao": cm.tolist(),
    }


def salvar_modelo_mongo(db, mlp, scaler, metricas):
    print("💾 Salvando modelo no MongoDB...")
    col_modelo = db["modelo_treinado"]
    col_modelo.drop()

    doc_modelo = {
        "data_treino":      datetime.now(),
        "dataset":          "HAM10000",
        "pipeline":         "ResNet18 (512 features) → MLP-BP",
        "arquitetura_mlp":  "512 → [256] → [128] → 2",
        "transfer_learning":"ResNet18 ImageNet",
        "solver":           "adam",
        "ativacao":         "sigmoid",
        "learning_rate":    0.001,
        "epocas":           mlp.n_iter_,
        "loss_final":       float(mlp.loss_),
        "acuracia":         metricas["acuracia"],
        "precisao":         metricas["precisao"],
        "sensibilidade":    metricas["sensibilidade"],
        "especificidade":   metricas["especificidade"],
        "f1":               metricas["f1"],
        "matriz_confusao":  metricas["matriz_confusao"],
        "mlp_pickle":       pickle.dumps(mlp),
        "scaler_pickle":    pickle.dumps(scaler),
    }
    col_modelo.insert_one(doc_modelo)
    print("✅ Modelo salvo na coleção 'modelo_treinado'!\n")


def executar_fase2():
    print("=" * 60)
    print("  FASE 2 — Transfer Learning + MLP-BP | HAM10000")
    print("  Pipeline: Imagem → ResNet18 → MLP-BP → Resultado")
    print("  Projeto : Detecção de Câncer de Pele | UNDB 2026.1")
    print("=" * 60 + "\n")

    client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    db     = client[DB_NAME]
    col    = db[COLLECTION]

    # Passo 1 — Extrair 512 features via ResNet18 (Transfer Learning)
    X, y = carregar_dados_treino_resnet(col)
    print(f"   Shape X : {X.shape} | Melanomas: {np.sum(y==1)} | Não-mel: {np.sum(y==0)}\n")

    # Passo 2 — Normalizar features entre 0 e 1
    print("🔧 Normalizando features (0 a 1)...")
    scaler = MinMaxScaler()
    X_norm = scaler.fit_transform(X)
    print("✅ Features normalizadas!\n")

    # Passo 3 — Dividir: 70% treino | 15% validação | 15% teste
    print("✂️  Dividindo dataset: 70% treino | 15% validação | 15% teste...")
    X_treino, X_resto, y_treino, y_resto = train_test_split(
        X_norm, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_teste, y_val, y_teste = train_test_split(
        X_resto, y_resto, test_size=0.50, random_state=42, stratify=y_resto
    )
    print(f"   Treino    : {len(X_treino)} | Validação: {len(X_val)} | Teste: {len(X_teste)}\n")

    # Passo 4 — Treinar MLP com SMOTE + features da ResNet
    mlp = treinar_mlp_resnet(X_treino, y_treino)

    # Passo 5 — Verificar na validação
    acc_val = accuracy_score(y_val, mlp.predict(X_val))
    print(f"🔍 Acurácia na validação: {acc_val * 100:.1f}%\n")

    # Passo 6 — Avaliar no teste
    metricas = avaliar_modelo(mlp, X_teste, y_teste)

    # Passo 7 — Salvar no MongoDB
    salvar_modelo_mongo(db, mlp, scaler, metricas)

    print("=" * 60)
    print("  ✅ FASE 2 CONCLUÍDA COM SUCESSO!")
    print("=" * 60)
    print(f"  Pipeline       : ResNet18 → MLP-BP")
    print(f"  Acurácia final : {metricas['acuracia'] * 100:.1f}%")
    print(f"  Meta do artigo : 90.0%")
    diferenca = (metricas["acuracia"] - 0.90) * 100
    if diferenca >= 0:
        print(f"  Resultado      : ✅ Superou o artigo em {diferenca:.1f}%!")
    else:
        print(f"  Resultado      : ⚠️  Abaixo do artigo em {abs(diferenca):.1f}%")
    print("=" * 60)
    client.close()



# EXECUÇÃO PRINCIPAL


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  PROJETO — Detecção de Câncer de Pele com IA")
    print("  Pipeline : Imagem → ResNet18 → MLP-BP → Resultado")
    print("  Dataset  : HAM10000 (10.015 imagens)")
    print("  UNDB 2026.1 — Inteligência Artificial")
    print("=" * 60 + "\n")

    executar_fase1()
    executar_fase2()