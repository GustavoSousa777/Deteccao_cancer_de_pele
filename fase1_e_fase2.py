import os
import cv2
import numpy as np
import pymongo
import gridfs
import pickle
import openpyxl
from datetime import datetime
from pathlib import Path

# Imports da Fase 2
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
DATASET_PATH  = "./PH2Dataset"
IMG_SIZE      = (224, 224)
MONGO_URI     = "mongodb://localhost:27017/"
DB_NAME       = "cancer_pele_db"
COLLECTION    = "imagens_processadas"



# FASE 1                              
# Pré-processamento e Armazenamento                  


def carregar_labels(dataset_path):
    xlsx_path = Path(dataset_path) / "PH2_dataset.xlsx"
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {xlsx_path}")

    wb = openpyxl.load_workbook(str(xlsx_path))
    ws = wb.active
    labels = {}

    for row in ws.iter_rows(values_only=True):
        img_id = row[0]
        if not img_id or not str(img_id).startswith("IMD"):
            continue

        atypical_nevus = row[3]
        melanoma       = row[4]

        if melanoma == "X":
            classe = "Melanoma"
            label  = 1
        elif atypical_nevus == "X":
            classe = "Atypical Nevus"
            label  = 0
        else:
            classe = "Common Nevus"
            label  = 0

        labels[str(img_id)] = {"classe": classe, "label": label}

    print(f"✅ Labels carregados: {len(labels)} imagens")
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
    img_original = cv2.imread(str(img_path))
    if img_original is None:
        return None

    # 1. Redimensionar para 224×224
    img_resized = cv2.resize(img_original, IMG_SIZE)

    # 2. Escala de cinza (Ck do artigo)
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    # 3. Filtro Gaussiano — remove ruídos
    img_denoised = cv2.GaussianBlur(img_gray, (5, 5), 0)

    # 4. Binarização com Otsu — gera máscara Pk
    _, img_binary = cv2.threshold(
        img_denoised, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 5. Morfologia — abertura + fechamento
    kernel     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    img_opened = cv2.morphologyEx(img_binary, cv2.MORPH_OPEN,  kernel)
    img_closed = cv2.morphologyEx(img_opened, cv2.MORPH_CLOSE, kernel)

    # 6. Aplicar máscara na imagem colorida
    mask_3ch   = cv2.cvtColor(img_closed, cv2.COLOR_GRAY2BGR)
    img_masked = cv2.bitwise_and(img_resized, mask_3ch)

    # 7. Normalização 0-1
    img_normalized = img_resized.astype(np.float32) / 255.0

    return {
        "original":   img_resized,
        "gray":       img_gray,
        "denoised":   img_denoised,
        "binary":     img_binary,
        "morphology": img_closed,
        "masked":     img_masked,
        "normalized": img_normalized,
    }


def augmentar(img):
    """Gera 5 variações — 200 imagens → 1.200 amostras."""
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
    grid_id = fs.put(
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
        aug_grid_id = fs.put(
            para_jpg_bytes(aug_img),
            filename=img_id + "_" + aug_type + ".jpg"
        )
        aug_doc["gridfs_id"] = aug_grid_id
        col.insert_one(aug_doc)


def executar_fase1():
    print("=" * 60)
    print("  FASE 1 — Pré-processamento e Armazenamento PH2")
    print("  Projeto: Detecção de Câncer de Pele | UNDB 2026.1")
    print("=" * 60 + "\n")

    labels               = carregar_labels(DATASET_PATH)
    client, db, fs, col  = conectar_mongo()

    print("🗑️  Limpando coleção anterior no MongoDB...")
    col.drop()
    print("✅ Pronto.\n")

    images_root = Path(DATASET_PATH) / "PH2 Dataset images"
    imgs_paths  = list(images_root.rglob("*_Dermoscopic_Image/*.bmp"))
    total       = len(imgs_paths)

    print(f"📁 Imagens dermoscópicas encontradas: {total}\n")
    if total == 0:
        print("❌ Nenhuma imagem encontrada!")
        client.close()
        return

    sucesso = erros = melanomas = nao_melanom = 0

    for i, img_path in enumerate(sorted(imgs_paths), 1):
        img_id     = img_path.stem
        info_label = labels.get(img_id)

        if info_label is None:
            print(f"[{i:03d}/{total}] {img_id} → ⚠️  Label não encontrado, pulando.")
            erros += 1
            continue

        print(f"[{i:03d}/{total}] {img_id} | {info_label['classe']:<15} | label={info_label['label']}", end=" ... ")

        imgs_dict = preprocessar_imagem(img_path)
        if imgs_dict is None:
            print("❌ Erro ao carregar imagem")
            erros += 1
            continue

        aug_list = augmentar(imgs_dict["masked"])
        salvar_no_mongo(col, fs, img_id, info_label, imgs_dict, aug_list)

        sucesso     += 1
        melanomas   += info_label["label"] == 1
        nao_melanom += info_label["label"] == 0
        print("✅")

    print("\n📌 Criando índices no MongoDB...")
    col.create_index("label")
    col.create_index("is_augmented")
    col.create_index("classe")
    col.create_index("nome")
    print("✅ Índices criados.")

    total_docs = col.count_documents({})
    orig_docs  = col.count_documents({"is_augmented": False})
    aug_docs   = col.count_documents({"is_augmented": True})

    print("\n" + "=" * 60)
    print("  ✅ FASE 1 CONCLUÍDA COM SUCESSO!")
    print("=" * 60)
    print(f"  Imagens processadas : {sucesso} | Erros: {erros}")
    print(f"  ├─ Melanomas        : {melanomas}")
    print(f"  └─ Não-melanomas    : {nao_melanom}")
    print(f"  Documentos MongoDB  : {total_docs} (orig: {orig_docs} | aug: {aug_docs})")
    print("=" * 60)
    print("\n🚀 Banco pronto para a FASE 2!\n")
    client.close()



# FASE 2                               
# MEC — Extração de Descritores + MLP-BP + Avaliação      


def extrair_descritores(img_colorida, img_binaria):
    """
    MEC — Módulo Extrator de Características (Barros et al.)
    Extrai 9 descritores clínicos:
      d0 = simetria X  | d1 = simetria Y  | d2 = diâmetro
      d3 = média R     | d4 = variância R
      d5 = média G     | d6 = variância G
      d7 = média B     | d8 = variância B
    """
    contornos, _ = cv2.findContours(
        img_binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contornos:
        return [0.0] * 9

    contorno = max(contornos, key=cv2.contourArea)
    momentos = cv2.moments(contorno)
    if momentos["m00"] == 0:
        return [0.0] * 9

    cx = int(momentos["m10"] / momentos["m00"])
    cy = int(momentos["m01"] / momentos["m00"])

    # d0, d1 — Simetria X e Y
    d0 = abs(float(np.sum(img_binaria[:cy, :])) - float(np.sum(img_binaria[cy:, :])))
    d1 = abs(float(np.sum(img_binaria[:, :cx])) - float(np.sum(img_binaria[:, cx:])))

    # d2 — Diâmetro
    (_, _), raio = cv2.minEnclosingCircle(contorno)
    d2 = float(raio * 2)

    # d3 a d8 — Média e variância RGB
    mask_bool = img_binaria > 0
    L = np.sum(mask_bool)
    if L == 0:
        return [0.0] * 9

    canal_b = img_colorida[:, :, 0].astype(np.float32)
    canal_g = img_colorida[:, :, 1].astype(np.float32)
    canal_r = img_colorida[:, :, 2].astype(np.float32)

    d3 = float(np.sum(canal_r[mask_bool]) / L)
    d5 = float(np.sum(canal_g[mask_bool]) / L)
    d7 = float(np.sum(canal_b[mask_bool]) / L)
    d4 = float(np.sum(((canal_r[mask_bool] - d3) ** 2)) / L)
    d6 = float(np.sum(((canal_g[mask_bool] - d5) ** 2)) / L)
    d8 = float(np.sum(((canal_b[mask_bool] - d7) ** 2)) / L)

    return [d0, d1, d2, d3, d4, d5, d6, d7, d8]


def carregar_dados_treino(col):
    print("📦 Carregando imagens do MongoDB...")
    X = []
    y = []
    docs  = list(col.find({}))
    total = len(docs)
    print(f"   Total de documentos: {total}")
    print("   Extraindo descritores...\n")

    erros = 0
    for i, doc in enumerate(docs, 1):
        try:
            img_masked = pickle.loads(doc["masked"])
            img_binary = pickle.loads(doc["binary"]) if "binary" in doc else None

            # Augmentações não têm binary — recalcula
            if img_binary is None:
                img_gray = cv2.cvtColor(img_masked, cv2.COLOR_BGR2GRAY)
                img_blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
                _, img_binary = cv2.threshold(
                    img_blur, 0, 255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )

            descritores = extrair_descritores(img_masked, img_binary)
            X.append(descritores)
            y.append(doc["label"])

            if i % 100 == 0:
                print(f"   [{i}/{total}] processados...")

        except Exception:
            erros += 1

    print(f"\n✅ Descritores extraídos: {len(X)} imagens | Erros: {erros}")
    return np.array(X), np.array(y)


def treinar_mlp(X_treino, y_treino):
    """
    MLP com adam + SMOTE para corrigir desbalanceamento.
    Arquitetura mantida do artigo: 9 → [10] → [24] → 2
    """
    print("⚖️  Aplicando SMOTE para balancear melanomas...")
    print(f"   Antes  → Melanomas: {np.sum(y_treino==1)} | Não-mel: {np.sum(y_treino==0)}")

    # SMOTE cria exemplos sintéticos de melanoma para igualar as classes
    smote    = SMOTE(random_state=42)
    X_bal, y_bal = smote.fit_resample(X_treino, y_treino)

    print(f"   Depois → Melanomas: {np.sum(y_bal==1)} | Não-mel: {np.sum(y_bal==0)}\n")

    print("🧠 Treinando MLP-BP...")
    print("   Arquitetura : 9 → [10] → [24] → 2")
    print("   Solver      : Adam (convergência superior ao SGD)")
    print("   Ativação    : Sigmoid")
    print("   Learning    : 0.001\n")

    mlp = MLPClassifier(
        hidden_layer_sizes = (10, 24),    # igual ao artigo
        activation         = "logistic",  # sigmoid — igual ao artigo
        solver             = "adam",      # adam converge muito melhor que SGD
        learning_rate_init = 0.001,       # padrão recomendado para adam
        tol                = 0.000001,    # erro mínimo do artigo
        max_iter           = 50000,       # máximo de épocas — igual ao artigo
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
    print("  📈 RESULTADOS DO MODELO")
    print("=" * 60)
    print(f"  Acurácia       : {acuracia * 100:.1f}%")
    print(f"  Precisão       : {precisao * 100:.1f}%")
    print(f"  Sensibilidade  : {sensibilidade * 100:.1f}%")
    print(f"  Especificidade : {especificidade * 100:.1f}%")
    print(f"  F1-Score       : {f1 * 100:.1f}%")
    print("=" * 60)
    print(f"\n  Referência do artigo:")
    print(f"  Precisão 90% | Especificidade 90.9% | Sensibilidade 87.5%")
    print("\n  Matriz de Confusão:")
    print(f"  {'':>15} Pred. Não-Mel.  Pred. Melanoma")
    print(f"  {'Real Não-Mel.':>15}      {cm[0][0]:>4}            {cm[0][1]:>4}")
    print(f"  {'Real Melanoma':>15}      {cm[1][0]:>4}            {cm[1][1]:>4}")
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
        "data_treino":     datetime.now(),
        "arquitetura":     "MLP 9→[10]→[24]→2",
        "solver":          "adam",
        "ativacao":        "sigmoid",
        "learning_rate":   0.001,
        "epocas":          mlp.n_iter_,
        "loss_final":      float(mlp.loss_),
        "acuracia":        metricas["acuracia"],
        "precisao":        metricas["precisao"],
        "sensibilidade":   metricas["sensibilidade"],
        "especificidade":  metricas["especificidade"],
        "f1":              metricas["f1"],
        "matriz_confusao": metricas["matriz_confusao"],
        "mlp_pickle":      pickle.dumps(mlp),
        "scaler_pickle":   pickle.dumps(scaler),
    }
    col_modelo.insert_one(doc_modelo)
    print("✅ Modelo salvo na coleção 'modelo_treinado'!\n")


def executar_fase2():
    print("=" * 60)
    print("  FASE 2 — MEC + MLP-BP + Avaliação")
    print("  Projeto: Detecção de Câncer de Pele | UNDB 2026.1")
    print("=" * 60 + "\n")

    client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    db  = client[DB_NAME]
    col = db[COLLECTION]

    # Passo 1 — Extrair os 9 descritores (MEC)
    X, y = carregar_dados_treino(col)
    print(f"   Shape X : {X.shape} | Melanomas: {np.sum(y==1)} | Não-mel: {np.sum(y==0)}\n")

    # Passo 2 — Normalizar descritores entre 0 e 1
    print("🔧 Normalizando descritores (0 a 1)...")
    scaler = MinMaxScaler()
    X_norm = scaler.fit_transform(X)
    print("✅ Descritores normalizados!\n")

    # Passo 3 — Dividir: 70% treino | 15% validação | 15% teste
    print("✂️  Dividindo dataset: 70% treino | 15% validação | 15% teste...")
    X_treino, X_resto, y_treino, y_resto = train_test_split(
        X_norm, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_teste, y_val, y_teste = train_test_split(
        X_resto, y_resto, test_size=0.50, random_state=42, stratify=y_resto
    )
    print(f"   Treino    : {len(X_treino)} | Validação: {len(X_val)} | Teste: {len(X_teste)}\n")

    # Passo 4 — Treinar MLP com SMOTE + adam
    mlp = treinar_mlp(X_treino, y_treino)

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
    print(f"  Acurácia final : {metricas['acuracia'] * 100:.1f}%")
    print(f"  Meta do artigo : 90.0%")
    diferenca = (metricas["acuracia"] - 0.90) * 100
    if diferenca >= 0:
        print(f"  Resultado      : ✅ Superou o artigo em {diferenca:.1f}%!")
    else:
        print(f"  Resultado      : ⚠️  Abaixo do artigo em {abs(diferenca):.1f}%")
    print("=" * 60)
    print("\n🎉 PROJETO CONCLUÍDO — Modelo salvo no MongoDB!")
    print("   Coleção: modelo_treinado")
    client.close()



# EXECUÇÃO PRINCIPAL                      
# Roda automaticamente Fase 1 + Fase 2 ao executar         


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  PROJETO — Detecção de Câncer de Pele com IA")
    print("  UNDB 2026.1 — Inteligência Artificial")
    print("=" * 60 + "\n")

    executar_fase1()
    executar_fase2()
