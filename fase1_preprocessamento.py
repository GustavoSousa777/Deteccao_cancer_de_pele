import os
import cv2
import numpy as np
import pymongo
import gridfs
import pickle
import openpyxl
from datetime import datetime
from pathlib import Path

# ─── CONFIGURAÇÕES ────────────────────────────────────────────
# Ajuste o caminho abaixo para onde está sua pasta PH2Dataset
DATASET_PATH  = "./PH2Dataset"
IMG_SIZE      = (224, 224)
MONGO_URI     = "mongodb://localhost:27017/"
DB_NAME       = "cancer_pele_db"
COLLECTION    = "imagens_processadas"


# ─── LER LABELS DO XLSX ───────────────────────────────────────
def carregar_labels(dataset_path):
    """
    Lê o PH2_dataset.xlsx e retorna um dicionário:
      { "IMD003": {"classe": "Common Nevus", "label": 0}, ... }
    """
    xlsx_path = Path(dataset_path) / "PH2_dataset.xlsx"
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {xlsx_path}")

    wb = openpyxl.load_workbook(str(xlsx_path))
    ws = wb.active

    labels = {}
    for row in ws.iter_rows(values_only=True):
        img_id = row[0]
        # Só processa linhas que começam com "IMD"
        if not img_id or not str(img_id).startswith("IMD"):
            continue

        common_nevus   = row[2]   # col C: 'X' se for Common Nevus
        atypical_nevus = row[3]   # col D: 'X' se for Atypical Nevus
        melanoma       = row[4]   # col E: 'X' se for Melanoma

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


# ─── CONEXÃO COM MONGODB ──────────────────────────────────────
def conectar_mongo():
    print("🔌 Conectando ao MongoDB...")
    try:
        client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        client.server_info()  # Testa a conexão
        db  = client[DB_NAME]
        fs  = gridfs.GridFS(db)
        col = db[COLLECTION]
        print("✅ MongoDB conectado!\n")
        return client, db, fs, col
    except Exception as e:
        print(f"❌ Erro ao conectar no MongoDB: {e}")
        print("   Verifique se o MongoDB está rodando!")
        exit(1)


# ─── PRÉ-PROCESSAMENTO ────────────────────────────────────────
def preprocessar_imagem(img_path):
    """
    Pipeline completo de pré-processamento baseado no artigo:
    Barros et al. — Detecção de Câncer de Pele com RNAs (CBIC)
    """
    # 1. Carregar imagem original BMP
    img_original = cv2.imread(str(img_path))
    if img_original is None:
        return None

    # 2. Redimensionar para tamanho padrão do modelo
    img_resized = cv2.resize(img_original, IMG_SIZE)

    # 3. Escala de cinza (Ck do artigo)
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    # 4. Remoção de ruídos — filtro Gaussiano
    img_denoised = cv2.GaussianBlur(img_gray, (5, 5), 0)

    # 5. Binarização com Otsu (threshold automático pelo histograma)
    #    Gera a imagem Pk do artigo
    _, img_binary = cv2.threshold(
        img_denoised, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 6. Operações morfológicas (abertura + fechamento) — artigo seção 3
    #    Abertura: remove saliências finas
    #    Fechamento: preenche lacunas no contorno
    kernel     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    img_opened = cv2.morphologyEx(img_binary, cv2.MORPH_OPEN,  kernel)
    img_closed = cv2.morphologyEx(img_opened, cv2.MORPH_CLOSE, kernel)

    # 7. Aplicar máscara na imagem colorida
    mask_3ch   = cv2.cvtColor(img_closed, cv2.COLOR_GRAY2BGR)
    img_masked = cv2.bitwise_and(img_resized, mask_3ch)

    # 8. Normalização 0-1 — pronto para alimentar o modelo na Fase 2
    img_normalized = img_resized.astype(np.float32) / 255.0

    return {
        "original":   img_resized,    # imagem redimensionada
        "gray":       img_gray,       # escala de cinza
        "denoised":   img_denoised,   # sem ruído
        "binary":     img_binary,     # binarizada (Pk)
        "morphology": img_closed,     # após morfologia (máscara final)
        "masked":     img_masked,     # imagem colorida com máscara
        "normalized": img_normalized, # normalizada — USA NO TREINO
    }


# ─── DATA AUGMENTATION ────────────────────────────────────────
def augmentar(img):
    """
    Gera 5 variações da imagem para aumentar o dataset.
    Aplicado na imagem masked (colorida com máscara).
    """
    augmentadas = []

    # Rotações: 90°, 180°, 270°
    h, w = img.shape[:2]
    centro = (w // 2, h // 2)
    for angulo in [90, 180, 270]:
        M   = cv2.getRotationMatrix2D(centro, angulo, 1.0)
        rot = cv2.warpAffine(img, M, (w, h))
        augmentadas.append(("rot_" + str(angulo), rot))

    # Espelhamento horizontal e vertical
    augmentadas.append(("flip_h", cv2.flip(img, 1)))
    augmentadas.append(("flip_v", cv2.flip(img, 0)))

    return augmentadas


# ─── SALVAR NO MONGODB ────────────────────────────────────────
def salvar_no_mongo(col, fs, img_id, info_label, imgs_dict, aug_list):
    """
    Salva imagem processada + augmentações no MongoDB.

    Estrutura de cada documento:
      - Metadados: nome, label, classe, data
      - Arrays numpy serializados: prontos para carregar no treino
      - GridFS: imagem JPEG para visualização futura
    """

    def serializar(arr):
        return pickle.dumps(arr)

    def para_jpg_bytes(img):
        if img.dtype == np.float32:
            img = (img * 255).astype(np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        return buf.tobytes()

    # ── Documento original ─────────────────────────────────────
    doc = {
        "nome":          img_id,
        "label":         info_label["label"],    # 0 ou 1
        "classe":        info_label["classe"],   # texto da classe
        "is_augmented":  False,
        "aug_type":      "original",
        "img_size":      list(IMG_SIZE),
        "data_processo": datetime.now(),
        # Arrays numpy prontos para o treino
        "gray":          serializar(imgs_dict["gray"]),
        "binary":        serializar(imgs_dict["binary"]),
        "morphology":    serializar(imgs_dict["morphology"]),
        "masked":        serializar(imgs_dict["masked"]),
        "normalized":    serializar(imgs_dict["normalized"]),  # ← usado no treino
    }

    # Salva imagem JPEG original no GridFS
    grid_id = fs.put(
        para_jpg_bytes(imgs_dict["original"]),
        filename=img_id + "_original.jpg"
    )
    doc["gridfs_id"] = grid_id
    col.insert_one(doc)

    # ── Documentos de augmentação ──────────────────────────────
    for aug_type, aug_img in aug_list:
        aug_norm = aug_img.astype(np.float32) / 255.0
        aug_doc = {
            "nome":          img_id + "_" + aug_type,
            "label":         info_label["label"],
            "classe":        info_label["classe"],
            "is_augmented":  True,
            "aug_type":      aug_type,
            "img_size":      list(IMG_SIZE),
            "data_processo": datetime.now(),
            "masked":        serializar(aug_img),
            "normalized":    serializar(aug_norm),  # ← usado no treino
        }
        aug_grid_id = fs.put(
            para_jpg_bytes(aug_img),
            filename=img_id + "_" + aug_type + ".jpg"
        )
        aug_doc["gridfs_id"] = aug_grid_id
        col.insert_one(aug_doc)


# ─── PIPELINE PRINCIPAL ───────────────────────────────────────
def main():
    print("=" * 60)
    print("  FASE 1 — Pré-processamento e Armazenamento PH2")
    print("  Projeto: Detecção de Câncer de Pele | UNDB 2026.1")
    print("=" * 60 + "\n")

    # 1. Carregar labels do xlsx
    print("📋 Lendo labels do PH2_dataset.xlsx...")
    labels = carregar_labels(DATASET_PATH)

    # 2. Conectar ao MongoDB
    client, db, fs, col = conectar_mongo()

    # 3. Limpar coleção anterior
    print("🗑️  Limpando coleção anterior no MongoDB...")
    col.drop()
    print("✅ Pronto.\n")

    # 4. Buscar todas as imagens dermoscópicas
    #    Estrutura: PH2Dataset/PH2 Dataset images/IMDxxx/IMDxxx_Dermoscopic_Image/IMDxxx.bmp
    images_root = Path(DATASET_PATH) / "PH2 Dataset images"
    imgs_paths  = list(images_root.rglob("*_Dermoscopic_Image/*.bmp"))

    total = len(imgs_paths)
    print(f"📁 Imagens dermoscópicas encontradas: {total}\n")

    if total == 0:
        print("❌ Nenhuma imagem encontrada!")
        print(f"   Verifique se o caminho está correto: {images_root}")
        client.close()
        return

    # Contadores para relatório final
    sucesso     = 0
    erros       = 0
    melanomas   = 0
    nao_melanom = 0

    # 5. Processar cada imagem
    for i, img_path in enumerate(sorted(imgs_paths), 1):
        img_id = img_path.stem  # ex: "IMD003"

        # Buscar label no xlsx
        info_label = labels.get(img_id)
        if info_label is None:
            print(f"[{i:03d}/{total}] {img_id} → ⚠️  Label não encontrado, pulando.")
            erros += 1
            continue

        print(f"[{i:03d}/{total}] {img_id} | {info_label['classe']:<15} | label={info_label['label']}", end=" ... ")

        # Pré-processar
        imgs_dict = preprocessar_imagem(img_path)
        if imgs_dict is None:
            print("❌ Erro ao carregar imagem")
            erros += 1
            continue

        # Augmentação
        aug_list = augmentar(imgs_dict["masked"])

        # Salvar no MongoDB
        salvar_no_mongo(col, fs, img_id, info_label, imgs_dict, aug_list)

        # Atualizar contadores
        sucesso += 1
        if info_label["label"] == 1:
            melanomas += 1
        else:
            nao_melanom += 1

        print("✅")

    # 6. Criar índices para acesso rápido no treino
    print("\n📌 Criando índices no MongoDB...")
    col.create_index("label")
    col.create_index("is_augmented")
    col.create_index("classe")
    col.create_index("nome")
    print("✅ Índices criados.")

    # 7. Relatório final
    total_docs = col.count_documents({})
    orig_docs  = col.count_documents({"is_augmented": False})
    aug_docs   = col.count_documents({"is_augmented": True})
    mel_docs   = col.count_documents({"label": 1, "is_augmented": False})
    nmel_docs  = col.count_documents({"label": 0, "is_augmented": False})

    print("\n" + "=" * 60)
    print("  ✅ FASE 1 CONCLUÍDA COM SUCESSO!")
    print("=" * 60)
    print(f"  Imagens processadas    : {sucesso}")
    print(f"  Erros                  : {erros}")
    print(f"  ├─ Melanomas           : {melanomas}")
    print(f"  └─ Não-melanomas       : {nao_melanom}")
    print(f"  Documentos no MongoDB  :")
    print(f"  ├─ Originais           : {orig_docs}")
    print(f"  ├─ Augmentados         : {aug_docs}")
    print(f"  └─ TOTAL               : {total_docs}")
    print(f"  Banco                  : {DB_NAME}")
    print(f"  Coleção                : {COLLECTION}")
    print("=" * 60)
    print("\n🚀 Banco pronto para a FASE 2 — Treinamento da IA!")
    print("   Para carregar no treino use o campo: 'normalized'")
    print("   Label: 0 = não-melanoma | 1 = melanoma")

    client.close()


if __name__ == "__main__":
    main()
