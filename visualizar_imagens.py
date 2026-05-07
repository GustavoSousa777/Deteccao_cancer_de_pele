"""
=============================================================
 VISUALIZADOR — Imagens do MongoDB (cancer_pele_db)
 Salva as etapas de pré-processamento em: ./imagens_tratadas/
=============================================================
 Estrutura de pastas gerada:
   imagens_tratadas/
   ├── IMD002/
   │   ├── processamento/
   │   │   ├── original_gray.jpg
   │   │   ├── original_binary.jpg
   │   │   ├── original_morphology.jpg
   │   │   ├── original_masked.jpg
   │   │   └── original_normalized.jpg
   │   └── augmentation/
   │       ├── rot_90_gridfs.jpg
   │       ├── rot_180_gridfs.jpg
   │       ├── rot_270_gridfs.jpg
   │       ├── flip_h_gridfs.jpg
   │       └── flip_v_gridfs.jpg
   ├── IMD003/
   │   ├── processamento/
   │   └── augmentation/
   └── ...
=============================================================
 Como usar:
   python visualizar_imagens.py              ← 10 imagens base
   python visualizar_imagens.py --limite 5   ← 5 imagens base
   python visualizar_imagens.py --nome IMD002
   python visualizar_imagens.py --label 1    ← só melanomas
   python visualizar_imagens.py --todos      ← todas as 200
=============================================================
"""

import os
import cv2
import pickle
import argparse
import numpy as np
import pymongo
import gridfs

# ─── CONFIGURAÇÕES ────────────────────────────────────────────
MONGO_URI    = "mongodb://localhost:27017/"
DB_NAME      = "cancer_pele_db"
COLLECTION   = "imagens_processadas"
OUTPUT_DIR   = "./imagens_tratadas"


# ─── CONEXÃO ──────────────────────────────────────────────────
def conectar():
    client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    db     = client[DB_NAME]
    fs     = gridfs.GridFS(db)
    col    = db[COLLECTION]
    return client, fs, col


# ─── DESERIALIZAR ARRAY NUMPY ─────────────────────────────────
def deserializar(dados):
    return pickle.loads(dados)


# ─── EXTRAIR NOME BASE (sempre "IMDxxx") ──────────────────────
def extrair_base(nome):
    return nome.split("_")[0]


# ─── SALVAR UMA IMAGEM ────────────────────────────────────────
def salvar_img(pasta, nome_arquivo, img):
    if img is None:
        return
    if img.dtype == np.float32 or img.dtype == np.float64:
        img = (img * 255).astype(np.uint8)
    caminho = os.path.join(pasta, nome_arquivo + ".jpg")
    cv2.imwrite(caminho, img)
    print(f"   💾 {caminho}")


# ─── PROCESSAR IMAGEM ORIGINAL → pasta processamento/ ─────────
def processar_original(doc, fs, pasta_base):
    pasta_proc = os.path.join(pasta_base, "processamento")
    os.makedirs(pasta_proc, exist_ok=True)

    print(f"  📂 processamento/")

    for campo in ["gray", "binary", "morphology", "masked", "normalized"]:
        if campo in doc and doc[campo]:
            try:
                img = deserializar(doc[campo])
                salvar_img(pasta_proc, f"original_{campo}", img)
            except Exception as e:
                print(f"   ⚠️  Erro em {campo}: {e}")

    # Salvar também o JPEG original do GridFS na pasta processamento
    if "gridfs_id" in doc:
        try:
            grid_out = fs.get(doc["gridfs_id"])
            jpg_path = os.path.join(pasta_proc, "original_colorida.jpg")
            with open(jpg_path, "wb") as f:
                f.write(grid_out.read())
            print(f"   💾 {jpg_path}")
        except Exception as e:
            print(f"   ⚠️  Erro GridFS original: {e}")


# ─── PROCESSAR AUGMENTAÇÃO → pasta augmentation/ ──────────────
def processar_augmentacao(doc, fs, pasta_base):
    pasta_aug = os.path.join(pasta_base, "augmentation")
    os.makedirs(pasta_aug, exist_ok=True)

    aug_type = doc.get("aug_type", "aug")
    print(f"  📂 augmentation/ → {aug_type}")

    # Salvar masked e normalized da augmentação
    for campo in ["masked", "normalized"]:
        if campo in doc and doc[campo]:
            try:
                img = deserializar(doc[campo])
                salvar_img(pasta_aug, f"{aug_type}_{campo}", img)
            except Exception as e:
                print(f"   ⚠️  Erro em {campo}: {e}")

    # Salvar JPEG da augmentação do GridFS
    if "gridfs_id" in doc:
        try:
            grid_out = fs.get(doc["gridfs_id"])
            jpg_path = os.path.join(pasta_aug, f"{aug_type}_colorida.jpg")
            with open(jpg_path, "wb") as f:
                f.write(grid_out.read())
            print(f"   💾 {jpg_path}")
        except Exception as e:
            print(f"   ⚠️  Erro GridFS aug: {e}")


# ─── MAIN ─────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Visualizador de imagens do MongoDB")
    parser.add_argument("--nome",   type=str, help="Nome base da imagem (ex: IMD002)")
    parser.add_argument("--classe", type=str, help="'Melanoma', 'Common Nevus', 'Atypical Nevus'")
    parser.add_argument("--label",  type=int, help="0 = não-melanoma | 1 = melanoma")
    parser.add_argument("--limite", type=int, default=10, help="Qtd de imagens base (default: 10)")
    parser.add_argument("--todos",  action="store_true", help="Exportar todas as 200 imagens")
    args = parser.parse_args()

    print("=" * 60)
    print("  VISUALIZADOR — cancer_pele_db")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n📁 Saída em: {os.path.abspath(OUTPUT_DIR)}")

    print("🔌 Conectando ao MongoDB...")
    try:
        client, fs, col = conectar()
        print(f"✅ Conectado! Total de documentos: {col.count_documents({})}\n")
    except Exception as e:
        print(f"❌ Erro: {e}")
        return

    # ── Passo 1: buscar originais para descobrir quais IMDxxx trazer
    filtro_originais = {"is_augmented": False}

    if args.nome:
        filtro_originais["nome"] = extrair_base(args.nome)
    if args.classe:
        filtro_originais["classe"] = args.classe
    if args.label is not None:
        filtro_originais["label"] = args.label

    if args.todos:
        originais = list(col.find(filtro_originais))
    else:
        originais = list(col.find(filtro_originais).limit(args.limite))

    if not originais:
        print("⚠️  Nenhuma imagem encontrada com esse filtro.")
        client.close()
        return

    nomes_base = [doc["nome"] for doc in originais]

    print(f"🔍 Imagens base selecionadas : {len(nomes_base)}")
    print(f"   {' · '.join(nomes_base)}\n")

    total_pastas = 0
    total_docs   = 0

    # ── Passo 2: processar cada IMDxxx
    for base in nomes_base:
        print(f"\n{'='*60}")
        print(f"  📁 {base}/")
        print(f"{'='*60}")

        pasta_base = os.path.join(OUTPUT_DIR, base)
        os.makedirs(pasta_base, exist_ok=True)

        # Buscar todos os docs dessa imagem base
        docs = list(col.find({"nome": {"$regex": f"^{base}(_|$)"}}))

        for doc in docs:
            is_aug = doc.get("is_augmented", False)
            if not is_aug:
                processar_original(doc, fs, pasta_base)
            else:
                processar_augmentacao(doc, fs, pasta_base)
            total_docs += 1

        total_pastas += 1

    # ── Resumo final
    print(f"\n{'='*60}")
    print(f"  ✅ CONCLUÍDO!")
    print(f"  📁 Pasta raiz    : {os.path.abspath(OUTPUT_DIR)}")
    print(f"  🗂️  Pastas criadas: {total_pastas}")
    print(f"  📸 Documentos    : {total_docs}")
    print(f"\n  Estrutura de cada pasta:")
    print(f"  IMDxxx/")
    print(f"  ├── processamento/  → gray, binary, morphology, masked, normalized, colorida")
    print(f"  └── augmentation/   → rot_90, rot_180, rot_270, flip_h, flip_v")
    print(f"{'='*60}")
    print("\n💡 Exemplos de uso:")
    print("  10 imagens (padrão) :   python visualizar_imagens.py")
    print("  5 imagens           :   python visualizar_imagens.py --limite 5")
    print("  Só IMD002           :   python visualizar_imagens.py --nome IMD002")
    print("  Só melanomas        :   python visualizar_imagens.py --label 1")
    print("  Todas as 200        :   python visualizar_imagens.py --todos")

    client.close()


if __name__ == "__main__":
    main()
