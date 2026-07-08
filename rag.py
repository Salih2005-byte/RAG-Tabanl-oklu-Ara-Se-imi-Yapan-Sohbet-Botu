"""
RAG (Retrieval-Augmented Generation) Katmanı

Bu dosya şu adımları içerir:
1. extract_text_from_file()  -> düz metin dosyasını okur
2. chunk_text()               -> uzun metni, üst üste binen (overlap) parçalara böler
3. get_embeddings()           -> parçaları Nebius'un embedding modeliyle vektöre çevirir
4. build_index()               -> vektörleri ChromaDB'de kalıcı olarak saklar
5. retrieve()                  -> bir sorguya en yakın (semantik olarak en benzer) parçaları bulur
"""

import chromadb
from openai import OpenAI

chroma_client = chromadb.PersistentClient(path="./vectordb")

collections = {
    "collection_1": chroma_client.get_or_create_collection(name="collection_1"),
    "collection_2": chroma_client.get_or_create_collection(name="collection_2"),
}


def get_client(api_key: str) -> OpenAI:
    return OpenAI(
        base_url="https://api.tokenfactory.nebius.com/v1/",
        api_key=api_key,
    )


def extract_text_from_file(file_path: str) -> str:
    """Düz metin (.txt) dosyasını okuyup içeriğini döner."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Uzun metni kelime bazlı, üst üste binen parçalara böler.

    Args:
        text: bölünecek tam metin
        chunk_size: her parçadaki kelime sayısı
        overlap: parçalar arasında tekrar eden kelime sayısı
                 (bağlamın parça sınırlarında kopmaması için)
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def get_embeddings(texts: list[str], api_key: str) -> list[list[float]]:
    """Verilen metinleri Nebius'un embedding modeliyle vektöre çevirir."""
    client = get_client(api_key)
    response = client.embeddings.create(
        model="Qwen/Qwen3-Embedding-8B",
        input=texts,
        encoding_format="float"
    )
    return [item.embedding for item in response.data]


def build_index(collection_name: str, file_path: str, api_key: str) -> None:
    """
    Bir metin dosyasını okuyup, parçalayıp, embed edip ChromaDB'ye kaydeder.
    Koleksiyon zaten doluysa (daha önce indekslenmişse) tekrar işlem yapmaz —
    bu, her program başlatıldığında gereksiz yere embedding API'sine
    tekrar tekrar istek atılmasını önler.
    """
    existing_count = collections[collection_name].count()
    if existing_count > 0:
        print(f"'{collection_name}' zaten indekslenmiş ({existing_count} parça). Atlanıyor.")
        return

    print(f"'{collection_name}' için dosya okunuyor...")
    text = extract_text_from_file(file_path)

    print("Parçalara bölünüyor...")
    chunks = chunk_text(text)
    print(f"{len(chunks)} parça oluşturuldu.")

    print("Embedding'ler oluşturuluyor...")
    embeddings = get_embeddings(chunks, api_key)

    print(f"ChromaDB koleksiyonuna ('{collection_name}') kaydediliyor...")
    collections[collection_name].add(
        ids=[f"{collection_name}_chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings
    )
    print("İndeksleme tamamlandı.\n")


def retrieve(collection_name: str, query: str, api_key: str, top_k: int = 3) -> list[str]:
    """
    Verilen sorguya semantik olarak en yakın top_k parçayı döner.
    """
    query_embedding = get_embeddings([query], api_key)[0]
    results = collections[collection_name].query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    return results["documents"][0]