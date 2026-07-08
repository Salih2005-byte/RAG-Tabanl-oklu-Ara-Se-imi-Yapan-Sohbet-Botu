# RAG-Based Multi-Tool Selection Chatbot

## Proje Açıklaması

Bu proje, bir büyük dil modelinin (LLM) **iki farklı bilgi tabanı arasında
dinamik olarak seçim yaparak** kullanıcı sorularını yanıtladığı bir
Retrieval-Augmented Generation (RAG) sistemidir.

Sistem, kullanıcı sorusunun konusuna göre (tarih ya da yapay zeka) doğru
bilgi tabanını **kendi kararıyla** seçip, o bilgi tabanından ilgili bilgiyi
çekerek (retrieval) yanıt üretir. Bu, klasik tek-koleksiyonlu RAG
sistemlerinden farklı olarak, function calling / tool use mekanizmasıyla
**hangi bilgi kaynağının kullanılacağının modele bırakıldığı** bir mimaridir.

## Mimari Genel Bakış

Kullanıcı Sorusu
│
▼
chatbot.py (LLM orkestrasyonu)
│
├─► Soru tarih ile mi ilgili? → search_history tool'u çağrılır
│         │
│         ▼
│    rag.py: retrieve("collection_1", query)
│         │
│         ▼ (ChromaDB'den en alakalı 3 parça çekilir)
│
├─► Soru yapay zeka ile mi ilgili? → search_ai tool'u çağrılır
│         │
│         ▼
│    rag.py: retrieve("collection_2", query)
│
└─► Soru genel ise (selamlaşma, basit soru) → tool çağırmadan direkt cevap
│
▼
Kullanıcıya yanıt

## Kullanılan Teknolojiler

- **LLM & Embedding**: Nebius AI Studio (Token Factory) — `Qwen/Qwen3-32B` (sohbet) ve `Qwen/Qwen3-Embedding-8B` (embedding)
- **Vektör Veritabanı**: ChromaDB (yerel, disk üzerinde kalıcı)
- **Orkestrasyon**: OpenAI-uyumlu function calling API'si (`tools` + `tool_choice="auto"`)

## Dosya Yapısı

rag-tool-chatbot/
├── .env                        ← API key (git'e gönderilmez)
├── .gitignore
├── requirements.txt
├── README.md
├── app.py                      ← giriş noktası
├── chatbot.py                  ← LLM + tool mantığı
├── rag.py                      ← embedding, chunking, retrieval mantığı
├── history.txt                 ← tarih bilgi tabanı kaynağı (örnek)
├── artificial_intelligence.txt ← yapay zeka bilgi tabanı kaynağı (örnek)
└── vectordb/                   ← ChromaDB'nin oluşturduğu yerel veritabanı (git'e gönderilmez)

## Nasıl Çalışır — Adım Adım

1. **İndeksleme (`rag.py: build_index`)**: Program başlarken, `history.txt`
   ve `artificial_intelligence.txt` dosyaları okunur, kelime bazlı parçalara
   (chunk) bölünür, her parça embedding modeliyle vektöre çevrilir ve
   ChromaDB'de kalıcı olarak saklanır. Bu işlem, koleksiyon zaten
   doluysa tekrar çalışmaz (gereksiz API maliyetini önler).

2. **Tool Tanımlama (`chatbot.py: TOOLS`)**: Modele iki araç tanıtılır:
   `search_history` ve `search_ai`. Her birinin ne zaman kullanılacağı,
   sistem promptunda ve tool açıklamalarında net bir şekilde belirtilir.

3. **Tool Kullanımı (`chatbot.py: chat`)**: Kullanıcı sorusu modele
   iletilir. Model, sorunun içeriğine göre uygun tool'u (ya da hiçbirini)
   çağırmaya karar verir. Tool çağrılırsa, `rag.py: retrieve()` fonksiyonu
   gerçek vektör aramasını yapar, sonuç modele geri bildirilir, model bu
   sonucu kullanarak nihai cevabı üretir.

## Kurulum

```bash
pip install -r requirements.txt
```

`.env` dosyasını oluştur (veya mevcut olanı düzenle):
NEBIUS_API_KEY=kendi_nebius_api_keyin

Kendi bilgi tabanı dosyalarını (`history.txt`, `artificial_intelligence.txt`)
istediğin içerikle değiştirebilirsin — sistem herhangi bir düz metin
dosyasıyla çalışır.

## Çalıştırma

```bash
python app.py
```

İlk çalıştırmada iki dosya indekslenir (embedding API'sine istek atılır,
birkaç saniye sürebilir). Sonraki çalıştırmalarda ChromaDB'deki mevcut
indeks kullanılır, tekrar embedding yapılmaz.

## Örnek Kullanım

You: Roma İmparatorluğu ne zaman kuruldu?
[Tool called: search_history | Query: Roma İmparatorluğu kuruluşu]
Bot: Roma İmparatorluğu, MÖ 27'de Augustus'un iktidara gelmesiyle kuruldu...
You: RAG nedir?
[Tool called: search_ai | Query: RAG retrieval augmented generation]
Bot: RAG (Retrieval-Augmented Generation), bir dil modelinin cevap üretirken...
You: Merhaba, nasılsın?
Bot: Merhaba! İyiyim, teşekkür ederim. Tarih veya yapay zeka hakkında...

Dikkat: İlk iki soruda model **otomatik olarak** doğru bilgi tabanını
seçiyor, üçüncü soru ise genel olduğu için hiçbir tool çağrılmıyor.

## Güvenlik Notu

`.env` dosyası `.gitignore` ile hariç tutulmuştur. API anahtarınızı asla
doğrudan kod içine yazmayın veya git'e göndermeyin.
