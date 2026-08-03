import os
import sys
from pathlib import Path

# Đảm bảo import được các module từ src/
sys.path.append(str(Path(__file__).parent))

from ingest import build_knowledge_base
from src.agent import KnowledgeBaseAgent
from src.chunking import FixedSizeChunker, RecursiveChunker, SentenceChunker
from src.embeddings import LocalEmbedder, _mock_embed


# ==============================================================================
# 1. BỘ BENCHMARK QUERIES VÀ GOLD ANSWERS (CHUẨN 100% DỮ LIỆU THỰC TẾ)
# ==============================================================================
BENCHMARK_QUERIES = [
    {
        "id": "Q1",
        "type": "Số liệu & Điều kiện",
        "query": "Thông thường sinh viên đăng ký bao nhiêu tín chỉ mỗi học kỳ và học vượt có cần phê duyệt không?",
        "filter": None,
        "gold_string": "15 credits",
        "gold_answer": "15 credits/semester; overload needs approval.",
    },
    {
        "id": "Q2",
        "type": "Số liệu (Có Filter)",
        "query": "Người dùng thư viện được mượn tối đa bao nhiêu tài liệu và trong bao lâu?",
        "filter": {"audience": "student"},
        "gold_string": "three items",
        "gold_answer": "Undergraduates borrow max 3 items for 2 weeks.",
    },
    {
        "id": "Q3",
        "type": "Quy trình & Thời hạn",
        "query": "Sinh viên phải gửi yêu cầu quay lại học sau thời gian nghỉ trước khi học kỳ bắt đầu bao lâu?",
        "filter": None,
        "gold_string": "one month",
        "gold_answer": "Return from leave request filed at least 1 month before semester.",
    },
    {
        "id": "Q4",
        "type": "Điều kiện",
        "query": "Điều kiện GPA để duy trì học bổng merit loại Full hoặc 100% là gì?",
        "filter": None,
        "gold_string": "3.2",
        "gold_answer": "Annual cumulative GPA >= 3.2, good conduct, E.X.C.E.L evaluation.",
    },
    {
        "id": "Q5",
        "type": "Xử lý Ngoại lệ",
        "query": "Khi một lớp đã đầy, SIS xử lý đăng ký thế nào và sinh viên nên làm gì?",
        "filter": None,
        "gold_string": "waitlist",
        "gold_answer": "No waitlist in SIS; students check periodically for openings.",
    },
]


def run_benchmark():
    os.environ["EMBEDDING_PROVIDER"] = "local"

    try:
        embedder = LocalEmbedder()
        embedder_name = "LocalEmbedder (SentenceTransformers)"
    except Exception:
        embedder = _mock_embed
        embedder_name = "MockEmbedder"

    # --- DÒNG CHỌN STRATEGY CHUNG CỦA BẠN ---
    chunker = RecursiveChunker(chunk_size=400)
    strategy_name = f"{chunker.__class__.__name__}({getattr(chunker, 'chunk_size', getattr(chunker, 'max_sentences_per_chunk', ''))})"

    data_dir = "data/k3_university"
    if not os.path.exists(data_dir):
        print(f"❌ Không tìm thấy thư mục {data_dir}.")
        return

    store = build_knowledge_base(data_dir, embedder, chunker=chunker)

    print("\n" + "=" * 105)
    print(f"🚀 BENCHMARK REPORT | STRATEGY: {strategy_name} | EMBEDDER: {embedder_name}")
    print(f"📦 Total Chunks Ingested: {store.get_collection_size()}")
    print("=" * 105 + "\n")

    # BẢNG 1: BẢNG TỔNG HỢP 5 QUERIES
    print("### 📊 BẢNG TỔNG HỢP KẾT QUẢ BENCHMARK 5 QUERIES\n")
    print(f"| {'ID':<3} | {'Top-1 doc_id':<32} | {'Score Top-1':<11} | {'Hit Slot':<10} | {'Grounding':<10} | {'Metadata Filter':<20} |")
    print(f"|{'-'*5}|{'-'*34}|{'-'*13}|{'-'*12}|{'-'*12}|{'-'*22}|")

    summary_rows = []

    for item in BENCHMARK_QUERIES:
        q_id = item["id"]
        q_text = item["query"]
        q_filter = item["filter"]
        gold_str = item["gold_string"]

        # Search
        if q_filter:
            retrieved = store.search_with_filter(q_text, top_k=3, metadata_filter=q_filter)
        else:
            retrieved = store.search(q_text, top_k=3)

        hit_slot = "None"
        hit_gold = False
        top1_doc = retrieved[0]["metadata"].get("doc_id", "None") if retrieved else "None"
        top1_score = f"{retrieved[0]['score']:.4f}" if retrieved else "0.0000"

        for idx, res in enumerate(retrieved, start=1):
            content = res.get("content", "")
            if gold_str.lower() in content.lower():
                hit_gold = True
                if hit_slot == "None":
                    hit_slot = f"Slot {idx}"

        grounding_str = "Pass ✅" if hit_gold else "Fail ❌"
        filter_str = str(q_filter) if q_filter else "None"

        print(f"| {q_id:<3} | {top1_doc:<32} | {top1_score:<11} | {hit_slot:<10} | {grounding_str:<10} | {filter_str:<20} |")

        summary_rows.append({
            "item": item,
            "retrieved": retrieved,
            "hit_gold": hit_gold,
            "hit_slot": hit_slot
        })

    print("\n" + "=" * 105 + "\n")

    # BẢNG 2: BẢNG CHI TIẾT TOP-3 CHUNKS CHO TỪNG QUERY
    print("### 🔍 BẢNG CHI TIẾT TOP-3 CHUNKS RETRIEVED CHO TỪNG QUERY\n")

    for summary in summary_rows:
        item = summary["item"]
        retrieved = summary["retrieved"]

        print(f"❓ [{item['id']}] {item['query']}")
        if item['filter']:
            print(f"🏷️  Filter: {item['filter']}")

        print(f"| {'Slot':<5} | {'Score':<8} | {'doc_id':<32} | {'Đáp án?':<10} | {'Content Preview':<40} |")
        print(f"|{'-'*7}|{'-'*10}|{'-'*34}|{'-'*12}|{'-'*42}|")

        for idx, res in enumerate(retrieved, start=1):
            score = f"{res.get('score', 0.0):.4f}"
            doc_id = res.get("metadata", {}).get("doc_id", "unknown")
            content = res.get("content", "").replace("\n", " ")
            has_ans = "YES ✅" if item["gold_string"].lower() in content.lower() else "NO ❌"
            preview = (content[:37] + "...") if len(content) > 40 else content

            print(f"| Slot {idx:<1} | {score:<8} | {doc_id:<32} | {has_ans:<10} | {preview:<40} |")

        print("-" * 105 + "\n")


if __name__ == "__main__":
    run_benchmark()