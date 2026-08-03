from typing import Callable

from .store import EmbeddingStore


class KnowledgeBaseAgent:
    """
    An agent that answers questions using a vector knowledge base.

    Retrieval-augmented generation (RAG) pattern:
        1. Retrieve top-k relevant chunks from the store.
        2. Build a prompt with the chunks as context.
        3. Call the LLM to generate an answer.
    """

    def __init__(self, store: EmbeddingStore, llm_fn: Callable[[str], str]) -> None:
        self.store = store
        self.llm_fn = llm_fn

    def answer(self, question: str, top_k: int = 3) -> str:
        # 1. Retrieve top-k relevant chunks từ vector store
        results = self.store.search(question, top_k=top_k)

        # Xử lý trường hợp Store rỗng hoặc không tìm thấy kết quả phù hợp
        if not results:
            return "Không tìm thấy thông tin phù hợp trong cơ sở dữ liệu."

        # 2. Xây dựng context từ các chunk tìm được, đánh số [1], [2], ... kèm doc_id
        context_parts = []
        for idx, item in enumerate(results, start=1):
            doc_id = item.get("metadata", {}).get("doc_id", "unknown")
            content = item.get("content", "")
            context_parts.append(f"[{idx}] (doc_id: {doc_id}) {content}")

        context = "\n\n".join(context_parts)

        # 3. Tạo Prompt hoàn chỉnh theo cấu trúc chuẩn
        prompt = (
            "Instruction: Chỉ sử dụng thông tin trong phần Context dưới đây để trả lời câu hỏi. "
            "Nếu thông tin không có trong Context, hãy nêu rõ là không đủ thông tin để trả lời.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

        # 4. Gọi hàm LLM và trả về câu trả lời
        return self.llm_fn(prompt)