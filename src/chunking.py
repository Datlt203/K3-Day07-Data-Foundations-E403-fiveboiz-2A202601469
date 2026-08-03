from __future__ import annotations

import math
import re


class FixedSizeChunker:
    """
    Split text into fixed-size chunks with optional overlap.

    Rules:
        - Each chunk is at most chunk_size characters long.
        - Consecutive chunks share overlap characters.
        - The last chunk contains whatever remains.
        - If text is shorter than chunk_size, return [text].
    """

    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        step = self.chunk_size - self.overlap
        chunks: list[str] = []
        for start in range(0, len(text), step):
            chunk = text[start : start + self.chunk_size]
            chunks.append(chunk)
            if start + self.chunk_size >= len(text):
                break
        return chunks


class SentenceChunker:
    """
    Split text into chunks of at most max_sentences_per_chunk sentences.

    Sentence detection: split on ". ", "! ", "? " or ".\n".
    Strip extra whitespace from each chunk.
    """

    def __init__(self, max_sentences_per_chunk: int = 3) -> None:
        self.max_sentences_per_chunk = max(1, max_sentences_per_chunk)

    def chunk(self, text: str) -> list[str]:
        # 1. Nếu text rỗng hoặc chỉ có khoảng trắng, trả về []
        if not text or not text.strip():
            return []

        # 2. Tách câu dùng Lookbehind để giữ dấu câu ở cuối phần đứng trước
        # Pattern (?<=[.!?])(?=\s) giúp chia ngay sau ., !, ? nếu phía sau là khoảng trắng/xuống dòng
        pattern = r"(?<=[.!?])\s+"
        raw_sentences = re.split(pattern, text)

        # 3. strip() từng câu và lọc bỏ câu rỗng
        sentences = [sentence.strip() for sentence in raw_sentences if sentence.strip()]

        if not sentences:
            return []

        # 4. Gom nhóm theo self.max_sentences_per_chunk và ghép bằng dấu cách " "
        limit = self.max_sentences_per_chunk
        chunks = [
            " ".join(sentences[i : i + limit])
            for i in range(0, len(sentences), limit)
        ]

        # 5. Trả về danh sách string
        return chunks


class RecursiveChunker:
    """
    Recursively split text using separators in priority order.

    Default separator priority:
        ["\n\n", "\n", ". ", " ", ""]
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, separators: list[str] | None = None, chunk_size: int = 500) -> None:
        self.separators = self.DEFAULT_SEPARATORS if separators is None else list(separators)
        self.chunk_size = chunk_size

    def chunk(self, text: str) -> list[str]:
        # 1. Xử lý text rỗng
        if not text or not text.strip():
            return []

        # 2. Gọi hàm đệ quy _split
        raw_chunks = self._split(text, self.separators)

        # 3. Strip và lọc bỏ các chunk rỗng
        cleaned_chunks = [c.strip() for c in raw_chunks if c and c.strip()]
        return cleaned_chunks

    def _split(self, current_text: str, remaining_separators: list[str]) -> list[str]:
        # Base case 1: Text đã đủ nhỏ
        if len(current_text) <= self.chunk_size:
            return [current_text]

        # Base case 2: Hết separator hoặc separator tiếp theo là chuỗi rỗng "" -> Cắt cố định
        if not remaining_separators or remaining_separators[0] == "":
            chunks = []
            for i in range(0, len(current_text), self.chunk_size):
                chunks.append(current_text[i : i + self.chunk_size])
            return chunks

        sep = remaining_separators[0]

        # Nếu separator hiện tại không xuất hiện trong text -> Thử lại với phần separator còn lại
        if sep not in current_text:
            return self._split(current_text, remaining_separators[1:])

        # Tách text theo separator hiện tại
        splits = current_text.split(sep)
        final_chunks: list[str] = []
        current_doc: list[str] = []
        current_len = 0

        for part in splits:
            # Chiều dài ước tính nếu gộp thêm `part` (cần cộng thêm độ dài separator nếu đã có phần trước)
            part_len = len(part)
            added_len = part_len + (len(sep) if current_doc else 0)

            if current_len + added_len <= self.chunk_size:
                current_doc.append(part)
                current_len += added_len
            else:
                # Flush phần đã gộp trước đó nếu có
                if current_doc:
                    final_chunks.append(sep.join(current_doc))
                    current_doc = []
                    current_len = 0

                # Nếu bản thân `part` lớn hơn chunk_size -> Đệ quy bằng separator ưu tiên thấp hơn
                if len(part) > self.chunk_size:
                    sub_chunks = self._split(part, remaining_separators[1:])
                    final_chunks.extend(sub_chunks)
                else:
                    current_doc.append(part)
                    current_len = len(part)

        # Flush phần còn lại sau khi duyệt hết splits
        if current_doc:
            final_chunks.append(sep.join(current_doc))

        return final_chunks


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def compute_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    cosine_similarity = dot(a, b) / (||a|| * ||b||)

    Returns 0.0 if either vector has zero magnitude.
    """
    # Tính norm (độ dài/phương tiện) của từng vector
    norm_a = math.sqrt(_dot(vec_a, vec_a))
    norm_b = math.sqrt(_dot(vec_b, vec_b))

    # Xử lý trường hợp vector triệt tiêu (zero vector) để tránh chia cho 0
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    # Tính cosine similarity bằng tích vô hướng chia cho tích độ dài
    return _dot(vec_a, vec_b) / (norm_a * norm_b)


class ChunkingStrategyComparator:
    """Run all built-in chunking strategies and compare their results."""

    def compare(self, text: str, chunk_size: int = 200) -> dict:
        # Khởi tạo các bộ chunker
        fixed_chunker = FixedSizeChunker(chunk_size=chunk_size)
        sentence_chunker = SentenceChunker()
        recursive_chunker = RecursiveChunker(chunk_size=chunk_size)

        # Chạy từng chiến lược chunking
        fixed_chunks = fixed_chunker.chunk(text)
        sentence_chunks = sentence_chunker.chunk(text)
        recursive_chunks = recursive_chunker.chunk(text)

        # Helper tính thống kê (tránh lỗi chia cho 0 khi text/chunks rỗng)
        def _get_stats(chunks: list[str]) -> dict:
            count = len(chunks)
            avg_length = sum(len(c) for c in chunks) / count if count > 0 else 0.0
            return {
                "count": count,
                "avg_length": avg_length,
                "chunks": chunks,
            }

        # Trả về kết quả so sánh với đúng 3 key bắt buộc
        return {
            "fixed_size": _get_stats(fixed_chunks),
            "by_sentences": _get_stats(sentence_chunks),
            "recursive": _get_stats(recursive_chunks),
        }
