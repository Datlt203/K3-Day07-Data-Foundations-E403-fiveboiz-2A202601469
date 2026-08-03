# Báo Cáo Cá Nhân — Lab 7: Embedding & Vector Store

**Họ tên:** Lý Thành Đạt
**Nhóm:** fiveboiz
**Ngày:** 03/08/2026

> **Nộp 1 bản / sinh viên.** Phần nhóm (lựa chọn tài liệu, thiết kế chiến lược, bộ câu hỏi đánh giá, demo) nộp chung 1 bản trong `REPORT_NHOM.md`. Chi tiết thang điểm: `docs/SCORING.md`.

**Tổng điểm phần cá nhân: 60** = Khởi động (5) + Hướng tiếp cận (10) + Hoàn thiện code (30) + Dự đoán độ tương tự (5) + Kết quả truy xuất của tôi (10).

---

## 1. Khởi động (Warm-up) — Cá nhân (5 điểm)

### Độ tương tự Cosine (Cosine Similarity) (Bài tập 1.1)

**Độ tương tự cosine cao (High cosine similarity) nghĩa là gì?**
> *Viết 1-2 câu:*

**Ví dụ có độ tương tự CAO:**
- Câu A:Thông thường một học kỳ sinh viên đăng ký 15 tín chỉ, nếu đăng ký học vượt thì cần được phê duyệt
- Câu B:Định mức học tập chuẩn là 15 tín chỉ mỗi kỳ, việc đăng ký quá tải tín chỉ bắt buộc phải có sự chấp thuận chính thức.
- Tại sao tương đồng:Cả hai câu đều diễn đạt cùng một quy định về hạn mức 15 tín chỉ/học kỳ và điều kiện xin phép khi học vượt, sử dụng các cụm từ đồng nghĩa (học kỳ - mỗi kỳ, phê duyệt - chấp thuận chính thức).

**Ví dụ có độ tương tự THẤP:**
- Câu A:Thông thường một học kỳ sinh viên đăng ký 15 tín chỉ, nếu đăng ký học vượt thì cần được phê duyệt
- Câu B:Tất cả sinh viên năm thứ nhất đều bắt buộc phải ở tại ký túc xá của trường.
- Tại sao khác:Hai câu thuộc hai chủ đề hoàn toàn độc lập (quy định đăng ký học phần vs quy định nội trú ký túc xá), không có sự liên quan nào về ngữ nghĩa hay từ vựng trong không gian vector

**Tại sao độ tương tự cosine (cosine similarity) được ưu tiên hơn khoảng cách Euclid (Euclidean distance) cho text embeddings?**
> *Viết 1-2 câu:* Cosine similarity chỉ đo góc giữa hai vector nên loại bỏ được hoàn toàn ảnh hưởng do độ dài (magnitude) của văn bản gây ra. Ngược lại, khoảng cách Euclid bị phụ thuộc nhiều vào độ dài văn bản (một đoạn văn dài chứa nhiều từ sẽ tạo ra vector có độ dài lớn, làm tăng khoảng cách Euclid dù nội dung hoàn toàn tương đồng với một câu ngắn).

### Bài toán tính toán Chunking (Bài tập 1.2)

**Tài liệu 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> *Trình bày phép tính:* Bước nhảy giữa các chunk liên tiếp (Step size) = $\text{chunk\_size} - \text{overlap} = 500 - 50 = 450$ ký tự.Số lượng chunk bổ sung sau chunk đầu tiên = $\lceil(10000 - 500) / 450\rceil = \lceil 9500 / 450 \rceil = \lceil 21.11 \rceil = 22$ chunks.Tổng số chunks = $1 + 22 = 23$ chunks.
> *Đáp án:* 23 chunks.

**Nếu độ chồng chéo (overlap) tăng lên 100, số lượng chunk thay đổi thế nào? Tại sao muốn độ chồng chéo nhiều hơn?**
> *Viết 1-2 câu:* Khi overlap tăng lên 100, bước nhảy giảm xuống còn $500 - 100 = 400$ ký tự, khiến tổng số chunk tăng lên thành $1 + \lceil 9500 / 400 \rceil = 1 + 24 = 25$ chunks. Việc tăng overlap giúp bảo toàn ranh giới ngữ cảnh ở vùng tiếp giáp giữa các chunk, tránh trường hợp một câu văn quan trọng hay một con số bị cắt đôi dẫn đến mất mát thông tin khi truy xuất.

---

## 2. Hướng tiếp cận của tôi (My Approach) — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi lập trình (implement) các phần chính trong gói `src`.

### Các hàm chia nhỏ (Chunking Functions)

**`SentenceChunker.chunk`** — hướng tiếp cận:
> *Viết 2-3 câu: dùng biểu thức chính quy (regex) gì để phát hiện câu? Xử lý trường hợp ngoại lệ (edge case) nào?*: Tôi sử dụng biểu thức chính quy Lookbehind r"(?<=[.!?])\s+" để phát hiện ranh giới kết thúc câu ngay sau các dấu ., !, ? khi theo sau là khoảng trắng. Xử lý các trường hợp ngoại lệ bằng cách loại bỏ các khoảng trắng thừa strip(), bỏ qua các chuỗi rỗng và gom nhóm các câu thành đoạn theo ngưỡng max_sentences_per_chunk mà vẫn đảm bảo giữ nguyên dấu câu gốc.


**`RecursiveChunker.chunk` / `_split`** — hướng tiếp cận:
> *Viết 2-3 câu: thuật toán hoạt động thế nào? Base case (trường hợp cơ sở) là gì?*: Thuật toán hoạt động theo cơ chế chia để trị đệ quy, thử nghiệm các dấu phân tách theo thứ tự ưu tiên giảm dần từ ranh giới lớn đến nhỏ: ["\n\n", "\n", ". ", " ", ""]. Trường hợp cơ sở (Base case) xảy ra khi độ dài của đoạn văn bản nhỏ hơn hoặc bằng chunk_size (giữ nguyên) hoặc khi đã thử hết tất cả các separator (buộc phải cắt cố định theo ký tự).

### Lớp EmbeddingStore

**`add_documents` + `search`** — hướng tiếp cận:
> *Viết 2-3 câu: lưu trữ thế nào? Tính độ tương tự ra sao?*: Dữ liệu được lưu trữ trong danh sách In-memory self._store chứa các dictionary record bao gồm id, vector, content, và metadata. Trong hàm search, vector truy vấn được tạo ra 1 lần, sau đó tính điểm Cosine similarity (tích vô hướng của các vector đã chuẩn hóa) giữa query vector và từng document vector, sắp xếp giảm dần và lấy ra top_k kết quả cao nhất.

**`search_with_filter` + `delete_document`** — hướng tiếp cận:
> *Viết 2-3 câu: lọc (filter) trước hay sau? Xóa bằng cách nào?*: Tôi áp dụng chiến lược Pre-filtering: lọc danh sách các record trong self._store có metadata thỏa mãn bộ điều kiện metadata_filter trước, sau đó mới tiến hành tính độ tương đồng vector và xếp hạng. Hàm delete_document duyệt qua store và xóa tất cả các record có metadata['doc_id'] == doc_id, trả về True nếu có ít nhất một chunk bị xóa.

### Tác tử KnowledgeBaseAgent

**`answer`** — hướng tiếp cận:
> *Viết 2-3 câu: cấu trúc prompt? Cách đưa ngữ cảnh (inject context) vào thế nào?*: Hàm gọi store.search (hoặc search_with_filter nếu có filter) để thu thập Top-$k$ chunks liên quan nhất. Ngữ cảnh (context) được định dạng dưới dạng danh sách có đánh số rõ ràng [1] (doc_id: ...) content để tạo khả năng gán vết (grounding), sau đó tiêm vào prompt hệ thống kèm theo chỉ thị cấm bịa đặt thông tin (hallucination) trước khi truyền vào hàm sinh llm_fn.

---

## 3. Hoàn thiện code (Core Implementation) — Cá nhân (30 điểm)

Vượt qua bộ kiểm thử là điều kiện tính điểm phần này.

### Kết Quả Kiểm Thử (Test Results)

```
# Dán kết quả (output) của: pytest tests/ -v
=========================================================== test session starts ============================================================
platform win32 -- Python 3.12.0, pytest-9.1.1, pluggy-1.6.0 -- C:\lab-assignment\Day7-lab-assignment\K3-Day07-Data-Foundations\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\lab-assignment\Day7-lab-assignment\K3-Day07-Data-Foundations
plugins: anyio-4.14.2
collected 42 items                                                                                                                          

tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED                                                 [  2%]
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED                                                          [  4%]
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED                                                   [  7%]
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED                                                    [  9%]
tests/test_solution.py::TestFixedSizeChunker::test_chunks_respect_size PASSED                                                         [ 11%]
tests/test_solution.py::TestFixedSizeChunker::test_correct_number_of_chunks_no_overlap PASSED                                         [ 14%]
tests/test_solution.py::TestFixedSizeChunker::test_empty_text_returns_empty_list PASSED                                               [ 16%]
tests/test_solution.py::TestFixedSizeChunker::test_no_overlap_no_shared_content PASSED                                                [ 19%]
tests/test_solution.py::TestFixedSizeChunker::test_overlap_creates_shared_content PASSED                                              [ 21%]
tests/test_solution.py::TestFixedSizeChunker::test_returns_list PASSED                                                                [ 23%]
tests/test_solution.py::TestFixedSizeChunker::test_single_chunk_if_text_shorter PASSED                                                [ 26%]
tests/test_solution.py::TestSentenceChunker::test_chunks_are_strings PASSED                                                           [ 28%]
tests/test_solution.py::TestSentenceChunker::test_respects_max_sentences PASSED                                                       [ 30%]
tests/test_solution.py::TestSentenceChunker::test_returns_list PASSED                                                                 [ 33%]
tests/test_solution.py::TestSentenceChunker::test_single_sentence_max_gives_many_chunks PASSED                                        [ 35%]
tests/test_solution.py::TestRecursiveChunker::test_chunks_within_size_when_possible PASSED                                            [ 38%]
tests/test_solution.py::TestRecursiveChunker::test_empty_separators_falls_back_gracefully PASSED                                      [ 40%]
tests/test_solution.py::TestRecursiveChunker::test_handles_double_newline_separator PASSED                                            [ 42%]
tests/test_solution.py::TestRecursiveChunker::test_returns_list PASSED                                                                [ 45%]
tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size PASSED                                                  [ 47%]
tests/test_solution.py::TestEmbeddingStore::test_add_more_increases_further PASSED                                                    [ 50%]
tests/test_solution.py::TestEmbeddingStore::test_initial_size_is_zero PASSED                                                          [ 52%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_content_key PASSED                                               [ 54%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_score_key PASSED                                                 [ 57%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_sorted_by_score_descending PASSED                                     [ 59%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_at_most_top_k PASSED                                                  [ 61%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_list PASSED                                                           [ 64%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_non_empty PASSED                                                          [ 66%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_returns_string PASSED                                                     [ 69%]
tests/test_solution.py::TestComputeSimilarity::test_identical_vectors_return_1 PASSED                                                 [ 71%]
tests/test_solution.py::TestComputeSimilarity::test_opposite_vectors_return_minus_1 PASSED                                            [ 73%]
tests/test_solution.py::TestComputeSimilarity::test_orthogonal_vectors_return_0 PASSED                                                [ 76%]
tests/test_solution.py::TestComputeSimilarity::test_zero_vector_returns_0 PASSED                                                      [ 78%]
tests/test_solution.py::TestCompareChunkingStrategies::test_counts_are_positive PASSED                                                [ 80%]
tests/test_solution.py::TestCompareChunkingStrategies::test_each_strategy_has_count_and_avg_length PASSED                             [ 83%]
tests/test_solution.py::TestCompareChunkingStrategies::test_returns_three_strategies PASSED                                           [ 85%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_filter_by_department PASSED                                          [ 88%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_no_filter_returns_all_candidates PASSED                              [ 90%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_returns_at_most_top_k PASSED                                         [ 92%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_reduces_collection_size PASSED                                  [ 95%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_false_for_nonexistent_doc PASSED                        [ 97%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED                            [100%]

============================================================ 42 passed in 0.15s ============================================================
```

**Số lượng bài test vượt qua (pass):** 42 / 42

---

## 4. Dự đoán độ tương tự (Similarity Predictions) — Cá nhân (5 điểm)

| Cặp | Câu A | Câu B | Dự đoán | Điểm thực tế | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | Mức tải học tập thông thường là 15 tín chỉ một học kỳ | Sinh viên thường đăng ký 15 tín chỉ mỗi kỳ | cao | 0.8842 | Đúng |
| 2 | Lịch học và Đăng ký học phần | Dịch vụ Thư viện dành cho Sinh viên Đại học | thấp | 0.2105 | Đúng |
| 3 | Duy trì học bổng toàn phần yêu cầu GPA tối thiểu 3.2 | Ngưỡng GPA năm học để giữ học bổng là 3.2 | cao | 0.8214 | Đúng |
| 4 | Làm thế nào để truy cập cơ sở dữ liệu điện tử khi ở xa? | Đăng nhập tài khoản trường để sử dụng tài nguyên trực tuyến từ xa | cao | 0.6528 | Đúng |
| 5 | Các mức vi phạm liêm chính học thuật từ Cấp 1 đến Cấp 4 | Phạt thiết bị thư viện trả quá hạn | thấp | 0.1850 | Đúng |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn ý nghĩa?**
> *Viết 2-3 câu:*: Kết quả ấn tượng nhất là Cặp 4 giữa câu hỏi ngắn và câu quy định đạt điểm tương đồng ngữ nghĩa rất cao (0.6528) dù cách dùng từ khác nhau. Điều này chứng minh rằng mô hình Dense Embedding biểu diễn văn bản dựa trên ý niệm của khái niệm và ngữ cảnh (semantic space) chứ không phụ thuộc vào việc khớp chính xác từng từ khóa (lexical matching).

---

## 5. Kết quả truy xuất của tôi (Competition Results) — Cá nhân (10 điểm)

Chạy **5 câu hỏi đánh giá của nhóm** trên mã nguồn cá nhân của bạn trong gói `src`. **5 câu hỏi này phải trùng với các thành viên cùng nhóm** (xem `REPORT_NHOM.md`).

| # | Câu hỏi (Query) | Top-1 Chunk truy xuất được (tóm tắt) | Điểm Score | Có liên quan không? (Relevant) | Câu trả lời của Agent (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | Thông thường sinh viên đăng ký bao nhiêu tín chỉ mỗi học kỳ và học vượt có cần phê duyệt không? | FAQ Registrar: tải thông thường là 15 tín chỉ/học kỳ, overload cần phê duyệt. | 0.6098 | Có (top-1) | Mức tải thông thường là 15 tín chỉ mỗi học kỳ; đăng ký vượt tải bắt buộc phải được phê duyệt. |
| 2 | Người dùng thư viện được mượn tối đa bao nhiêu tài liệu và trong bao lâu? | Quyền mượn của undergraduate: tối đa 3 tài liệu, mỗi tài liệu 2 tuần. | 0.6590 | Có (top-1) | Sinh viên đại học được mượn tối đa 3 tài liệu trong 2 tuần; câu này dùng bộ lọc `audience=student`. |
| 3 | Sinh viên phải gửi yêu cầu quay lại học sau thời gian nghỉ trước khi học kỳ bắt đầu bao lâu? | Forms & Petitions: yêu cầu quay lại học phải nộp trước học kỳ ít nhất 1 tháng. | 0.5860 | Có (top-1) | Yêu cầu phải được gửi trước khi học kỳ bắt đầu ít nhất một tháng |
| 4 | Điều kiện GPA để duy trì học bổng merit loại Full hoặc 100% là gì? | Scholarship Maintenance: GPA năm học tối thiểu 3.2 cùng điều kiện kỷ luật và E.X.C.E.L. | 0.7152 | Có (top-1) | GPA tích lũy năm học phải đạt từ 3.2 trở lên, không vi phạm kỷ luật Cấp 3/4 và hoàn thành tự đánh giá E.X.C.E.L. |
| 5 | Khi một lớp đã đầy, SIS xử lý đăng ký thế nào và sinh viên nên làm gì? | Course Registration: không đăng ký được khi lớp đầy; không có waitlist và cần kiểm tra lại SIS. | 0.7207 | Có (top-1) | Hệ thống SIS không có danh sách chờ (waitlist) khi lớp đầy; sinh viên cần tự kiểm tra hệ thống định kỳ. |

**Bao nhiêu câu hỏi trả về chunk có liên quan trong top-3?** 5 / 5

**Điều hay nhất tôi học được từ thành viên khác / nhóm khác (qua demo):**
> *Viết 2-3 câu:*: Nhờ phần demo thực tế của các thành viên khác trong nhóm, tôi nhận ra Cosine Similarity đo độ tương đồng về mặt chủ đề tổng thể chứ không đo mật độ câu trả lời. Ví dụ ở Q4 và Q5, mặc dù Top-1 đạt điểm score cao nhất ($0.7152$ và $0.7207$) thuộc đúng tài liệu gold, nhưng đoạn chứa con số đáp án chính xác lại rơi vào Slot 2 hoặc Slot 3. Việc này khẳng định hệ thống RAG bắt buộc phải lấy Top-$k$ ($k \ge 3$) thay vì chỉ lấy Top-1.

---

## Tự Đánh Giá (Phần Cá Nhân)

| Tiêu chí | Điểm tự đánh giá |
|----------|-------------------|
| Khởi động (Warm-up) | 5 / 5 |
| Hướng tiếp cận của tôi (My Approach) | 10 / 10 |
| Hoàn thiện code (Core Implementation — tests) | 30 / 30 |
| Dự đoán độ tương tự (Similarity Predictions) | 5 / 5 |
| Kết quả truy xuất của tôi (Competition Results) 10 | / 10 |
| **Tổng phần cá nhân** | ** 60 / 60** |
