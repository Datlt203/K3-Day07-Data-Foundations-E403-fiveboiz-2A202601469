# Báo Cáo Nhóm — Lab 7: Embedding & Vector Store

**Nhóm:** fiveboiz
**Ngày:** 03/08/2026

### Danh sách thành viên

| Họ và tên | Mã học viên |
|---|---|
| Nguyễn Hữu Nhật Minh | 2A202601551 |
| Ngô Hữu Nghĩa | 2A202601924 |
| Bùi Văn Khởi | 2A202601723 |
| Lý Thành Đạt | 2A202601469 |

> **Nộp 1 bản / nhóm.** Kết quả được tạo lại bằng
> `scripts/benchmark_group.py`; dữ liệu thô nằm trong
> `report/benchmark_results.json`. Model dùng để đánh giá là
> `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
> `KnowledgeBaseAgent` dùng backend extractive demo xác định để trả top-1 context;
> groundedness được chấm riêng theo gold terms đã khóa trước khi chạy.
> Benchmark nhóm được chạy tập trung trên Python 3.11.9: cùng corpus, cùng model,
> đúng 5 query tiếng Việt và chỉ thay đổi chunker. Đây là nguồn số liệu chính thức
> cho phần so sánh nhóm. Score trong báo cáo cá nhân là lượt chạy riêng nên có thể
> chênh nhẹ và không được trộn vào phép so sánh A/B này.

**Tổng điểm phần nhóm: 40** = Lựa chọn tài liệu (10) + Thiết kế chiến lược
(15) + Chất lượng truy xuất (10) + Thuyết trình (5).

---

## 1. Lựa chọn tài liệu (Document Set Quality) — Nhóm (10 điểm)

### Phạm vi bộ tài liệu

**Chủ đề cố định K3:** Dịch vụ và quy định đại học.

**Phạm vi cụ thể:** Quy định và dịch vụ dành cho sinh viên VinUniversity,
gồm đăng ký môn, thủ tục học vụ, thư viện, học phí, học bổng và đời sống
ký túc xá.

### Danh sách tài liệu

| # | Tên tài liệu | Nguồn | Ngày lấy / Phiên bản | Số ký tự nội dung | Metadata chính |
|---|---|---|---|---:|---|
| 1 | Class Schedule and Course Registration | [VinUni Registrar](https://registrar.vinuni.edu.vn/academics/class-schedule-course-registration/) | 2026-08-03 / not-stated | 1,584 | registrar, course-registration |
| 2 | Financial Regulations and Tariff for Students | [VinUni Policy](https://policy.vinuni.edu.vn/all-policies/financial-regulations-and-tariff-for-student-2/) | 2026-08-03 / 2025-10-08 | 1,362 | finance, tuition-and-fees |
| 3 | Academic Forms and Petitions | [VinUni Registrar](https://registrar.vinuni.edu.vn/academics/forms-petitions/) | 2026-08-03 / not-stated | 1,476 | registrar, forms-and-petitions |
| 4 | Library Services for Undergraduate Students | [VinUni Library](https://library.vinuni.edu.vn/services/borrow-and-request/undergraduate-and-staff/) | 2026-08-03 / not-stated | 1,510 | library, library-services |
| 5 | Registrar Frequently Asked Questions | [VinUni Registrar](https://registrar.vinuni.edu.vn/faqs/) | 2026-08-03 / not-stated | 1,669 | registrar, academic-services |
| 6 | Residential Life Guideline | [VinUni Policy](https://policy.vinuni.edu.vn/all-policies/residential-life-guideline/) | 2026-08-03 / GDL-SAM-008-V5.0 | 1,056 | student-affairs, residential-life |
| 7 | Criteria to Maintain Scholarship and Financial Aid | [VinUni Policy](https://policy.vinuni.edu.vn/all-policies/criteria-to-maintain-the-entry-scholarship-and-financial-aid-support/) | 2026-08-03 / GDL-SAM-004-V2.1 | 1,418 | student-affairs, scholarship |

**Danh sách kiểm tra quản trị dữ liệu:**

- [x] Corpus có 7 tài liệu cùng chủ đề, mỗi `doc_id` duy nhất.
- [x] Chỉ sử dụng trang công khai chính thức của VinUni; không có dữ liệu cá
  nhân, thông tin đăng nhập hay tài liệu nội bộ.
- [x] `sources.csv` khớp một-một với 7 file Markdown.
- [x] Mỗi tài liệu có `source_url`, `retrieved_at`, `document_version`,
  `audience` và metadata hỗ trợ lọc.
- [x] Gold answers đã được đối chiếu với nội dung corpus và trang nguồn ngày
  03/08/2026.

### Cấu trúc Metadata

| Trường | Kiểu | Ví dụ | Giá trị cho retrieval |
|---|---|---|---|
| `doc_id` | string | `vinuni-library-undergraduate` | Định danh nguồn/chunk và hỗ trợ xóa theo tài liệu |
| `title` | string | `Library Services for Undergraduate Students` | Hiển thị và truy vết kết quả |
| `source_url` | string | URL trang VinUni | Kiểm chứng câu trả lời |
| `retrieved_at` | date string | `2026-08-03` | Đánh giá độ mới |
| `document_version` | string | `GDL-SAM-008-V5.0` | Xác định phiên bản chính sách |
| `audience` | enum string | `student` | Lọc tài liệu theo đối tượng K3 |
| `department` | enum string | `library` | Thu hẹp đơn vị cung cấp dịch vụ |
| `category` | enum string | `scholarship` | Thu hẹp loại chính sách |
| `language` | enum string | `en` | Chọn ngôn ngữ corpus |

---

## 2. Thiết kế chiến lược (Strategy Design) — Nhóm (15 điểm)

### Phân tích đường cơ sở

Chạy `ChunkingStrategyComparator().compare(chunk_size=500)` trên ba tài liệu:

| Tài liệu | Chiến lược | Số chunk | Độ dài TB | Nhận xét mạch lạc |
|---|---|---:|---:|---|
| Course Registration | FixedSize | 4 | 396.00 | Có thể cắt giữa quy trình |
| Course Registration | Sentence | 6 | 262.50 | Câu nguyên vẹn nhưng điều kiện dễ tách |
| Course Registration | Recursive | 6 | 264.00 | Ưu tiên đoạn/mục, khá mạch lạc |
| Library Undergraduate | FixedSize | 4 | 377.50 | Giữ nhiều chi tiết nhưng có ranh giới cứng |
| Library Undergraduate | Sentence | 6 | 250.00 | Dễ đọc, nhiều chunk nhỏ |
| Library Undergraduate | Recursive | 4 | 377.50 | Giữ nhóm ý theo đoạn |
| Scholarship Maintenance | FixedSize | 3 | 472.67 | Ít chunk nhưng có thể ghép hai ngưỡng |
| Scholarship Maintenance | Sentence | 4 | 352.75 | Tách điều kiện và hệ quả ở vài chunk |
| Scholarship Maintenance | Recursive | 4 | 354.50 | Giữ mục chính sách tốt hơn |

### Chiến lược của từng thành viên

Nhóm phân công bốn cấu hình khác nhau và chạy chúng trong cùng một script để khóa
các biến gây nhiễu: Python 3.11.9, cùng 7 tài liệu, cùng local multilingual
embedder, cùng top-k và đúng nguyên văn 5 query. Vì vậy chênh lệch dưới đây phản
ánh chunking thay vì khác backend hoặc ngôn ngữ query.

**Nguyễn Hữu Nhật Minh (2A202601551) — Heading/Section 700**

- Tách tại heading Markdown bằng regex `(?=^#{1,6}\s+)`.
- Giữ heading cùng toàn bộ nội dung của section để các điều kiện, ngoại lệ và
  ngưỡng số không bị tách khỏi chủ đề.
- Section dài hơn 700 ký tự được chuyển cho `RecursiveChunker` để bảo đảm kích
  thước hữu hạn.

```python
sections = re.split(r"(?=^#{1,6}\s+)", text.strip(), flags=re.MULTILINE)
for section in sections:
    chunks.extend(
        [section] if len(section) <= 700
        else RecursiveChunker(chunk_size=700).chunk(section)
    )
```

**Ngô Hữu Nghĩa (2A202601924) — FixedSize 500, overlap 50**

- Dùng `FixedSizeChunker(chunk_size=500, overlap=50)` làm đối chứng biên cứng.
- Overlap 10% giữ một phần ngữ cảnh tại ranh giới nhưng vẫn có nguy cơ tách các
  điều kiện nằm xa nhau trong cùng một mục chính sách.
- Cấu hình tạo 26 chunks và cho thấy rõ giới hạn ở các câu 3–5.

**Bùi Văn Khởi (2A202601723) — Recursive 500**

- Dùng `RecursiveChunker(chunk_size=500)` với local multilingual embedder
  `paraphrase-multilingual-MiniLM-L12-v2`.
- Ưu tiên ranh giới đoạn, dòng, câu rồi từ; phù hợp với policy có danh sách và
  đoạn giải thích. Cấu hình tạo 30 chunks và đạt đủ gold facts cho cả 5 câu.

**Lý Thành Đạt (2A202601469) — Sentence, 3 câu/chunk**

- Dùng `SentenceChunker(max_sentences_per_chunk=3)` để không cắt giữa câu.
- Chunk ngắn giúp truy xuất đúng chủ đề nhưng có thể tách một điều kiện khỏi
  ngoại lệ hoặc hệ quả ở câu kế tiếp. Cấu hình tạo 34 chunks.

### So sánh giữa các thành viên

| Thành viên | Cấu hình benchmark nhóm | Số chunk | Hạng gold Q1–Q5 | Điểm retrieval | Top-1 score TB | Nhận xét |
|---|---|---:|---:|---:|---:|---|
| Nguyễn Hữu Nhật Minh | Heading/Section 700 | 32 | 1, 1, 1, 1, 1 | **10/10** | 0.6583 | Giữ section và đủ gold facts |
| Ngô Hữu Nghĩa | FixedSize 500, overlap 50 | 26 | 1, 1, 2, 1, 1 | 7/10 | 0.6583 | Q3 ở hạng 2; Q4–Q5 bị tách gold facts |
| Bùi Văn Khởi | Recursive 500 | 30 | 1, 1, 1, 1, 1 | **10/10** | 0.6546 | Đủ gold facts, cấu hình gọn và ổn định |
| Lý Thành Đạt | Sentence, 3 câu/chunk | 34 | 1, 1, 2, 1, 1 | 7/10 | **0.6735** | Score cao không đồng nghĩa context đầy đủ |

Điểm trung bình được tính từ top-1 score của đúng năm câu trong
`report/benchmark_results.json`; điểm retrieval áp dụng đúng rubric: 2 điểm khi
chunk liên quan ở top-1 và đủ gold facts, 1 điểm khi chunk liên quan chỉ ở hạng
2 hoặc câu trả lời thiếu chi tiết.

**Kết luận so sánh:** Heading/Section 700 và Recursive 500 cùng đạt 10/10.
Heading/Section 700 được chọn cho demo vì tận dụng trực tiếp cấu trúc Markdown
của policy và có top-1 score trung bình nhỉnh hơn Recursive 500. Sentence có
score trung bình cao nhất nhưng chỉ đạt 7/10 vì score lớn ở một chunk chưa đảm
bảo chunk đó chứa đủ điều kiện. FixedSize cũng đạt 7/10 do biên cứng chia tách
gold facts. Kết quả này cho thấy phải đánh giá hạng, độ đầy đủ và agent answer,
không chọn chiến lược chỉ bằng similarity score.

> **Đối chiếu với report cá nhân:** Bốn report cá nhân lưu các lượt thử độc lập,
> gồm cả cấu hình/backend khác, nên score ở đó vẫn được giữ nguyên cho phần cá
> nhân. Bảng trên là lượt chuẩn hóa duy nhất dùng để chấm và so sánh phần nhóm.

---

## 3. Câu hỏi đánh giá & Chất lượng truy xuất — Nhóm (10 điểm)

### Đúng 5 câu hỏi và câu trả lời chuẩn

| # | Câu hỏi | Câu trả lời chuẩn | Chunk chứa thông tin |
|---|---|---|---|
| 1 | Thông thường sinh viên đăng ký bao nhiêu tín chỉ mỗi học kỳ và học vượt có cần phê duyệt không? | Thông thường là 15 tín chỉ mỗi học kỳ; đăng ký vượt tải cần được phê duyệt. | `vinuni-registrar-faq::chunk_1` — Registration and study load |
| 2 | Người dùng thư viện được mượn tối đa bao nhiêu tài liệu và trong bao lâu? | Sinh viên đại học được mượn tối đa 3 tài liệu, mỗi tài liệu trong 2 tuần. | `vinuni-library-undergraduate::chunk_1` — Borrowing |
| 3 | Sinh viên phải gửi yêu cầu quay lại học sau thời gian nghỉ trước khi học kỳ bắt đầu bao lâu? | Yêu cầu quay lại học phải được nộp ít nhất một tháng trước khi học kỳ bắt đầu. | `vinuni-forms-petitions::chunk_3` — Program and study-status changes |
| 4 | Điều kiện GPA để duy trì học bổng merit loại Full hoặc 100% là gì? | GPA năm học phải từ 3.2; không có vi phạm Tier 3/4; hoàn thành tự đánh giá E.X.C.E.L và trao đổi với advisor. | `vinuni-scholarship-maintenance::chunk_2` — Full and 100-percent merit scholarships |
| 5 | Khi một lớp đã đầy, SIS xử lý đăng ký thế nào và sinh viên nên làm gì? | Không thể đăng ký cho tới khi có chỗ trống; SIS không có waitlist nên sinh viên cần kiểm tra định kỳ. | `vinuni-course-registration::chunk_3` — Restrictions and common issues |

Câu 2 được chạy với bộ lọc K3 bắt buộc:
`metadata_filter={"audience": "student"}`.

### Kết quả chiến lược được chọn — Heading/Section 700

| # | Top-1 đúng tài liệu? | Top-1 score | Gold facts đủ trong chunk? | Agent answer đúng? | Điểm |
|---|---|---:|---|---|---:|
| 1 | Có | 0.5975 | Có | Có | 2/2 |
| 2 | Có | 0.6631 | Có | Có | 2/2 |
| 3 | Có | 0.5946 | Có | Có | 2/2 |
| 4 | Có | 0.7570 | Có | Có | 2/2 |
| 5 | Có | 0.6794 | Có | Có | 2/2 |
| **Tổng** | **5/5** | | **5/5** | **5/5** | **10/10** |

### Tác dụng của metadata filter

Trên câu hỏi thư viện:

| Cấu hình | Relevant chunks trong top-3 | Precision@3 |
|---|---:|---:|
| Không lọc | 2/3 | 0.6667 |
| `audience=student` | 2/3 | 0.6667 |
| `audience=student, department=library` | 3/3 | **1.0000** |

Chỉ lọc `audience=student` không thay đổi kết quả vì cả 7 tài liệu hiện đều dành
cho sinh viên. Khi kết hợp `department=library`, kết quả nhiễu từ Registrar bị
loại và Precision@3 tăng lên 1.0. Điều này cho thấy filter hữu ích khi metadata
có khả năng phân biệt corpus; filter trên một trường đồng nhất không mang thêm
thông tin.

### Failure analysis

Failure case rõ nhất trong benchmark chuẩn hóa là câu 3 với FixedSize 500:
chunk đúng từ `vinuni-forms-petitions` chỉ đứng hạng 2, sau một chunk Registrar
có các từ gần nghĩa về học kỳ và yêu cầu. Ở câu 4 và 5, tài liệu đúng đứng hạng
1 nhưng biên 500 ký tự tách một số gold facts sang chunk khác, khiến agent answer
top-1 thiếu điều kiện và mỗi câu chỉ được 1 điểm.

Nguyên nhân là ranh giới ký tự cứng không tôn trọng section hoặc nhóm điều kiện.
Overlap 50 chỉ giữ được ngữ cảnh sát biên, không nối lại các facts cách nhau xa
hơn. Cải tiến đã kiểm chứng là Recursive 500 hoặc Heading/Section 700: cả hai đưa
đúng tài liệu lên hạng 1 và giữ đủ gold facts cho 5/5 câu, đạt 10/10.

---

## 4. Thuyết trình (Demo) & Bài học nhóm — Nhóm (5 điểm)

### Ba insight chính

1. Similarity score cao chưa đủ để kết luận retrieval tốt; Sentence có score
   trung bình cao nhất nhưng mất điểm ở ba câu (Q3 đúng ở hạng 2, Q4–Q5 thiếu
   gold facts) và chỉ đạt 7/10.
2. Heading/Section 700 và Recursive 500 đều đạt 5/5, cho thấy ranh giới theo cấu
   trúc/đoạn phù hợp với corpus policy.
3. Metadata filter chỉ hữu ích nếu trường lọc phân biệt được ứng viên; kết hợp
   `audience` và `department` tốt hơn chỉ dùng `audience` trên corpus này.

### Bài học khi so sánh

Benchmark chuẩn hóa cho thấy cấu hình và backend phải được giữ cố định thì kết
quả mới có thể so sánh công bằng. Sentence có score trung bình cao nhất 0.6735
nhưng chỉ đạt 7/10; Heading/Section 700 và Recursive 500 có score trung bình thấp
hơn nhưng giữ đủ gold facts và đạt 10/10. Vì vậy nhóm đánh giá cả hạng top-3,
agent answer, khả năng truy vết và độ đầy đủ context thay vì chỉ chọn score lớn
nhất.

### Nếu làm lại

Nhóm sẽ bổ sung tài liệu cho nhiều `audience` khác nhau để kiểm thử filter
`audience` thực sự, lưu heading path vào metadata của từng chunk, và mở rộng
benchmark bằng các câu hỏi có ngoại lệ hoặc cần kết hợp hai section. Nhóm cũng sẽ
đánh giá thêm recall và độ ổn định khi thay đổi `chunk_size`.

### Kịch bản demo

1. Chạy `.\.venv\Scripts\python.exe scripts\benchmark_group.py`.
2. Hiển thị bốn điểm retrieval và top-1 score trung bình.
3. Mở failure case FixedSize ở câu 3–5 và đối chiếu với Recursive 500.
4. So sánh filter thư viện: Precision@3 từ 0.6667 lên 1.0000.
5. Kết luận chọn Heading/Section 700 và xác nhận lượt chạy dùng cùng local model,
   đúng 5 query và Python 3.11.

---

## Tự Đánh Giá (Phần Nhóm)

| Tiêu chí | Điểm tự đánh giá |
|---|---:|
| Lựa chọn tài liệu | 10 / 10 |
| Thiết kế chiến lược | 15 / 15 |
| Chất lượng truy xuất | 10 / 10 |
| Chuẩn bị thuyết trình/demo | 5 / 5 |
| **Tổng phần nhóm** | **40 / 40** |
