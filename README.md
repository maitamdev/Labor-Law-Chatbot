<div align="center">

<img src="ui/static/logo_256.png" alt="VietLabor AI Logo" width="128" height="128" />

# VietLabor AI

**Trợ lý tra cứu pháp luật lao động Việt Nam — Hybrid RAG, Knowledge Graph & Evidence-Grounded Pipeline**

[![CI](https://github.com/maitamdev/Labor-Law-Chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/maitamdev/Labor-Law-Chatbot/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20(Qwen%202.5)-111827)
![Neo4j](https://img.shields.io/badge/Graph-Neo4j%205.15-008CC1?logo=neo4j&logoColor=white)
![Supabase](https://img.shields.io/badge/Auth%20%26%20RLS-Supabase-3ECF8E?logo=supabase&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

</div>

---

**VietLabor AI** là hệ thống trợ lý tra cứu pháp luật lao động Việt Nam chạy cục bộ, tập trung vào độ chính xác trích dẫn theo từng điều, khoản, điểm và kiểm soát hiệu lực văn bản theo thời điểm. Ứng dụng kết hợp truy hồi lai (**BM25s + ChromaDB / BGE-M3 + Cross-Encoder Reranker**), mở rộng quan hệ dẫn chiếu tùy chọn bằng **Neo4j**, sinh câu trả lời cục bộ qua **Ollama** và quản lý tài khoản, lịch sử hội thoại, cổng quản trị an toàn qua **Supabase (PostgreSQL + RLS)**.

---

## Tính năng nổi bật

- **Truy hồi lai đa tầng (Hybrid Retrieval + RRF + Reranker):** Kết hợp tìm kiếm từ khóa pháp lý chính xác (`BM25Retriever` với tokenizer bảo toàn số hiệu văn bản, `Điều`, `Khoản`, tỷ lệ `%`, tiền tệ), tìm kiếm ngữ nghĩa (`ChromaDB` + `BAAI/bge-m3` chạy offline 100%), hợp nhất Reciprocal Rank Fusion (`HybridRetriever`) và tái xếp hạng (`CrossEncoderReranker`).
- **Mở rộng đồ thị tri thức pháp lý (tùy chọn Neo4j):** Lưu và truy vấn quan hệ dẫn chiếu, văn bản hướng dẫn, sửa đổi/bổ sung, thay thế và chế tài xử phạt (`HybridGraphRetriever`, `LegalGraphRetriever`).
- **Pipeline định hướng chứng cứ & chống suy diễn:**
  - Phân rã câu hỏi đa vấn đề (`IssueDecomposer`), phân tích ngữ cảnh hội thoại và câu hỏi nối tiếp (`FollowupRewriter`).
  - Kiểm tra điều kiện tiên quyết (`MaterialPremiseGate`), ràng buộc hiệu lực theo thời điểm (`temporal_validity`) và rà soát độ đầy đủ chứng cứ (`EvidenceCompletenessGate`).
  - Bộ tính toán xác định (`BenefitCalculator`, `penalty_calculator`, `retirement_age`) cho các bài toán số học pháp lý (làm thêm giờ, thử việc, tuổi nghỉ hưu, trợ cấp, mức xử phạt) thay vì để LLM tự đoán số.
  - Ánh xạ chứng cứ (`EvidenceMapper`) và kiểm định đầu ra (`OutputValidator`) với chế độ khóa nguồn trích dẫn nghiêm ngặt (`STRICT_CITATION_OWNERSHIP`).
- **Đọc tài liệu đính kèm & OCR cục bộ:** Hỗ trợ tải lên PDF, DOCX, TXT và hình ảnh để trích xuất nội dung phục vụ tra cứu qua `PyMuPDF`, `python-docx` và `rapidocr-onnxruntime`.
- **Tài khoản, quyền riêng tư & cổng quản trị (Supabase + RLS):** Đăng ký, đăng nhập, khôi phục/đổi mật khẩu, đồng bộ lịch sử trò chuyện theo chủ sở hữu, phản hồi có đồng ý tường minh, cổng quản trị người dùng/văn bản/nhật ký kiểm toán và bộ kiểm tra bảo mật RLS trên PostgreSQL.

---

## Kiến trúc xử lý

```mermaid
flowchart TD
    U[Người dùng / Streamlit UI<br/>ui/chat_page.py] --> CS[ChatService & Answer Cache<br/>app/chat_service.py]
    CS --> QP[Chuẩn hóa & Phân rã vấn đề<br/>QueryRouter · IssueDecomposer · FollowupRewriter]
    QP --> BM25[BM25s Lexical<br/>rag/bm25_retriever.py]
    QP --> DENSE[ChromaDB + BAAI/bge-m3<br/>rag/vectorstore.py]
    QP -.-> NEO[Neo4j Knowledge Graph<br/>graph/retriever.py]
    BM25 --> RRF[Hybrid Fusion & Cross-Encoder Rerank<br/>rag/hybrid_graph_retriever.py · rag/reranker.py]
    DENSE --> RRF
    NEO -.-> RRF
    RRF --> ES[Chọn chứng cứ & Kiểm tra điều kiện<br/>EvidenceSelector · MaterialPremiseGate · temporal_validity]
    ES --> CALC[Bộ tính toán xác định & Tra cứu quy tắc<br/>BenefitCalculator · StatutoryConstraintEngine]
    ES --> LLM[Local Qwen 2.5 qua Ollama<br/>models/local_llm.py]
    CALC --> VAL[Ánh xạ & Kiểm định trích dẫn<br/>EvidenceMapper · OutputValidator]
    LLM --> VAL
    VAL --> OUT[Câu trả lời kèm căn cứ điều/khoản/điểm]
```

---

## Cấu trúc mã nguồn

Kho Git phân phối **mã nguồn sạch**; dữ liệu văn bản luật, chỉ mục vector/BM25 và cache mô hình được tách ra ngoài (đã cấu hình trong [.gitignore](.gitignore)).

```text
.
├── app/                # Entry point (app/main.py), chat service, cache, tài khoản, admin & upload
├── config/             # Cấu hình đường dẫn/môi trường, metadata văn bản, hiệu lực điều khoản, Supabase, Semgrep rules
├── graph/              # Schema, builder, connector & retriever cho Neo4j Legal Knowledge Graph
├── ingestion/          # Loader, OCR, parser, chuẩn hóa & phục hồi dấu cho văn bản pháp luật
├── law_crawler/        # Trình thu thập văn bản quy phạm pháp luật từ cổng chính thức
├── models/             # Quản lý kết nối mô hình LLM cục bộ qua Ollama
├── rag/                # Lõi RAG: BM25, vector store, reranker, issue decomposer, calculator & validator
├── scripts/            # Công cụ dựng chỉ mục, kiểm tra sức khỏe, benchmark, quét bảo mật & test JS/RLS
├── supabase/           # Schema migrations (SQL) và script khởi tạo quản trị viên đầu tiên
├── tests/              # Bộ kiểm thử unit, tích hợp, bảo mật, UI (AppTest) và PostgreSQL RLS
├── ui/                 # Giao diện Streamlit, session HTTP, frontend JS/CSS và tài nguyên tĩnh
├── .github/workflows/  # Pipeline GitHub Actions CI
├── Dockerfile          # Đóng gói container ứng dụng (non-root, CPU PyTorch)
├── docker-compose.yml  # Triển khai trọn bộ app + Ollama (CPU/GPU) + Neo4j
├── pyproject.toml      # Khai báo package, dependencies, pytest markers & cấu hình Ruff
└── pyrightconfig.json  # Cấu hình kiểm tra kiểu tĩnh Pyright
```

---

## Yêu cầu hệ thống

| Thành phần | Phiên bản / Ghi chú |
| :--- | :--- |
| **Python** | `3.11` hoặc `3.12` (`>=3.11,<3.13`) |
| **Ollama** | Cài đặt cục bộ và kéo sẵn mô hình mặc định `qwen2.5:7b-instruct-q4_0` |
| **Embedding Model** | `BAAI/bge-m3` trong cache Hugging Face (ứng dụng chạy offline với `HF_HUB_OFFLINE=1`) |
| **Node.js** | `22.13+` *(chỉ cần khi chạy kiểm thử frontend & PostgreSQL PGlite RLS)* |
| **Neo4j / Supabase** | Tùy chọn *(Neo4j 5.15 cho mở rộng đồ thị; Supabase cho tài khoản, lịch sử đám mây & cổng quản trị)* |

---

## Cài đặt & Chạy cục bộ

### 1. Cài đặt môi trường Python và mô hình

Trên Windows PowerShell từ thư mục gốc dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b-instruct-q4_0
```

*(Trên Linux/macOS dùng `source .venv/bin/activate` thay cho `Activate.ps1`.)*

### 2. Chuẩn bị dữ liệu và dựng chỉ mục

Vì kho Git chỉ chứa mã nguồn, hãy đặt dữ liệu chuẩn hóa VietLabor AI vào `data/processed/legal_documents_v3.jsonl` (cùng các tệp neo câu hỏi và từ điển đi kèm trong `data/processed/`), hoặc liên kết từ thư mục dữ liệu có sẵn:

- **Windows (PowerShell):** `New-Item -ItemType Junction -Path data -Target "D:\duong-dan\den\data"`
- **Linux/macOS:** `ln -s /duong-dan/den/data data`

Tải sẵn trọng số biểu diễn `BAAI/bge-m3` vào cache Hugging Face và dựng chỉ mục BM25 + ChromaDB:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', allow_patterns=['*.json', '*.model', 'pytorch_model.bin'])"
python scripts/build_index_v3.py
python scripts/health_check.py
```

Có thể dùng lại trực tiếp hai thư mục chỉ mục `storage/bm25_v3/` và `storage/chroma_v3/` cùng phiên bản dữ liệu. Lệnh `health_check.py` sẽ xác nhận `index_counts_match` khi số đoạn trong kho luật khớp với cả hai chỉ mục.

### 3. Khởi chạy ứng dụng

```bash
python -m app.main
```

Mở trình duyệt tại [http://127.0.0.1:8501/](http://127.0.0.1:8501/). Trên Windows có thể chạy trực tiếp tệp [run_app.bat](run_app.bat).

---

## Cấu hình môi trường

Sao chép [.env.example](.env.example) khi cần tùy biến biến môi trường (không commit tệp `.env` hoặc `.streamlit/secrets.toml`):

| Biến môi trường | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `VIETLABOR_HOST` / `VIETLABOR_PORT` | `127.0.0.1` / `8501` | Địa chỉ và cổng bind mặc định (chỉ lắng nghe cục bộ) |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Endpoint của Ollama daemon |
| `OLLAMA_MODEL` | `qwen2.5:7b-instruct-q4_0` | Tên mô hình LLM trong Ollama |
| `NEO4J_ENABLED` | `false` | Bật/tắt truy hồi đồ thị Neo4j (`true` / `false`) |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | `bolt://127.0.0.1:7687` / `neo4j` | Thông tin kết nối Neo4j (nên cấp `NEO4J_PASSWORD` qua biến môi trường) |
| `VIETLABOR_STRICT_CITATIONS` | `1` | Chỉ cho phép trích dẫn điều/khoản nằm trong tập chứng cứ đã khóa |
| `VIETLABOR_LLM_FOLLOWUP_REWRITE` | `1` | Viết lại câu hỏi nối tiếp thành câu hỏi độc lập bằng LLM |
| `VIETLABOR_OLLAMA_WARMUP` | `1` | Làm nóng mô hình Ollama khi khởi động |
| `VIETLABOR_SUPPORT_EMAIL` | `""` | Địa chỉ email hỗ trợ và liên hệ quyền riêng tư hiển thị trên giao diện |

---

## Thiết lập Supabase (Tài khoản, Lịch sử & Quản trị)

1. Áp dụng lần lượt toàn bộ các tệp SQL trong [supabase/migrations](supabase/migrations) theo đúng thứ tự tên tệp:
   - `202610220001_accounts_admin.sql`
   - `202610220002_admin_workflows.sql`
   - `202610240003_privacy_permissions.sql`
   - `202610240004_conversation_version_and_bootstrap.sql`
   - `202612010001_conversation_conflicts.sql`
2. Sao chép [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) thành `.streamlit/secrets.toml`, điền `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY` (hoặc anon key) và `APP_PUBLIC_URL`. Khóa `SUPABASE_SERVICE_ROLE_KEY` chỉ dùng phía máy chủ khi gửi lời mời quản trị, tuyệt đối không đưa vào mã frontend.
3. Trong **Supabase Auth**, bật xác minh email và cấu hình `Site URL`, `Redirect URLs` trùng với `APP_PUBLIC_URL`, cùng SMTP gửi thư. Với các mẫu email xác nhận, khôi phục mật khẩu và mời quản trị, dùng mẫu liên kết:
   ```text
   {{ .RedirectTo }}/?token_hash={{ .TokenHash }}&type=email
   ```
   *(Thay `type=email` bằng `recovery` cho thư khôi phục và `invite` cho thư mời.)*
4. Để cấp quản trị viên chính đầu tiên, thay UUID mẫu trong [supabase/bootstrap_admin.sql](supabase/bootstrap_admin.sql) bằng UUID của tài khoản đã xác minh rồi chạy một lần trong SQL Editor.

---

## Neo4j & Triển khai Docker Compose

Khi dùng Neo4j độc lập, cấu hình `NEO4J_*` theo [.env.example](.env.example) rồi nạp đồ thị từ kho luật:

```bash
python scripts/build_graph_index.py
```

Để chạy trọn bộ `app` + `ollama` + `neo4j` bằng [docker-compose.yml](docker-compose.yml) (tất cả cổng đều mặc định bind về `127.0.0.1`), chuẩn bị sẵn `data/`, `storage/`, `HF_CACHE_DIR` (chứa `BAAI/bge-m3`) và biến `NEO4J_PASSWORD`:

```bash
# Chế độ CPU mặc định
docker compose up -d

# Chế độ GPU NVIDIA (yêu cầu nvidia-container-toolkit)
OLLAMA_BASE_URL=http://ollama-gpu:11434 docker compose --profile gpu up -d ollama-gpu neo4j app

# Nạp đồ thị Neo4j lần đầu
docker compose run --rm app python scripts/build_graph_index.py
```

---

## Kiểm thử & Chất lượng mã nguồn

### Chạy trên bản clone chỉ có mã nguồn (giống GitHub Actions CI)

```bash
python -m pip install -e ".[dev]"
npm ci

ruff check app config graph ingestion law_crawler models rag scripts tests ui
pyright
python -m pytest -m "not local_data and not integration and not ollama"
node scripts/test_account_frontend.mjs
node scripts/test_supabase_rls.mjs
```

### Quét bảo mật tĩnh (Semgrep)

```bash
python scripts/security_scan.py
```

### Chạy đầy đủ toàn bộ bộ kiểm thử (cần dữ liệu cục bộ & Ollama)

Khi đã cung cấp thư mục `data/`, dựng chỉ mục trong `storage/` và khởi động Ollama với mô hình đã cấu hình:

```bash
python -m pytest --run-ollama
```

---

## Tuyên bố miễn trừ trách nhiệm

*VietLabor AI là công cụ hỗ trợ tra cứu và đối chiếu quy định pháp luật lao động Việt Nam phục vụ học tập, nghiên cứu và tham khảo nhanh. Mọi kết quả do hệ thống tạo ra chỉ mang tính chất tham khảo và không thay thế cho ý kiến tư vấn pháp lý chính thức của luật sư hoặc cơ quan nhà nước có thẩm quyền.*

## Giấy phép

Phát hành theo giấy phép [MIT License](LICENSE).
