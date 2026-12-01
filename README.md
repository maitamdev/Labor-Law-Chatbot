# VietLaborAI

Trợ lý tra cứu pháp luật lao động Việt Nam. Ứng dụng dùng Streamlit, truy hồi BM25 và Chroma, mô hình cục bộ qua Ollama và tùy chọn mở rộng căn cứ bằng Neo4j. Supabase quản lý tài khoản và lịch sử hội thoại theo chủ sở hữu.

## Chạy ứng dụng

Cần Python 3.11 hoặc 3.12 và Ollama. Từ thư mục dự án, chạy các lệnh sau trong PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b-instruct-q4_0
```

Kho Git phân phối mã nguồn. Để chạy tra cứu trên máy mới, chép thư mục `data/processed/` từ bộ dữ liệu VietLaborAI đã chuẩn hóa vào cùng vị trí trong bản clone. Trên máy đang có dữ liệu, có thể liên kết cả thư mục `data` vào bản clone mới. Ví dụ trên Windows, chạy từ bản clone mới: `New-Item -ItemType Junction -Path data -Target 'D:\chatbot-law\data'`. Trên Linux dùng `ln -s /duong-dan/den/data data`.

Kho luật chính là `data/processed/legal_documents_v3.jsonl`. Các tệp đi kèm cung cấp neo câu hỏi, tình huống và từ điển phục hồi dấu. Để dựng chỉ mục trên máy mới, tải mô hình biểu diễn và chạy:

```shell
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', allow_patterns=['*.json', '*.model', 'pytorch_model.bin'])"
python scripts/build_index_v3.py
python scripts/health_check.py
python -m app.main
```

Có thể dùng lại hai thư mục chỉ mục `storage/bm25_v3/` và `storage/chroma_v3/` của cùng phiên bản dữ liệu. Lệnh kiểm tra hiển thị `index_counts_match` khi số đoạn ở kho luật và hai chỉ mục khớp nhau. Mở [giao diện cục bộ](http://127.0.0.1:8501/). Trên Windows, `run_app.bat` cũng khởi chạy ứng dụng bằng môi trường ảo.

## Supabase

1. Áp dụng các tệp SQL chưa chạy trong [supabase/migrations](supabase/migrations), theo thứ tự tên. Sao chép [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) thành `.streamlit/secrets.toml`. Điền URL của project, publishable key hoặc anon key và `APP_PUBLIC_URL`. Khóa đặc quyền chỉ dùng ở máy chủ khi gửi lời mời quản trị.
2. Trong Supabase Auth, bật xác minh email và thiết lập Site URL, các redirect URL được phép và SMTP. `APP_PUBLIC_URL` phải trùng địa chỉ ứng dụng. Đặt `VIETLABOR_SUPPORT_EMAIL` thành địa chỉ hỗ trợ của đơn vị vận hành.
3. Với các mẫu thư xác nhận, khôi phục và mời quản trị, dùng liên kết `{{ .RedirectTo }}/?token_hash={{ .TokenHash }}&amp;type=email`. Thay giá trị cuối bằng `recovery` cho thư khôi phục và `invite` cho thư mời.
4. Để cấp quản trị viên chính đầu tiên, thay UUID mẫu trong [supabase/bootstrap_admin.sql](supabase/bootstrap_admin.sql) bằng UUID của tài khoản đã xác minh rồi chạy tệp một lần trong SQL Editor.

## Neo4j và Docker

Khi dùng Neo4j, đặt các biến kết nối theo [.env.example](.env.example) rồi chạy `python scripts/build_graph_index.py`. Để dùng Docker Compose, cung cấp `NEO4J_PASSWORD`, thư mục cache mô hình `HF_CACHE_DIR`, dữ liệu và hai chỉ mục trên máy chủ, sau đó chạy `docker compose up -d`. Cấu hình dịch vụ và các thư mục gắn vào container nằm trong [docker-compose.yml](docker-compose.yml).

## Kiểm thử

Dùng Node.js 22.13+ và môi trường Python đã kích hoạt. Các lệnh sau chạy trên bản clone chỉ có mã nguồn:

```shell
python -m pip install -e ".[dev]"
npm ci
ruff check app config graph ingestion law_crawler models rag scripts tests ui
pyright
python -m pytest -m "not local_data and not integration and not ollama"
node scripts/test_account_frontend.mjs
node scripts/test_supabase_rls.mjs
```

Để chạy toàn bộ bộ kiểm thử, cung cấp thư mục `data/` của bản phát triển, gồm cả đầu vào thử nghiệm, dữ liệu huấn luyện và notebook dùng để kiểm tra quy trình Colab. Khởi động Ollama với mô hình đã cấu hình rồi chạy `python -m pytest --run-ollama`.
