STOCKVISION — HƯỚNG DẪN CHẠY DEMO

Dùng Python 3.10 hoặc 3.11. Trong PowerShell, mở thư mục chứa demo.py, các notebook, các module stock_forecast.py, stock_sequence.py, spy_sessions.py cùng các CSV. Trên máy mới chạy python -m venv .venv trước. Sau đó dùng

.\.venv\Scripts\python.exe -m pip install -r requirements_stock_demo.txt
.\.venv\Scripts\python.exe -m streamlit run demo.py

Trong VS Code chọn kernel .venv và Run All từ thư mục dự án. PyTorch tự dùng CUDA nếu có, hoặc dùng CPU. Notebook SPY đánh giá SPY. Notebook đa mã giữ phần EDA và đánh giá từng CSV trong thư mục. Notebook SPY dành phần chính cho LSTM và TFT với cửa sổ 30 nến. Notebook chạy lại mốc 6 epoch, sau đó cho mỗi cấu hình tối đa 100 epoch với patience 12 theo RMSE giá trên validation. Bảng test dùng mô hình fit lại đúng số epoch đã chọn. Hai hình đầu trong ket_qua_SPY trình bày đường học và mức cải thiện so với giữ nguyên giá. Notebook đa mã và chế độ 1 nến của demo dùng cấu hình 6 epoch cho LSTM/TFT.

Demo mở sẵn SPY.csv trong thư mục dự án và hỗ trợ Yahoo Finance cùng CSV tải lên. Chọn nguồn, mã và mô hình ở sidebar. CSV nhận Date, Open, High, Low, Close, Volume hoặc tiêu đề nhiều dòng của Yahoo. Giá cần nhất quán về phương pháp điều chỉnh. Yahoo được yêu cầu OHLC điều chỉnh. Cần ít nhất 189 nến sạch. Số nến thực nhận còn phụ thuộc mã và khoảng lịch sử.

Trong chế độ 1 nến, ứng dụng và notebook dùng chung đặc trưng và hàm huấn luyện hồi quy một bước. Chuỗi đủ dài qua các mốc 2020/2022 dùng mốc lịch, chuỗi ngắn dùng tỷ lệ 65/15/20. Với họ mô hình đã chọn, app chọn cấu hình trên validation, đo test rồi fit lại bằng mọi mẫu có nhãn để dự báo phiên kế tiếp. Bảng backtest chứa ngày đầu vào và ngày mục tiêu. Bảng xếp hạng và chatbot dùng quy tắc minh họa, lọc theo thời điểm dữ liệu. Nút tải xuất bảng xếp hạng. Ngày dự báo dùng lịch giao dịch Mỹ cho các mã Mỹ đi kèm. Mã chưa có lịch hiển thị là phiên kế tiếp.

Phần dự báo ba phiên trong notebook SPY dùng thêm spy_sessions.py. Sau khi phiên t đóng cửa, mô hình dự báo ba lợi suất từng phiên và ba mức giá tương ứng. Hai biểu đồ 03 và 04 trong ket_qua_SPY so sánh mô hình cũ/mới ở phiên +1 và đánh giá riêng +1/+2/+3. Tệp du_bao_tung_phien.csv lưu dự báo test theo mã mô hình, ngày phát, ngày đích và chân trời. Actual_leg và Pred_leg là log-lợi suất dạng thập phân. Chế độ 3 phiên giao dịch của demo gọi trực tiếp run_sessions cho mô hình được chọn, dùng nến ngày và giữ trọng số fit trước test cho cả backtest và dự báo mới nhất. Khi thiếu lịch sử cho mốc năm, demo dùng cách chia 65/15/20 và loại các nhãn +3 vượt ranh giới. Kết quả huấn luyện được lưu trong bộ nhớ đệm của ứng dụng.

Để xem lại kết quả SPY, mở tab Dự báo 3 phiên, chọn LSTM hoặc TFT và chọn Phiên gốc. Điểm đầu là giá đóng cửa đã biết. Ba điểm tiếp theo hiển thị giá dự báo, chiều và phần trăm thay đổi so với phiên liền trước. Ngày đích lịch sử lấy từ dữ liệu. Ngày tương lai của các mã Mỹ đi kèm lấy từ lịch giao dịch, mã chưa có lịch hiển thị thứ tự +1/+2/+3. Bảng xếp hạng dùng phiên +1.

Chọn phiên gốc trong giai đoạn test để xem đường Giá thực tế và các dự báo cùng phát tại phiên đó. Mục Phiên đối chiếu cho phép chọn riêng +1, +2 hoặc +3. Bảng chấm độ lệch = giá dự báo trừ giá đóng cửa thực tế của đúng ngày đích. Chiều được so từng bước liên tiếp trên mỗi đường giá. Phiên chưa đóng cửa để trống sai số và kết luận. Linear Regression, Random Forest và XGBoost học riêng log-lợi suất mỗi bước từ cùng đặc trưng tại phiên gốc, dùng cấu hình cố định và cùng tập refit trước test. Mốc giữ nguyên giá dự báo đi ngang ở cả ba bước.

TSLA_DanhGia_BaPhien.ipynb tái lập hai pipeline trên cùng bản TSLA Yahoo 5 năm đến 24/11/2026. Chọn nguồn “TSLA 5 năm (bản test)” trong demo để dùng đúng snapshot. Nút “Pipeline LSTM/TFT cho TSLA” chọn phiên bản gốc hoặc phiên bản học riêng chiều và biên độ theo biến động 20 phiên. Số liệu test, dự báo từng dòng và biểu đồ được lưu trong ket_qua_TSLA.

README.md tóm tắt thiết kế thí nghiệm và kết quả. Notebook TSLA cũng lưu lưới cấu hình validation, ngưỡng theo balanced accuracy và kết quả test sau hiệu chỉnh trong ket_qua_TSLA.

Để so sánh tác động của ngưỡng, chọn “3 phiên giao dịch”, “TSLA 5 năm (bản test)” và LSTM hoặc TFT. Chế độ “Hiệu chỉnh ngưỡng (so sánh trước–sau)” mở mặc định ngày 14/05/2026 và dùng kết quả test đã lưu. Chọn cả ba phiên hoặc lọc từng phiên để xem giá thực tế, sai số và kết luận đúng chiều.
