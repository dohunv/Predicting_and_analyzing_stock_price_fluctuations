# Dự báo và phân tích biến động giá cổ phiếu bằng LSTM và TFT

## Tóm tắt

Đồ án nghiên cứu dự báo giá đóng cửa và chiều biến động trong tối đa ba phiên giao dịch. Thí nghiệm một phiên dùng bảy mã và đối chiếu LSTM, Temporal Fusion Transformer (TFT), Linear Regression, Random Forest, XGBoost và mốc giữ nguyên giá. Thí nghiệm ba phiên tập trung vào SPY và TSLA, với cùng các ngày kiểm thử cho mọi mô hình trong từng phép so sánh. Trên SPY, LSTM và TFT có RMSE thấp hơn mốc giữ nguyên giá từ 0,14% đến 0,35% tùy chân trời. Trên TSLA, ngưỡng chọn bằng balanced accuracy trên validation giúp LSTM phát hiện phiên giảm ở cả ba chân trời. LSTM +2 thấp hơn mốc giữ nguyên giá khoảng 0,0013 USD. TFT tiếp tục dự báo tăng trên toàn bộ tập test TSLA sau hiệu chỉnh.

**Từ khóa** · chuỗi thời gian tài chính, LSTM, TFT, dự báo nhiều chân trời, balanced accuracy.

## 1. Câu hỏi nghiên cứu

1. LSTM và TFT có giảm sai số giá đóng cửa so với mốc giữ nguyên giá ở từng phiên +1, +2 và +3 không?
2. Dự báo log-lợi suất từng phiên và hiệu chỉnh ngưỡng có giúp nhận biết phiên giảm trên dữ liệu ngoài mẫu không?

## 2. Dữ liệu

Mỗi dòng dữ liệu là một nến ngày với thời gian, giá mở cửa, cao nhất, thấp nhất, đóng cửa và khối lượng (OHLCV). Phần phân tích khám phá khảo sát đường giá, biến động, khối lượng, tính dừng và tự tương quan. Dữ liệu được sắp theo thời gian, bỏ ngày trùng và các dòng thiếu hoặc không hữu hạn. Giá và khối lượng được kiểm tra trước khi tạo chỉ báo.

| Phạm vi | Dữ liệu | Giai đoạn quan sát |
|---|---|---|
| Một phiên, đa mã | AAPL, FPT.VN, MSFT, NVDA, SPY, TSLA, VFS | Ngày bắt đầu tùy mã. Sáu mã kết thúc 13/05/2026, riêng SPY đến 19/05/2026. |
| Ba phiên, SPY | 8.383 nến trong [SPY.csv](SPY.csv) | 29/01/1993–19/05/2026 |
| Ba phiên, TSLA | 1.254 nến Yahoo Finance, OHLC đã điều chỉnh trong [bản dữ liệu cố định](ket_qua_TSLA/TSLA_Yahoo_5y.csv) | 26/11/2021–24/11/2026 |

Bản TSLA dùng cho thí nghiệm ba phiên được lưu riêng để tái lập đúng phạm vi năm năm. Tệp `TSLA.csv` ở thư mục gốc phục vụ notebook đa mã.

## 3. Phương pháp và đánh giá

- **Dự báo một phiên.** Mô hình dự báo lợi suất từ giá đóng cửa đã biết ở phiên gốc. Bộ Basic dùng OHLCV. Bộ Full thêm RSI, MACD histogram, vị trí trong dải Bollinger, lợi suất trễ và khoảng cách tới SMA10/20. Notebook SPY so sánh 6 epoch với early stopping theo RMSE giá validation.
- **Dự báo ba phiên.** Tại thời điểm đóng cửa phiên gốc, mô hình dự báo trực tiếp ba log-lợi suất liên tiếp. Giá ở phiên +h bằng giá gốc nhân với hàm mũ của tổng log-lợi suất dự báo từ +1 đến +h. Chiều ở +2 được tính so với +1, và chiều ở +3 được tính so với +2.
- **Kiến trúc.** LSTM dùng hai lớp hồi tiếp. TFT trong đồ án là biến thể dự báo điểm theo từng mã, sử dụng chọn biến, encoder–decoder LSTM, attention một đầu và các khối gating. Cả hai mô hình học trên cửa sổ lịch sử kết thúc tại phiên gốc. [Bài báo LSTM](https://pubmed.ncbi.nlm.nih.gov/9377276/) · [Bài báo TFT](https://arxiv.org/abs/1912.09363)
- **Chia tập.** SPY và hầu hết mã trong thí nghiệm một phiên dùng mốc 2020 và 2022. VFS và TSLA năm năm dùng tỷ lệ 65/15/20 theo thứ tự thời gian. Khi dự báo ba phiên, các mẫu có nhãn +3 qua ranh giới bị loại. Scaler học trên lịch sử của lần fit. Cấu hình và epoch được chọn trên validation, sau đó fit lại trước test. Các ngày test được dự báo bằng trọng số cố định và cửa sổ thông tin đã quan sát tới từng ngày gốc.
- **Đối chứng và chỉ số.** Mốc giữ nguyên giá dự báo giá đóng cửa tại ngày gốc cho mọi chân trời. Quy tắc luôn tăng là đối chứng riêng cho chiều. Báo cáo dùng RMSE giá, độ đúng chiều theo phiên và số phiên giảm được phát hiện. Balanced accuracy là trung bình của tỷ lệ nhận đúng phiên tăng và tỷ lệ nhận đúng phiên giảm, tính trên các mẫu có giá thay đổi.

## 4. Kết quả thực nghiệm

### 4.1. Dự báo một phiên trên nhiều mã

Bảng tóm tắt cấu hình được chọn theo **RMSE validation** rồi chấm trên test. RMSE ở đơn vị giá gốc của từng mã.

| Mã | Số phiên test | Mô hình được chọn | RMSE test | RMSE giữ nguyên giá |
|---|---:|---|---:|---:|
| AAPL | 1.093 | Linear Regression | 3,72796 | 3,34110 |
| FPT.VN | 1.081 | LSTM | 1.487,97597 | 1.478,96224 |
| MSFT | 1.093 | LSTM | 5,92598 | 5,90572 |
| NVDA | 1.093 | TFT | 2,98632 | 2,99116 |
| SPY | 1.097 | Linear Regression | 5,56063 | 5,29208 |
| TSLA | 1.093 | Giữ nguyên giá | 10,35202 | 10,35202 |
| VFS | 212 | Giữ nguyên giá | 0,09148 | 0,09148 |

Trong cấu hình được validation chọn, TFT trên NVDA là trường hợp duy nhất có RMSE test thấp hơn mốc giữ nguyên giá. [Notebook đa mã và bảng theo từng họ mô hình](DA2_StockMarket.ipynb)

### 4.2. SPY · Chuyển từ một phiên sang ba phiên

Ở thí nghiệm một phiên, early stopping giảm RMSE test của LSTM từ **5,28999 xuống 5,28698 USD**. RMSE của TFT tăng từ **5,28510 lên 5,28938 USD**. Cả hai mô hình ở cả hai chế độ huấn luyện dự báo tăng trong 1.097 mẫu test.

Quy trình ba phiên học log-lợi suất và chiều trong cùng hàm loss. Cả hai mô hình bắt được các phiên giảm. Lợi ích về RMSE nhỏ so với mốc giữ nguyên giá.

| Phiên | Số mẫu test | RMSE giữ nguyên giá | LSTM RMSE | TFT RMSE | LSTM đúng chiều / bắt đúng giảm | TFT đúng chiều / bắt đúng giảm |
|---|---:|---:|---:|---:|---:|---:|
| +1 | 1.097 | 5,2921 | 5,2848 | 5,2847 | 52,32% · 186/506 | 52,32% · 95/506 |
| +2 | 1.096 | 7,3696 | 7,3548 | 7,3555 | 51,73% · 197/505 | 50,64% · 246/505 |
| +3 | 1.095 | 9,0242 | 9,0030 | 8,9926 | 51,23% · 173/504 | 54,89% · 25/504 |

Quy tắc luôn tăng đạt 53,69%–53,79% đúng chiều. TFT +3 vượt đối chứng này về độ đúng chiều và phát hiện 25 trong 504 phiên giảm thực tế. [Notebook SPY](DA2_StockMarket_SPY_DaSua_CoMarkdown.ipynb) · [Dự báo từng phiên](ket_qua_SPY/du_bao_tung_phien.csv)

![Độ đúng chiều, tỷ lệ phát hiện phiên giảm và RMSE trên SPY](ket_qua_SPY/04_ba_phien_giao_dich.png)

### 4.3. TSLA · Tối ưu và hiệu chỉnh ngưỡng theo chân trời

Thí nghiệm TSLA đánh giá đầu ra học riêng chiều và biên độ, chuẩn hóa theo biến động 20 phiên. Sau đó, tám cấu hình được thử cho từng mô hình trên hai khối validation. Cấu hình được chọn dùng cửa sổ 10 phiên cho LSTM và 30 phiên cho TFT. Sau khi fit lại, cả hai dự báo tăng trên toàn bộ test với ngưỡng 0.

Thí nghiệm hiệu chỉnh lấy sáu ngưỡng theo balanced accuracy của dự báo ngoài mẫu trên 168 ngày gốc validation. Ngưỡng được trừ khỏi log-lợi suất dự báo trước khi xác định chiều và tích lũy đường giá. Các ngưỡng được giữ cố định khi chấm test.

| Phiên | Số mẫu test | LSTM bắt đúng giảm | TFT bắt đúng giảm | LSTM balanced accuracy | TFT balanced accuracy | LSTM RMSE | TFT RMSE | RMSE giữ nguyên giá |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| +1 | 227 | 99/115 | 0/115 | 48,85% | 50,00% | 11,6009 | 11,6329 | 11,5991 |
| +2 | 226 | 18/114 | 0/114 | 51,64% | 50,00% | **15,9082** | 16,0034 | 15,9095 |
| +3 | 225 | 50/113 | 0/113 | 47,57% | 50,00% | 18,5215 | 18,6662 | 18,5093 |

Điểm TFT trên test luôn cao hơn ngưỡng tương ứng đã chọn bằng validation. Ở LSTM +1, tỷ lệ nhận đúng phiên giảm đạt 86,09% và tỷ lệ nhận đúng phiên tăng chỉ đạt 11,61%. Trường hợp ngày gốc 14/05/2026 minh họa sự thay đổi ở từng bước. LSTM sau hiệu chỉnh đổi sang giảm ở +1 và +2, trong khi giá thực tế giảm ở cả ba phiên. [Notebook TSLA](TSLA_DanhGia_BaPhien.ipynb) · [Bảng test trước và sau](ket_qua_TSLA/nguong_so_sanh_test.csv) · [Sáu ngưỡng validation](ket_qua_TSLA/nguong_can_bang_validation.csv)

![Số phiên giảm được phát hiện và chênh lệch RMSE so với giữ nguyên giá trên TSLA](ket_qua_TSLA/nguong_so_sanh_TSLA.png)

## 5. Thảo luận và giới hạn

Hai tiêu chí giá và hướng cần được đọc cùng nhau. Một mô hình có thể giảm nhẹ RMSE nhờ giữ dự báo sát giá gốc, đồng thời nhận diện rất ít phiên giảm. Kết quả SPY cho thấy lợi ích về RMSE trong giai đoạn khảo sát. Trên TSLA, hiệu chỉnh giúp thay đổi hành vi của LSTM, với mức chênh RMSE ở +2 rất nhỏ. Các lần thử dùng một seed và những giai đoạn test lịch sử đã được xem trong quá trình phát triển. Độ ổn định ở các giai đoạn thị trường khác, hiệu quả giao dịch và chi phí giao dịch nằm ngoài phạm vi đánh giá.

## 6. Tái lập và chạy demo

Dùng Python 3.10 hoặc 3.11. Trong PowerShell, chạy từ thư mục gốc của repo.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements_stock_demo.txt
.\.venv\Scripts\python.exe -m streamlit run demo.py
```

Trong Jupyter hoặc VS Code, chọn Python của `.venv` làm kernel rồi chạy **Run All** cho notebook cần tái lập. Lần chạy kiểm tra dùng Python 3.10 và PyTorch 2.7.1 trên CUDA. PyTorch tự chọn CPU khi CUDA không khả dụng. Thời gian chạy và kết quả số có thể thay đổi theo môi trường.

Trong demo, chọn **3 phiên giao dịch**, nguồn **SPY.csv của đồ án** hoặc **TSLA 5 năm (bản test)**, rồi chọn phiên gốc quá khứ để xem giá thực tế và sai lệch từng mô hình. Có thể chọn riêng +1, +2 hoặc +3. Demo có nguồn Yahoo Finance và tải CSV thủ công. Với **TSLA 5 năm (bản test)** và mô hình **LSTM** hoặc **TFT**, chọn **Hiệu chỉnh ngưỡng (so sánh trước–sau)**. Demo mở mặc định phiên gốc **14/05/2026** và đọc dự báo test đã lưu từ notebook để hiển thị cả hai phiên bản cùng giá đóng cửa thực tế. Bảng cho biết sai số giá, chiều và kết luận của từng phiên bản ở mỗi bước. [Dự báo dùng trong demo](ket_qua_TSLA/nguong_du_bao_test.csv)

| Tệp | Nội dung |
|---|---|
| [DA2_StockMarket.ipynb](DA2_StockMarket.ipynb) | EDA và đánh giá một phiên trên bảy mã |
| [DA2_StockMarket_SPY_DaSua_CoMarkdown.ipynb](DA2_StockMarket_SPY_DaSua_CoMarkdown.ipynb) | Đánh giá một và ba phiên trên SPY |
| [TSLA_DanhGia_BaPhien.ipynb](TSLA_DanhGia_BaPhien.ipynb) | Chẩn đoán thiên lệch, tối ưu và hiệu chỉnh ngưỡng trên TSLA |
| [stock_forecast.py](stock_forecast.py), [stock_sequence.py](stock_sequence.py), [spy_sessions.py](spy_sessions.py) | Dữ liệu, mô hình và đánh giá dùng chung |
| [demo.py](demo.py) | Ứng dụng Streamlit |
| [ket_qua_SPY](ket_qua_SPY), [ket_qua_TSLA](ket_qua_TSLA) | Bảng dự báo, chỉ số và hình thực nghiệm |
