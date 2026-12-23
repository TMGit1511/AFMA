# BẢNG 1.2: Các cạm bẫy phổ biến trong Machine Learning Tài chính
*(Dịch từ "TABLE 1.2 Common Pitfalls in Financial ML" - Advances in Financial Machine Learning)*

| # | Danh mục (Category) | Cạm bẫy (Pitfall) | Giải pháp (Solution) | Chương (Chapter) |
|---|---|---|---|---|
| **1** | Nhận thức luận *(Epistemological)* | Mô hình Sisyphus *(The Sisyphus paradigm)* | Mô hình siêu chiến lược *(The meta-strategy paradigm)* | 1 |
| **2** | Nhận thức luận *(Epistemological)* | Nghiên cứu thông qua kiểm định lùi *(Research through backtesting)* | Phân tích tầm quan trọng của đặc trưng *(Feature importance analysis)* | 8 |
| **3** | Xử lý dữ liệu *(Data processing)* | Lấy mẫu theo thời gian chronos *(Chronological sampling)* | Đồng hồ khối lượng *(The volume clock)* | 2 |
| **4** | Xử lý dữ liệu *(Data processing)* | Lấy vi phân số nguyên *(Integer differentiation)* | Lấy vi phân phân số *(Fractional differentiation)* | 5 |
| **5** | Phân loại *(Classification)* | Gắn nhãn theo khung thời gian cố định *(Fixed-time horizon labeling)* | Phương pháp ba rào cản *(The triple-barrier method)* | 3 |
| **6** | Phân loại *(Classification)* | Học đồng thời vị thế (mua/bán) và quy mô *(Learning side and size simultaneously)* | Gắn nhãn siêu dữ liệu *(Meta-labeling)* | 3 |
| **7** | Phân loại *(Classification)* | Đánh trọng số các mẫu không IID *(Weighting of non-IID samples)* | Trọng số hóa độ duy nhất; Bootstrap tuần tự *(Uniqueness weighting; sequential bootstrapping)* | 4 |
| **8** | Đánh giá *(Evaluation)* | Rò rỉ thông tin trong xác thực chéo *(Cross-validation leakage)* | Làm sạch dữ liệu và thiết lập thời gian chờ *(Purging and embargoing)* | 7, 9 |
| **9** | Đánh giá *(Evaluation)* | Kiểm định lùi tịnh tiến theo lịch sử *(Walk-forward (historical) backtesting)* | Xác thực chéo kết hợp có làm sạch dữ liệu *(Combinatorial purged cross-validation)* | 11, 12 |
| **10** | Đánh giá *(Evaluation)* | Khớp quá mức trong kiểm định lùi *(Backtest overfitting)* | Kiểm định lùi trên dữ liệu tổng hợp; Tỷ lệ Sharpe điều chỉnh lạm phát *(Backtesting on synthetic data; the deflated Sharpe ratio)* | 10–16 |