### BÁO CÁO TỔNG THUẬT: PHƯƠNG PHÁP BẢN QUYỀN VÀ TIẾN BỘ TRONG HỌC MÁY TÀI CHÍNH

#### Tóm Tắt Điều Hành

Lĩnh vực đầu tư định lượng đang trải qua một bước chuyển dịch mang tính cách mạng từ các phương pháp thống kê tuyến tính truyền thống sang học máy (Machine Learning \- ML). Tuy nhiên, tỷ lệ thất bại của các dự án học máy trong tài chính hiện ở mức rất cao. Nguyên nhân cốt lõi xuất phát từ việc áp dụng sai lầm các kỹ thuật học máy tiêu chuẩn (vốn được thiết kế cho dữ liệu độc lập và phân phối chuẩn \- IID) vào các chuỗi thời gian tài chính chứa nhiều nhiễu, có tính phụ thuộc đường đi và tỷ lệ tín hiệu trên nhiễu thấp.  
Báo cáo tổng thuật này hệ thống hóa các nguyên lý và kỹ thuật nâng cao được phát triển nhằm giải quyết triệt để các thách thức đặc thù của tài chính định lượng, bao gồm:

* **Mô hình Siêu chiến lược (Meta-Strategy Paradigm):**  Thay thế mô hình làm việc đơn độc kiểu Sisyphus bằng quy trình sản xuất công nghiệp chuyên môn hóa theo nhóm, tương tự cấu trúc các Phòng Thí nghiệm Quốc gia Hoa Kỳ.  
* **Cấu trúc dữ liệu và Thanh biểu theo hướng thông tin:**  Loại bỏ các thanh biểu thời gian tiêu chuẩn (Time Bars) kém ổn định để chuyển sang các thanh biểu đô la (Dollar Bars) và thanh biểu theo mất cân bằng thông tin (Information-Driven Imbalance/Runs Bars) nhằm khôi phục đặc tính phân phối IID Gaussian.  
* **Kỹ thuật Gán nhãn Ba hàng rào và Gán nhãn Siêu cấp (Meta-Labeling):**  Thay thế phương pháp khung thời gian cố định bằng việc gán nhãn phụ thuộc đường đi (Path-Dependent) tích hợp hạn mức chốt lời, dừng lỗ động và thời gian đáo hạn. Kỹ thuật gán nhãn siêu cấp giúp tách biệt việc dự báo hướng giao dịch (Side) và quy mô vị thế (Size), nâng cao chỉ số F1-score và tối ưu hóa quyết định cho các quỹ định lượng kết hợp cơ bản.  
* **Xử lý Trọng số Mẫu và Lấy mẫu Khởi động Tuần tự (Sequential Bootstrap):**  Giải quyết rủi ro trùng lặp nhãn làm sai lệch mô hình đóng gói (Bagging) thông qua việc đo lường Độ độc nhất trung bình và áp dụng lấy mẫu tuần tự kiểm soát sự chồng chéo.  
* **Đặc trưng Vi phân Phân số (Fractional Differentiation):**  Xóa bỏ sự đánh đổi khắc nghiệt giữa tính dừng (Stationarity) và trí nhớ dữ liệu (Memory), giúp duy trì thông tin lịch sử dài hạn trong khi vẫn đảm bảo điều kiện dừng cho các thuật toán học máy.

#### Bản Chất Đặc Thù của Học Máy Tài Chính và Mô Hình Chuỗi Sản Xuất

##### Thách Thức Cốt Lõi và Sai Lầm Phổ Biến

Đa số các dự án học máy tài chính thất bại do áp dụng sai lầm quy trình nghiên cứu. Trong các nhà quản lý quỹ cảm tính, các chuyên gia làm việc độc lập trong các "tháp ngà" (Silos) và đưa ra quyết định dựa trên nhận định cá nhân. Khi các tổ chức áp dụng tư duy này cho đội ngũ định lượng—yêu cầu mỗi nhà toán học hay tiến sĩ tự phát triển trọn gói một chiến lược từ khâu xử lý dữ liệu đến giao dịch—họ rơi vào  **Mô hình Sisyphus** . Nhà nghiên cứu sẽ bị quá tải bởi khối lượng công việc khổng lồ và thường dẫn đến hai kết cục thất bại:

1. Chọn phải một kết quả dương tính giả (False Positive) bị quá khớp dữ liệu (Overfit) trong mô phỏng quá khứ.  
2. Rơi vào chiến lược đầu tư nhân tố chuẩn hóa (Standard Factor Investing) vốn đã quá đông đúc và có tỷ lệ Sharpe thấp.

Giải pháp bắt buộc cho các tổ chức định lượng thành công là chuyển sang  **Mô hình Siêu chiến lược** . Mô hình này tổ chức nghiên cứu theo dạng dây chuyền sản xuất công nghiệp, phân chia công việc thành từng trạm chuyên môn hóa.

##### Các Trạm Trong Chuỗi Sản Xuất Tài Chính

Chuỗi sản xuất nghiên cứu tài chính định lượng được chia thành các trạm công việc rõ ràng:  
Tên Trạm,Trách Nhiệm Chính,Yêu Cầu Chuyên Môn  
Quản trị Dữ liệu (Data Curators),"Thu thập, làm sạch, đánh chỉ mục, lưu trữ và điều chỉnh dữ liệu thô (giao thức FIX, sổ lệnh).","Vi cấu trúc thị trường, xử lý dữ liệu thời gian thực và lịch sử."  
Phân tích Đặc trưng (Feature Analysts),Biến đổi dữ liệu thô thành các tín hiệu có khả năng dự báo; xây dựng thư viện đặc trưng.,"Lý thuyết thông tin, xử lý tín hiệu, gán nhãn, tầm quan trọng đặc trưng."  
Xây dựng Chiến lược (Strategists),Chuyển đổi các đặc trưng thành thuật toán đầu tư; xây dựng lý thuyết kinh tế giải thích bản chất lợi nhuận.,"Khoa học dữ liệu, kinh tế học, hiểu biết sâu sắc về thị trường."  
Kểm tra Mô phỏng (Backtesters),Đánh giá hiệu quả chiến lược dưới nhiều kịch bản; đo lường xác suất quá khớp mô phỏng.,"Phương pháp thực nghiệm, thống kê nâng cao, kiểm định giả thuyết."  
Triển khai Sản xuất (Deployment Team),Tích hợp mã nguồn chiến lược vào hệ thống giao dịch thực tế với độ trễ tối thiểu.,"Tối ưu hóa thuật toán, tính toán hiệu năng cao (HPC), GPU, multiprocessing."  
Giám sát Danh mục (Portfolio Oversight),Quản lý vòng đời chiến lược thông qua các giai đoạn nghiêm ngặt.,"Quản trị rủi ro, phân bổ vốn tự động, phân tích rủi ro đóng góp."  
Vòng đời phát triển một chiến lược sau khi hoàn thành mô phỏng bao gồm 5 bước bắt buộc:

1. **Tạm hoãn (Embargo):**  Chạy chiến lược trên dữ liệu quan sát mới sau ngày kết thúc mô phỏng.  
2. **Giao dịch trên giấy (Paper Trading):**  Vận hành thực tế trên nguồn dữ liệu thời gian thực nhưng không xuống tiền thật để đo lường độ trễ và khả năng thực thi.  
3. **Tốt nghiệp (Graduation):**  Quản lý vị thế tiền thật độc lập hoặc trong rổ ensemble.  
4. **Tái phân bổ (Re-allocation):**  Điều chỉnh quy mô vốn tự động dựa trên hiệu quả thực tế out-of-sample.  
5. **Ngừng vận hành (Decommission):**  Chấm dứt chiến lược khi hiệu quả giảm sút dưới ngưỡng kỳ vọng trong một khoảng thời gian đủ dài.

#### Cấu Trúc Dữ Liệu Tài Chính và Phương Pháp Lấy Mẫu Thanh Biểu

##### Bốn Nhóm Dữ Liệu Tài Chính Cơ Bản

Dữ liệu tài chính được phân thành bốn nhóm với mức độ đa dạng và độ phức tạp tăng dần:

1. **Dữ liệu Cơ bản (Fundamental Data):**  Thông tin báo cáo tài chính, doanh thu, chi phí. Đặc trưng: Tần suất rất thấp, có độ trễ công bố (thường trễ 1.5 tháng so với ngày kết thúc kỳ báo cáo) và hay bị điều chỉnh/điền lùi (Backfilling/Reinstated). Sử dụng dữ liệu này nếu không điều chỉnh đúng mốc thời gian công bố thực tế sẽ dẫn đến các kết quả nghiên cứu sai lệch nghiêm trọng.  
2. **Dữ liệu Thị trường (Market Data):**  Tất cả hoạt động giao dịch trên sàn (tin nhắn FIX, sổ lệnh, khối lượng, hủy lệnh). Đặc trưng: Dung lượng cực lớn (vượt quá 10 TB/ngày), không cấu trúc và chứa nhiều dấu vết vi cấu trúc của các thuật toán giao dịch đối thủ.  
3. **Dữ liệu Phân tích (Analytics):**  Dữ liệu phái sinh đã qua xử lý từ nguồn gốc khác (tín hiệu tâm lý tin tức, khuyến nghị của nhà phân tích). Nhược điểm: Chi phí cao, phương pháp xử lý có thể bị định kiến hoặc thiếu minh bạch.  
4. **Dữ liệu Thay thế (Alternative Data):**  Thông tin sơ cấp chưa xuất hiện trên các nguồn truyền thống (hình ảnh vệ tinh, lưu lượng camera CCTV, dữ liệu định vị, tìm kiếm Google). Đặc trưng: Rất độc đáo, chi phí thu thập đắt đỏ và có rủi ro về mặt pháp lý/quyền riêng tư.

##### Kỹ Thuật Tạo Thanh Biểu Tiêu Chuẩn và Theo Hướng Thông Tin

Để đưa dữ liệu giao dịch bất định hình thành dạng bảng phù hợp với các thuật toán học máy, dữ liệu cần được nhóm thành các "thanh biểu" (Bars).  
Dữ liệu thô bất định hình (FIX, Ticks)   
       │  
       ├──► Thanh biểu Tiêu chuẩn (Standard Bars)  
       │       ├── Thời gian (Time Bars) ──► Kém, không nên dùng  
       │       ├── Tick (Tick Bars) ──► Gần phân phối Gaussian  
       │       ├── Khối lượng (Volume Bars) ──► Tốt hơn khi có phân mảnh lệnh  
       │       └── Giá trị Đô la (Dollar Bars) ──► Khuyến nghị sử dụng chính  
       │  
       └──► Thanh biểu Theo Hướng Thông tin (Information-Driven Bars)  
               ├── Imbalance Bars (TIBs, VIBs, DIBs) ──► Đo lường lệch dòng lệnh  
               └── Runs Bars (TRBs, VRBs, DRBs) ──► Theo dõi chuỗi lệnh liên tiếp

###### *Các Thanh Biểu Tiêu Chuẩn*

* **Thanh biểu Thời gian (Time Bars):**  Lấy mẫu theo khoảng thời gian cố định.  *Nhược điểm:*  Thị trường không xử lý thông tin ở tốc độ thời gian chuẩn. Thanh thời gian lấy mẫu thừa trong giai đoạn thị trường đóng băng và lấy mẫu thiếu khi thị trường biến động mạnh, dẫn đến hiện tượng phương sai thay đổi (Heteroscedasticity) và tự tương quan chuỗi.  
* **Thanh biểu Tick (Tick Bars):**  Lấy mẫu sau một số lượng giao dịch cố định. Giúp đưa chuỗi lợi nhuận về gần phân phối IID chuẩn hơn.  
* **Thanh biểu Khối lượng (Volume Bars):**  Lấy mẫu sau khi một số lượng đơn vị tài sản cố định được trao đổi. Khắc phục sự nhiễu do chia nhỏ lệnh của hệ thống khớp lệnh.  
* **Thanh biểu Đô la (Dollar Bars):**  Lấy mẫu dựa trên tổng giá trị giao dịch bằng tiền mặt. Đây là phương pháp ổn định nhất vì số lượng thanh biểu đô la mỗi ngày duy trì tính nhất quán ngay cả khi giá tài sản biến động hàng trăm phần trăm hoặc trải qua các sự kiện chia tách cổ phiếu, phát hành thêm.

###### *Các Thanh Biểu Theo Hướng Thông Tin*

Nhóm thanh biểu này điều chỉnh tần suất lấy mẫu tăng lên khi phát hiện sự xuất hiện của các nhà đầu tư có thông tin (Informed Traders) thông qua sự mất cân bằng của dòng lệnh:

* **Thanh biểu Mất cân bằng Tick/Khối lượng/Đô la (TIBs, VIBs, DIBs):**  Theo dõi sự tích lũy của hằng số hướng giá  \$b\_t \\in \\{-1, 1\\}\$  (xác định theo quy tắc Tick Rule) hoặc giá trị  \$b\_t v\_t\$ . Mẫu mới được khởi tạo khi tổng mất cân bằng vượt quá ngưỡng kỳ vọng  \$E\_0T \|2v^+ \- E\_0v\_t\|\$ .  
* **Thanh biểu Chuỗi lệnh (Runs Bars \- TRBs, VRBs, DRBs):**  Theo dõi độ dài của chuỗi các lệnh mua hoặc lệnh bán liên tiếp để phát hiện các giao dịch quét sổ lệnh (Sweeps) hoặc lệnh ẩn (Iceberg).

##### Quản Lý Chuỗi Đa Sản Phẩm và Thuật Toán ETF Trick

Khi nghiên cứu các rổ tài sản, chênh lệch giá (Spreads) hoặc hợp đồng tương lai cần cuộn hợp đồng (Roll), việc thay đổi trọng số hoặc giá tuyệt đối có thể tạo ra các khoảng nhảy giá ảo làm sai lệch mô hình học máy.  
**Thuật toán ETF Trick**  giải quyết vấn đề này bằng cách chuyển đổi bất kỳ rổ tài sản phức tạp nào thành một chuỗi chỉ số tổng lợi nhuận  \$K\_t\$  đại diện cho giá trị của 1 đô la đầu tư ban đầu:  
\$\$h\_{i,t} \= \\begin{cases} \\frac{\\omega\_{i,t} K\_t}{o\_{i,t+1} \\phi\_{i,t} \\sum\_{i=1}^I \|\\omega\_{i,t}\|} & \\text{nếu } t \\in B \\\\ h\_{i,t-1} & \\text{nếu } t \\notin B \\end{cases}\$\$  
\$\$\\delta\_{i,t} \= \\begin{cases} p\_{i,t} \- o\_{i,t} & \\text{nếu } (t-1) \\in B \\\\ \\Delta p\_{i,t} & \\text{nếu } (t-1) \\notin B \\end{cases}\$\$  
\$\$K\_t \= K\_{t-1} \+ \\sum\_{i=1}^I h\_{i,t-1} \\phi\_{i,t} (\\delta\_{i,t} \+ d\_{i,t})\$\$  
Trong đó:

* \$o\_{i,t}\$  và  \$p\_{i,t}\$  là giá mở cửa và đóng cửa của tài sản  \$i\$  tại thanh  \$t\$ .  
* \$\\phi\_{i,t}\$  là giá trị tiền mặt của một điểm biến động giá (bao gồm tỷ giá FX).  
* \$d\_{i,t}\$  là cổ tức, lãi vay hoặc chi phí nắm giữ.  
* \$B\$  là tập hợp các mốc thời gian tái cân bằng hoặc cuộn hợp đồng.

Thuật toán tự động hạch toán chi phí tái cân bằng  \$c\_t\$ , chênh lệch mua-bán  \$\\tilde{c}\_t\$ , và khối lượng có thể giao dịch  \$v\_t\$ , cho phép mã nguồn chiến lược xử lý rổ tài sản như một sản phẩm tiền mặt phi kỳ hạn đơn lẻ.  
Đối với hợp đồng tương lai đơn lẻ, một phương pháp tương đương là xây dựng chuỗi chênh lệch tích lũy (Roll Gaps) từ khoảng hở giữa giá đóng cửa hợp đồng cũ và giá mở cửa hợp đồng mới, sau đó trừ chuỗi chênh lệch này khỏi chuỗi giá thô.

##### Lấy Mẫu Dựa Trên Sự Kiện Và Bộ Lọc CUSUM

Thay vì đưa toàn bộ các thanh biểu vào mô hình học máy, chúng ta chỉ nên lấy mẫu tại các thời điểm xuất hiện sự kiện mang tính biến động cấu trúc.  **Bộ lọc CUSUM (Cumulative Sum)**  là một phương pháp kiểm soát chất lượng giúp phát hiện sự dịch chuyển của giá trị trung bình chuỗi số so với mốc cân bằng:  
\$\$S^+*t \= \\max\\{0, S^+*{t-1} \+ y\_t \- E\_{t-1}y\_t\\}, \\quad S^+*0 \= 0\$\$   \$\$S^-t \= \\min\\{0, S^-{t-1} \+ y\_t \- E*{t-1}y\_t\\}, \\quad S^-\_0 \= 0\$\$   \$\$S\_t \= \\max\\{S^+\_t, \-S^-\_t\\}\$\$  
Một mẫu quan sát được khởi tạo khi  \$S\_t \\ge h\$  (trong đó  \$h\$  là ngưỡng lọc), sau đó  \$S\_t\$  được đặt lại về 0\. Bộ lọc CUSUM vượt trội hơn các chỉ báo như Bollinger Bands vì nó không phát tín hiệu lặp lại liên tục khi giá dao động quanh mức ngưỡng.

#### Phương Pháp Gán Nhãn Dữ Liệu Tài Chính

##### Hạn Chế Của Phương Pháp Khung Thời Gian Cố Định

Hầu hết các nghiên cứu tài chính truyền thống gán nhãn dữ liệu theo phương pháp khung thời gian cố định:  
\$\$y\_i \= \\begin{cases} \-1 & \\text{nếu } r\_{t\_{i,0}, t\_{i,0}+h} \< \-\\tau \\\\ 0 & \\text{nếu } \|r\_{t\_{i,0}, t\_{i,0}+h}\| \\le \\tau \\\\ 1 & \\text{nếu } r\_{t\_{i,0}, t\_{i,0}+h} \> \\tau \\end{cases}\$\$  
Phương pháp này mắc ba sai lầm nghiêm trọng:

1. Áp dụng một ngưỡng cố định  \$\\tau\$  bất chấp biến động thị trường thay đổi theo thời gian.  
2. Sử dụng thanh thời gian vốn chứa các đặc tính thống kê rất xấu.  
3. **Bỏ qua hoàn toàn đường đi của giá (Price Path):**  Không tính đến việc vị thế có thể đã chạm hạn mức dừng lỗ (Stop-Loss) bắt buộc của sàn giao dịch hoặc của bộ phận quản trị rủi ro trước khi kết thúc khoảng thời gian  \$h\$ .

##### Phương Pháp Ba Hàng Rào (Triple-Barrier Method)

Phương pháp Ba hàng rào gán nhãn cho một quan sát dựa trên vị trí hàng rào đầu tiên bị chạm tới trong số ba hàng rào được thiết lập:

1. **Hàng rào ngang trên:**  Mức chốt lời (Profit-Taking), được đặt động theo độ lệch chuẩn biến động giá  \$\\sigma\_{t\_{i,0}}\$ .  
2. **Hàng rào ngang dưới:**  Mức dừng lỗ (Stop-Loss), đặt động theo  \$\\sigma\_{t\_{i,0}}\$ .  
3. **Hàng rào đứng:**  Ngưỡng thời gian hết hạn vị thế (Expiration Limit), tương ứng với số lượng thanh biểu tối đa  \$h\$  (hoặc mốc  \$t\_1\$ ).

        Giá tài sản  
            ▲  
            │         Hàng rào trên: Chốt lời (Nhãn \= \+1)  
   ─────────┼───────────────────────────────────────────────  
            │            /─\\      /\\  
            │    /\\     /   \\    /  \\   \<--- Đường đi của giá  
   t\_i,0 ───┼───/  \\───/─────\\──/────\\──────────────────────  
            │  /    \\ /       \\/      \\  
            │ /      V                 \\  
   ─────────┼───────────────────────────────────────────────  
            │         Hàng rào dưới: Dừng lỗ (Nhãn \= \-1)  
            │  
            └─────────┬───────────────────┬────────────────► Thời gian  
                    t\_i,0               t\_i,1 (Thời gian hết hạn t1)  
                                          (Hàng rào đứng: Nhãn \= Lợi nhuận / 0\)

Nếu giá chạm hàng rào trên trước, nhãn gán là  \$1\$ ; chạm hàng rào dưới trước, nhãn gán là  \$-1\$ ; chạm hàng rào đứng trước, nhãn gán theo dấu của lợi nhuận thực hiện tại thời điểm đó (hoặc gán bằng  \$0\$ ).  
Trong số 8 cấu hình kết hợp hàng rào, có 3 cấu hình thực tế nhất:

* 1,1,1: Thiết lập đầy đủ chốt lời, dừng lỗ và thời gian nắm giữ tối đa.  
* 0,1,1: Giữ vị thế cho đến hết thời gian  \$h\$ , trừ khi bị cắt lỗ trước.  
* 1,1,0: Giữ vị thế cho đến khi chốt lời hoặc cắt lỗ, không giới hạn thời gian.

##### Kỹ Thuật Gán Nhãn Siêu Cấp (Meta-Labeling)

Khi đã có một mô hình sơ cấp (Primary Model) xác định hướng giao dịch (Side: Mua hoặc Bán), chúng ta cần một mô hình học máy thứ cấp để xác định quy mô cược (Size: Có nên giao dịch hay không, và giao dịch bao nhiêu). Kỹ thuật này được gọi là  **Meta-Labeling** .  
Quy trình gán nhãn siêu cấp:

1. Mô hình sơ cấp đưa ra dự báo hướng  \$x \\in \\{-1, 1\\}\$ .  
2. Thiết lập hai hàng rào chốt lời và dừng lỗ không nhất thiết phải đối xứng dựa trên hướng  \$x\$ .  
3. Nếu lợi nhuận thu được tại điểm chạm hàng rào  \$t\_1\$  cùng dấu với  \$x\$  (giao dịch có lãi), nhãn siêu cấp  \$y\_i \= 1\$  (Chấp nhận giao dịch).  
4. Nếu lợi nhuận ngược dấu hoặc hòa vốn, nhãn siêu cấp  \$y\_i \= 0\$  (Bỏ qua giao dịch).

###### *Lợi Ích Của Meta-Labeling*

* **Tối ưu hóa Điểm F1-Score:**  Cho phép xây dựng mô hình sơ cấp có độ phủ cao (Recall \- không bỏ sót cơ hội), sau đó dùng mô hình học máy thứ cấp lọc bỏ các kết quả dương tính giả để tăng độ chính xác (Precision).  
* **Bảo vệ khỏi Overfitting:**  Mô hình học máy chỉ quyết định quy mô cược, không quyết định hướng giao dịch.  
* **Tích hợp Quỹ Định lượng Kết hợp (Quantamental):**  Chuyển đổi các định kiến hoặc nhận định cảm tính của các nhà quản lý quỹ truyền thống (White-Box/Intuition) thành các đầu vào sơ cấp, sau đó phủ lớp học máy (Meta-Labeling) lên trên để loại bỏ các quyết định kém chính xác.

#### Trọng Số Mẫu và Hiện Tượng Trùng Lặp Dữ Liệu

##### Thách Thức Dữ Liệu Không IID và Độ Độc Nhất Trung Bình

Trong tài chính, hai nhãn  \$y\_i\$  và  \$y\_j\$  thường xuyên phụ thuộc vào các khoảng thời gian lợi nhuận trùng lặp  \$t\_{i,0}, t\_{i,1}\$  và  \$t\_{j,0}, t\_{j,1}\$ . Sự trùng lặp này vi phạm nghiêm trọng giả định dữ liệu độc lập và phân phối chuẩn (IID) của học máy tiêu chuẩn.  
Để đo lường mức độ trùng lặp:

1. Tính số lượng nhãn đồng thời xuất hiện tại thời điểm  \$t\$ :  \$c\_t \= \\sum\_{i=1}^I \\mathbf{1}\_{t,i}\$ .  
2. Tính độ độc nhất của nhãn  \$i\$  tại thời điểm  \$t\$ :  \$u\_{t,i} \= \\mathbf{1}\_{t,i} c\_t^{-1}\$ .  
3. Tính  **Độ độc nhất trung bình**  của nhãn  \$i\$  trong suốt vòng đời của nó:

\$\$\\bar{u}*i \= \\frac{\\sum*{t=1}^T u\_{t,i}}{\\sum\_{t=1}^T \\mathbf{1}\_{t,i}}\$\$

##### Thuật Toán Lấy Mẫu Khởi Động Tuần Tự (Sequential Bootstrap)

Khi dữ liệu có độ độc nhất trung bình thấp ( \$\\frac{1}{I} \\sum\_{i=1}^I \\bar{u}\_i \\ll 1\$ ), phương pháp rút mẫu có hoàn lại tiêu chuẩn (Standard Bootstrap) sẽ dẫn đến việc chọn lặp lại các quan sát vô cùng giống nhau. Kết quả là tất cả các cây trong thuật toán Random Forest sẽ trở thành các bản sao gần như hệt nhau và bị quá khớp.  
**Thuật toán Lấy mẫu Khởi động Tuần tự (Sequential Bootstrap)**  giải quyết triệt để rủi ro này bằng cách điều chỉnh xác suất rút mẫu ở mỗi bước:

1. Rút mẫu đầu tiên  \$i \\sim U1, I\$ . Tập các mẫu đã chọn là  \$\\phi^{(1)} \= \\{i\\}\$ .  
2. Để rút mẫu thứ hai, tính toán lại độ độc nhất tiềm năng của mỗi quan sát  \$j\$  nếu thêm nó vào tập  \$\\phi^{(1)}\$ :

\$\$u\_{t,j}^{(2)} \= \\mathbf{1}*{t,j} \\left(1 \+ \\sum*{k \\in \\phi^{(1)}} \\mathbf{1}\_{t,k}\\right)^{-1}\$\$

1. Tính độ độc nhất trung bình cập nhật  \$\\bar{u}\_j^{(2)}\$  và điều chỉnh xác suất rút mẫu:

\$\$\\delta\_j^{(2)} \= \\frac{\\bar{u}*j^{(2)}}{\\sum*{k=1}^I \\bar{u}\_k^{(2)}}\$\$

1. Lặp lại quy trình cho đến khi thu đủ  \$I\$  mẫu. Thuật toán này giảm thiểu khả năng chọn lại các mẫu trùng lặp thông tin, tạo ra tập dữ liệu huấn luyện tiệm cận phân phối IID.

##### Gán Trọng Số Mẫu Theo Lợi Nhuận Quy Đổi, Suy Giảm Theo Thời Gian và Trọng Số Lớp

Ngoài việc lấy mẫu chuẩn, các quan sát cần được gán trọng số mẫu  \$w\_i\$  phù hợp cho thuật toán học máy:

###### *1\. Trọng Số Theo Lợi Nhuận Quy Đổi*

Các quan sát mang lợi nhuận tuyệt đối lớn và có độ độc nhất cao cần được gán trọng số lớn hơn:  
\$\$\\tilde{w}*i \= \\left\| \\sum*{t=t\_{i,0}}^{t\_{i,1}} \\frac{r\_{t-1,t}}{c\_t} \\right\|, \\quad w\_i \= \\tilde{w}*i I \\left(\\sum*{j=1}^I \\tilde{w}\_j\\right)^{-1}\$\$

###### *2\. Suy Giảm Trọng Số Theo Thời Gian (Time Decay)*

Thị trường tài chính là một hệ thống thích ứng (Adaptive System). Các dữ liệu cũ giảm dần độ tương quan so với hiện tại. Trọng số mẫu được suy giảm theo hàm tuyến tính từng phần dựa trên độ độc nhất tích lũy:  
\$\$dx \= \\max\\{0, a \+ bx\\}\$\$  
Với tham số điều chỉnh  \$c \\in (-1, 1\]\$ :

* \$c \= 1\$ : Không suy giảm trọng số.  
* \$0 \< c \< 1\$ : Suy giảm tuyến tính, các mẫu cũ nhất vẫn giữ trọng số dương.  
* \$c \= 0\$ : Mẫu cũ nhất tiến dần về trọng số 0\.  
* \$c \< 0\$ : Xóa bỏ hoàn toàn phần trăm mẫu cũ nhất ( \$cT\$ ) khỏi bộ nhớ huấn luyện.

###### *3\. Trọng Số Lớp (Class Weights)*

Đối với các sự kiện hiếm gặp (như khủng hoảng thanh khoản Flash Crash), cần gán trọng số lớp nghịch đảo với tần suất xuất hiện để tránh việc mô hình coi các sự kiện quan trọng này là độ nhiễu ngoại lệ.

#### Đặc Trưng Biến Đổi Vi Phân Phân Số

##### Đánh Đổi Giữa Tính Dừng Và Trí Nhớ Dữ Liệu

Một hiện tượng phổ biến trong tài chính là sự đánh đổi giữa  **Tính dừng (Stationarity)**  và  **Trí nhớ dữ liệu (Memory)** :

* **Chuỗi giá gốc (**  **\$d=0**\$  **):**  Chứa trọn vẹn trí nhớ lịch sử dài hạn nhưng không có tính dừng (không thể đưa trực tiếp vào các mô hình thống kê/học máy).  
* **Chuỗi lợi nhuận nguyên (**  **\$d=1**\$  **):**  Đạt tính dừng nhưng đã bị loại bỏ sạch toàn bộ trí nhớ lịch sử (Memory Cut-off). Việc xóa bỏ trí nhớ khiến tỷ lệ tín hiệu trên nhiễu giảm mạnh, buộc nhà nghiên cứu phải dùng các mô hình cực kỳ phức tạp và dễ dẫn đến phát hiện giả.

##### Phương Pháp Vi Phân Phân Số (Fractional Differentiation)

Phương pháp vi phân phân số cho phép mở rộng toán tử vi phân sang các số thực non-integer  \$d \\in \\mathbb{R}\$ , khôi phục tính dừng nhưng chỉ loại bỏ lượng trí nhớ tối thiểu vừa đủ.  
Chuỗi vi phân được mở rộng theo chuỗi lũy thừa:  
\$\$(1-B)^d \= \\sum\_{k=0}^{\\infty} (-1)^k \\binom{d}{k} B^k \= 1 \- dB \+ \\frac{d(d-1)}{2\!} B^2 \- \\frac{d(d-1)(d-2)}{3\!} B^3 \+ \\dots\$\$  
Trong đó các trọng số  \$w\_k\$  được tính toán đệ quy:  
\$\$w\_0 \= 1, \\quad w\_k \= \-w\_{k-1} \\frac{d \- k \+ 1}{k}\$\$  
Để ứng dụng thực tế, chúng ta sử dụng cửa sổ độ rộng cố định (Fixed-Width Window Fracdiff) với ngưỡng bỏ qua trọng số nhỏ  \$\\tau\$ :  
Giá trị d \= 0.0  ──► Chuỗi Giá gốc: Trí nhớ tối đa (100%), Không dừng ────┐  
Giá trị d \= 0.4  ──► Vi phân phân số: ĐẠT TÍNH DỪNG \+ GIỮ TRÍ NHỚ TỐI ĐA ◄──┼─ Khuyên dùng  
Giá trị d \= 1.0  ──► Chuỗi Lợi nhuận: Đạt tính dừng, Xóa sạch trí nhớ (0%) ─┘

Bằng cách tìm giá trị  \$d^\*\$  nhỏ nhất sao cho chuỗi kết quả vượt qua kiểm định tính dừng ADF (Augmented Dickey-Fuller), mô hình học máy giữ lại được khả năng dự báo dài hạn cao nhất từ trí nhớ của chuỗi thời gian.

#### Nhận Thức Cốt Lõi và Trích Dẫn Nổi Bật

Sự kết hợp giữa lý thuyết toán học nghiêm ngặt và kinh nghiệm thực chiến tài chính định lượng mang lại những nhận thức mang tính bước ngoặt đối với cộng đồng nghiên cứu:

1. **Sự thất bại của các kỹ thuật thống kê cổ điển:**  Việc áp dụng các kỹ thuật học máy tiêu chuẩn một cách ngây thơ vào tài chính không những vô dụng mà còn gây rủi ro thua lỗ lớn. Tiến sĩ David H. Bailey nhận định rằng tác giả Marcos López de Prado đã tung một "đòn chặt karate hướng thẳng vào các kỹ thuật ngây thơ và thường bị quá khớp thống kê" đang tràn lan trên thị trường, đồng thời chỉ ra rằng các phương pháp cũ đã "vô dụng trong tài chính công nghệ cao ngày nay".  
2. **Bản chất đặc thù của dữ liệu tài chính:**  Tài chính cung cấp cấu trúc phi tuyến tính khổng lồ nhưng đi kèm với lượng nhiễu lớn và tác động tâm lý con người. Giáo sư Peter Carr đánh giá tài chính sở hữu "bất tuyến tính và tập dữ liệu lớn" nhưng đồng thời chứa đựng "dữ liệu nhiễu và yếu tố con người" nằm ngoài phạm vi xử lý của các công cụ ML tiêu chuẩn. Do đó, tài chính cần được đối xử như một "đối tượng riêng biệt" đòi hỏi giải pháp chuyên biệt.  
3. **Làn sóng công nghệ thứ hai:**  Tối ưu hóa Markowitz là làn sóng định lượng thứ nhất, và học máy chính là làn sóng thứ hai. Giáo sư Campbell Harvey nhấn mạnh học máy là "làn sóng thứ hai" sẽ chạm đến mọi khía cạnh của ngành tài chính, và cuốn sách của López de Prado là cẩm nang bắt buộc để các nhà nghiên cứu "vượt lên trước công nghệ thay vì bị nó thay thế".  
4. **Bản chất của mô phỏng quá khứ (Backtesting):**  Kết quả mô phỏng quá khứ không phải là công cụ để tìm kiếm chiến lược mà chỉ là bài kiểm tra bác bỏ giả thuyết. Marcos López de Prado khẳng định mô phỏng lịch sử "chỉ là một trong các kết quả có thể xảy ra" của một quá trình ngẫu nhiên; ông nhấn mạnh thêm rằng việc cố tình quá khớp dữ liệu (Overfitting) trong mô phỏng chính là một dạng "gian lận khoa học".  
5. **Tầm quan trọng của tư duy toán học thực nghiệm:**  Mọi kiến thức tài chính không được định lượng hóa đều mơ hồ. Đúng như câu ngạn ngữ cổ điển của John Arbuthnot (1692) được trích dẫn ở đầu công trình: những tri thức không thể quy về lập luận toán học đều "rất nhỏ bé và hỗn loạn", và thật là vô lý nếu "dùng thứ ánh sáng lập lòe khác khi đã có sẵn ngọn nến toán học bên cạnh".

