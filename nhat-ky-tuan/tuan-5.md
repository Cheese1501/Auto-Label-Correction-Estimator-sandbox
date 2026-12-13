Nhật ký tuần 5

Lead tuần này: @Đặng Trung Hiếu
Dữ liệu / task CVAT: Gần 80.000 ảnh BDD100K, trong đó 10.000 ảnh được sử dụng để đánh giá cuối. Công sức chỉnh sửa được tính mô phỏng dựa trên nhãn chuẩn.

Thành viên và phân công

Thành viên	Vị trí	Phân công tuần này
Đặng Trung Hiếu	Lead	Tích hợp hệ thống, xây dựng bộ ra quyết định, đánh giá kết quả và triển khai Google Cloud
Dương Quốc Huy	Dữ liệu	Chuẩn bị dữ liệu, chia tập và xây dựng chi phí chỉnh sửa mô phỏng
Hoàng Kim Chi	Gán nhãn CVAT	Hoàn thiện dashboard và tích hợp CVAT
Nguyễn Đức Anh	Mô hình ngôn ngữ - thị giác	Thử nghiệm mô hình lớn, huấn luyện YOLO26s và tạo nhãn tự động
Lê Quang Khải	Mô hình chính	Xây dựng mô hình ước lượng lỗi cấp đối tượng, cấp vùng và công sức chỉnh sửa

Công việc

#	Nội dung công việc	Người làm	Người review	Hoàn thành
1	Chuẩn bị dữ liệu và chia tập	Huy	Hiếu	✅ Xong
2	Thử nghiệm và lựa chọn mô hình phù hợp	Đức Anh, Khải	Hiếu	✅ Xong
3	Huấn luyện YOLO26s và tạo pre-label	Đức Anh	Huy	✅ Xong
4	Xác định lỗi và tính chi phí chỉnh sửa mô phỏng	Huy	Hiếu	✅ Xong
5	Xây dựng mô hình ước lượng lỗi cấp đối tượng và cấp vùng	Khải	Hiếu	✅ Xong
6	Hoàn thiện ước lượng công sức và bộ ra quyết định	Hiếu, Khải	Huy	✅ Xong
7	Đánh giá trên 10.000 ảnh	Hiếu	Khải	✅ Xong
8	Hoàn thiện API và tích hợp hệ thống	Hiếu	Đức Anh	✅ Xong
9	Hoàn thiện dashboard và tích hợp CVAT	Chi	Hiếu	✅ Xong
10	Kiểm thử và triển khai Google Cloud	Hiếu	Cả nhóm	✅ Xong
11	Hoàn thiện báo cáo và slide thuyết trình	Cả nhóm	Hiếu	✅ Xong

Mức hoàn thành: 100%

Đã làm

* Hoàn thành huấn luyện YOLO26s và tạo nhãn tự động.
* Hoàn thành mô hình ước lượng lỗi cấp đối tượng, vùng nghi thiếu và công sức chỉnh sửa nhãn.
* Hoàn thành bộ ra quyết định với ba phương án: kiểm tra nhanh, chỉnh sửa và gán nhãn từ đầu.
* Đánh giá trên 10.000 ảnh, đạt cả ba mục tiêu chất lượng 10%, 5% và 2%, giảm 7,3–17,1% công sức mô phỏng so với chiến lược xử lý cố định.
* Hoàn thành API, dashboard, tích hợp CVAT và kiểm thử hệ thống.
* Triển khai thành công ALCE lên Google Cloud.
* Hoàn thành báo cáo và slide thuyết trình.

Đang làm

* Không còn công việc tồn đọng.

Vướng mắc

* Không có.

Tổng kết

Nhóm đã hoàn thành 100% nội dung đề tài ALCE, từ nghiên cứu, huấn luyện mô hình, đánh giá thực nghiệm đến phát triển và triển khai sản phẩm. Hệ thống đã sẵn sàng phục vụ demo và bảo vệ đề tài.

Link sản phẩm: https://alce.34.21.145.113.sslip.io
