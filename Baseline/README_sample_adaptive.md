# E2 và E4 trên STL-10

Hai lượt train cập nhật 5.130 tham số của FC cuối trên ResNet-18 ImageNet. Backbone ở chế độ eval. E1 dùng checkpoint Uniform seed 42 và kết quả đánh giá đã lưu. [Baseline Uniform](base_line.ipynb)

## Chạy và chạy tiếp

Chạy từ thư mục gốc dự án. Chương trình dùng STL-10 và STL-10-C đã lưu trong data.

    python -B Baseline/sample_adaptive_corruption.py

Để chạy tiếp lượt đã tạo, dùng lại mã lượt chạy được in ở đầu chương trình.

    python -B Baseline/sample_adaptive_corruption.py --run-id run-20261208-233527

Checkpoint mới nhất lưu optimizer, scheduler, lịch sử loss, flags, chỉ số ảnh gốc và trạng thái RNG. Khi chạy tiếp, chương trình khôi phục các trạng thái này rồi xử lý epoch và nhóm STL-10-C còn thiếu.

## Cách lấy mẫu

Tập train có 4.000 ảnh và mỗi epoch có 63 bước SGD. E1 đặt xác suất gây nhiễu 0,5 riêng trên từng ảnh, nên số ảnh nhiễu thực tế thay đổi theo epoch. E2 và E4 dùng cùng seed, thứ tự ảnh và chuỗi quyết định sạch hoặc nhiễu. Chương trình đối chiếu toàn bộ quyết định của từng epoch với chuỗi tái lập từ E1.

Trong 5 epoch đầu, ảnh được chọn gây nhiễu dùng A1 của baseline. Từ epoch 6, E2 dùng A2 trên toàn bộ ảnh được chọn. E4 dùng A2 nếu ảnh có historical loss hợp lệ và không vượt ngưỡng Otsu của epoch trước. Các ảnh nhiễu còn lại dùng A1.

A2 chọn hai loại khác nhau ở cùng một severity. Mỗi phép tạo một phiên bản toàn ảnh từ cùng ảnh gốc đã flip. Hai nửa trái–phải hoặc trên–dưới được ghép thành một ảnh 96 × 96 trước ToTensor và Normalize.

Historical loss dùng cross-entropy từng ảnh nhiễu. Nếu một ảnh xuất hiện nhiều lần trong epoch, chương trình lấy trung bình trước khi cập nhật EMA với beta 0,8. Khi có dưới hai loss hợp lệ hoặc mọi loss hợp lệ bằng nhau, tất cả flags đều tắt. Cơ chế chọn mẫu bằng historical loss và Otsu lấy cảm hứng từ SAA và được áp dụng ở đây cho phân loại có giám sát. [Bài báo SAA, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Gui_Enhancing_Sample_Utilization_through_Sample_Adaptive_Augmentation_in_Semi-Supervised_Learning_ICCV_2023_paper.pdf)

## Kết quả

Mỗi lượt có thư mục riêng dưới Baseline/project/sample_adaptive_corruption. Từng nhánh lưu config, checkpoint tốt nhất theo accuracy validation sạch, lịch sử epoch, tần suất nhiễu và kết quả trên 75 nhóm STL-10-C. Một ảnh A2 được tính là một training sample và hai lượt áp dụng nhiễu trong nhật ký tần suất.

Bảng comparison.csv ghép E1, E2 và E4. Hai bảng comparison_by_corruption.csv và comparison_by_severity.csv ghi accuracy, macro-F1 và chênh lệch tính bằng điểm phần trăm so với E1. Cột epoch_seconds_total cộng thời gian các epoch và tách khỏi phần đánh giá test. Thời gian E1 lấy từ nhật ký Uniform đã lưu trong notebook.

## Lượt mở layer4

Chế độ này chạy lại E1, E2 và E4 với cùng tập dữ liệu, seed và lịch SGD/Cosine. Toàn bộ tham số layer4 và FC được cập nhật với learning rate đầu 0,001. BatchNorm chạy ở chế độ eval để cố định các bộ đệm thống kê. Các tham số affine của BatchNorm trong layer4 nằm trong 8.398.858 tham số được học.

    python -B Baseline/sample_adaptive_corruption.py --train-layer4

Để tiếp tục lượt chạy này từ checkpoint mới nhất, giữ cùng mã lượt chạy.

    python -B Baseline/sample_adaptive_corruption.py --train-layer4 --run-id run-20261209-000420

Kết quả của chế độ mở layer4 nằm trong Baseline/project/sample_adaptive_layer4. Bảng tổng hợp và các bảng theo loại nhiễu, severity có thêm chênh lệch so với đúng phương pháp ở lượt FC-only đã lưu.
