# Báo cáo Day 18 — Domain gap và augmentation

Mã số: 2A202603268

Người thực hiện: Vũ Hoàng Nam

Link fork GitHub: https://github.com/hoangnam312/K5-L2L3-Lab-Day18-2A202603268-VuHoangNam-DomainGap-Augmentation

Nơi train và thiết bị: Google Colab

## 1. Dữ liệu và rà nhãn

Tôi dùng YOLO26n để phát hiện hai lớp car và person. Dữ liệu gồm 30 ảnh thật để train, 24 ảnh thật để so cấu hình, 448 ảnh synthetic CARLA để lấy mẫu train và 24 ảnh synthetic để đo domain gap. Tôi giữ riêng test_real, không dùng ảnh trong tập này để train hoặc làm nguồn augmentation.

Tôi rà hai bộ nhãn gán sẵn và lưu ở results/test_labels.xml, results/train_labels.xml. Kết quả của lệnh labels:

| Tập ảnh | Giữ nguyên | Chỉnh | Thêm | Xóa | Box car sau rà | Box person sau rà |
|---|---:|---:|---:|---:|---:|---:|
| 24 ảnh test_real | 134 | 0 | 3 | 9 | 110 | 27 |
| 30 ảnh real_train | 147 | 1 | 2 | 29 | 138 | 12 |

Một lỗi rõ trong nhãn train là các box car rộng ở mép dưới, phủ lên nắp ca-pô của xe gắn camera. Ví dụ, ở r047.jpg, tôi xóa hai box tại vùng này và giữ các xe nhìn thấy trên đường. Nếu giữ nhãn thừa, model có thể học cách dự đoán những box lớn ở mép ảnh thay vì các xe cần phát hiện.

Ở r058.jpg, tôi bổ sung hai người phía bên phải và sửa một box person bằng cách đưa cạnh trên từ y=144 lên y=130 để bao được phần thân nhìn thấy. Trường hợp khó là người nhỏ nằm sát nhau, màu tối gần với bóng cây. Tôi dựa vào phần cơ thể nhìn thấy để tách box. Ở tập test, r011.jpg cũng được bổ sung một người nhỏ mà nhãn ban đầu bỏ sót.

Sau rà nhãn, tập train chỉ có 12 box người so với 138 box xe. Sự mất cân đối này là một hạn chế khi học lớp person. Tôi không coi đó là nguyên nhân duy nhất của AP50 thấp vì kích thước và mức che khuất cũng ảnh hưởng. Ảnh soát nhãn: [test_labels.jpg](results/test_labels.jpg), [train_labels.jpg](results/train_labels.jpg).

## 2. Baseline và domain gap

Tôi chạy hai baseline với seed 0, iterations 400, imgsz 480, freeze 10 và không bật augmentation. real_only dùng 30 ảnh thật; synth_only dùng 448 ảnh synthetic. Cả hai dùng cùng bộ nhãn thật đã chốt.

Domain gap (điểm AP50): 66.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 50.0 | 61.8 | 38.3 | 91.4 |
| synth_only | 29.2 | 37.7 | 20.8 | 95.5 |

Domain gap của synth_only là 95.5 − 29.2 = 66.3 điểm AP50. Model đạt kết quả cao trên ảnh mô phỏng nhưng giảm mạnh khi chuyển sang ảnh thật. Chỉ dùng synthetic cũng thấp hơn real_only 20.8 điểm trên ảnh thật. Trong bài này, lượng synthetic lớn chưa thay thế được dữ liệu thật.

Trong [synth_only_misses.jpg](results/synth_only_misses.jpg), r028.jpg có nhiều box đỏ: model bỏ sót xe và người ở cảnh nhiều bóng cây. Xe gần phía phải cũng bị bỏ sót, nên lỗi không chỉ nằm ở vật thể nhỏ. Ảnh thật có vùng sáng tối mạnh, vật bị che một phần và nền nhiều chi tiết. Các ảnh CARLA trong batch có hình dáng người, texture xe và ánh sáng khác ảnh thật. Đây là những khác biệt có thể góp phần tạo domain gap; tôi chưa có thí nghiệm riêng để tách tác động của từng khác biệt.

## 3. Quá trình thử nghiệm

Tôi giữ seed 0, iterations 400, imgsz 480, freeze 10 cho cả bốn lượt. Không lượt nào tạo ảnh offline. Tôi không dùng danh sách loại ảnh hoặc lọc riêng đêm, mưa, sương; script lấy mẫu từ 448 ảnh theo seed. Phần chọn dữ liệu mới so hai lượng synthetic, chưa đánh giá riêng lợi ích của lọc chất lượng ảnh.

| Lượt | Giả thuyết và thay đổi | AP50 thật | Nhận xét và quyết định tiếp theo |
|---|---|---:|---|
| thu1 | Thêm 200 synthetic vào 30 ảnh thật có thể bổ sung cảnh và vật thể còn thiếu. Chưa bật augmentation. | 51.6 | Tăng 1.6 điểm so với real_only. Car tăng 7.1 điểm nhưng person giảm 4.1 điểm. Tôi giảm lượng synthetic ở lượt tiếp theo để kiểm tra tác động. |
| thu2 | Giảm synthetic từ 200 xuống 100, giữ thông số khác. | 47.2 | Giảm 4.4 điểm so với thu1 và thấp hơn baseline 2.8 điểm. Tôi giữ tập 100 ảnh để thử riêng tác động của lật ngang. |
| thu3 | Thêm augment.fliplr = 0.5 vào cấu hình thu2 để tăng đa dạng hướng trái/phải. | 48.6 | Tăng 1.4 điểm so với thu2. Person tăng 3.8 điểm, car giảm 0.9 điểm. Tổng AP50 chưa vượt real_only nên tôi thử thêm mosaic. |
| thu4 | Giữ 100 synthetic và fliplr = 0.5, thêm mosaic = 0.5 để thay đổi bố cục và kích thước vật thể. | 56.2 | Cao nhất trong các lượt đã lưu. Tuy nhiên thu4 chạy CPU còn thu3 chạy GPU, nên thay đổi không chỉ có mosaic. Tôi chọn theo kết quả quan sát được và giữ giới hạn này trong kết luận. |

Tôi xem [thu3_batch.jpg](results/thu3_batch.jpg): người và xe vẫn nhận ra được, box bám theo vật thể sau lật. Trong [thu4_batch.jpg](results/thu4_batch.jpg), ô mang tên train-s-01-0056.jpg có cảnh synthetic phía trên và cảnh đường thật phía dưới, cho thấy ảnh đã được ghép mosaic. Các box nằm trên vật thể tương ứng, nhưng có vật bị cắt tại biên ảnh. Vì vậy, tôi chưa tăng cường độ ghép thêm: cần tránh tạo quá nhiều vật chỉ còn một phần rất nhỏ.

Ảnh minh chứng các lượt còn lại là [thu1_batch.jpg](results/thu1_batch.jpg) và [thu2_batch.jpg](results/thu2_batch.jpg). Không có file *_augmented.jpg vì không dùng offline.copies; các phép biến đổi ở thu3 và thu4 chạy lúc train.

Lượt lật ngang ban đầu được chạy dưới tên thu2. Tôi khôi phục lượt không augmentation từ ZIP cũ và đổi đồng bộ tên lượt lật ngang thành thu3 trong config, kết quả và dataset. Predictions giữ nguyên, AP50 vẫn là 48.6. Bộ kết quả cuối giữ baseline GPU ban đầu, không lấy hai baseline CPU xuất kèm ZIP thu4. Tôi không sửa scripts/augment.py hoặc quy trình train của lab.

## 4. Kết quả và kết luận

Bảng dưới lấy từ lệnh compare sau khi tổng hợp đủ sáu lượt. Cột Thật+Synth+Aug ghi số ảnh thật, synthetic và bản sao offline; augmentation lúc train không được tính thành ảnh mới ở cột này.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 50.0 | 61.8 | 38.3 | 53.3 | 71.6 | 91.4 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 29.2 | 37.7 | 20.8 | 24.1 | 78.6 | 95.5 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 56.2 | 65.4 | 47.1 | 55.5 | 75.2 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.6 | 68.9 | 34.2 | 50.4 | 82.1 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 48.6 | 63.8 | 33.5 | 54.7 | 75.0 | 99.7 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 47.2 | 64.7 | 29.7 | 49.6 | 74.7 | 100.0 |

Tôi chọn cấu hình **thu4** trong [experiments/thu4.json](experiments/thu4.json): 30 ảnh thật + 100 ảnh synthetic, fliplr 0.5 và mosaic 0.5. AP50 ảnh thật đạt **56.2**, tăng **6.2 điểm** so với real_only. Car tăng 3.6 điểm và person tăng 8.8 điểm. Recall tăng từ 53.3 lên 55.5, precision tăng từ 71.6 lên 75.2. Đây là cấu hình tốt nhất trên tập so sánh hiện có, dù model vẫn bỏ sót nhiều vật thể.

Kết quả cho thấy AP50 synthetic cao chưa bảo đảm AP50 thật cao: thu2 đạt 100.0 trên synthetic nhưng chỉ đạt 47.2 trên ảnh thật. Thêm dữ liệu cũng không làm hai lớp tốt lên đồng thời, như car tăng còn person giảm ở thu1. Vì vậy, tôi chọn theo số liệu từng lớp và kết quả trên ảnh thật, không chỉ theo số ảnh train.

Kết luận có ba giới hạn. Tôi chọn cấu hình trên cùng 24 ảnh thật qua nhiều lượt, nên kết quả có thể thiên về tập này và chưa đại diện cho ảnh mới. Mỗi cấu hình mới chạy một seed, nên chênh lệch nhỏ chưa cho thấy mức cải thiện ổn định. Thu4 chạy CPU còn các lượt đối chiếu chạy GPU; mức tăng 7.6 điểm so với thu3 không thể quy riêng cho mosaic. Bước kiểm chứng tiếp theo là chạy thu3 và thu4 trên cùng thiết bị với nhiều seed, rồi đánh giá cấu hình đã chọn trên tập ảnh riêng. Bài này chưa có kết quả các kiểm chứng đó.
