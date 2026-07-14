&#x20;2 paper chính :

Deep ensembles loss landscape perspective

trình bày về nội dung lý thuyết làm nền tang và nêu lên vấn đề đối với Deep ensemble và sau đó đề xuất giải pháp là LoRA ensemble



DE bất khả thi về mặt lý thuyết đối với domain y tế



LoRA-Ensemble : trình bày lý thuyết

kĩ thuật kế thừa hoàn hảo các đặc tính toán học và lý thuyết từ DE , đảm bảo hoạt động đối với transfer learning



về cơ chế hoạt động của LoRA-Ensemble : ...



khái niệm "Intruder Dimensions" của Paper 2 để chứng minh nó tạo ra các hướng đi trực giao, mô phỏng chính xác hành vi "hội tụ về đa cực" đã được mô tả ở Paper 1.

so sánh metric f1 , acc, (ECE, Pairwise Disagreement) của LoRA-Ensemble đối với DE

trên các tập dữ lieu :



Ở phần LoRA-Ensemble Với số lượng tham số chỉ bằng 1/100, LoRA-Ensemble vẫn tái tạo lại được độ bất đồng tiệm cận mức 4% của Deep Ensembles nhờ việc khai thác Intruder Dimensions, đồng thời giữ ECE ở mức SOTA."





tập trung vào thực nghiệm trên ChestMNIST \& HAM10000 (imbalanced, yêu cầu tính an toàn cao, buộc phải dùng pre-trained weights)

làm nổi bật lên LoRA



Chất lượng dự đoán (Predictive Performance):



F1-Macro với recall và precision / AUROC / AUPRC: Cực kỳ quan trọng vì ChestMNIST và HAM10000 là dữ liệu mất cân bằng (imbalanced).



Chất lượng hiệu chuẩn (Calibration Metrics):

Expected Calibration Error (ECE): Đo lường mức độ chênh lệch giữa độ tự tin (confidence) và độ chính xác thực tế (accuracy). Mô hình tốt phải có ECE -> 0.

Negative Log-Likelihood (NLL): Đánh giá chất lượng của phân phối xác suất dự đoán.

Độ đa dạng (Diversity Metrics):

Pairwise Disagreement: Tỷ lệ % các dự đoán khác nhau giữa N thành viên trên cùng 1 tập test.

Phân tích không gian tham số (Parameter Space): Cosine Similarity của trọng số LoRA



**xem lý thuyết học và làm slide để thuyết trình**



**công việc hiện tại : uu tiên thực hiện 2 thực nghiệm trên dữ lieu HAM10000**

**và ChestMNist**



**HAM10000 tái lập thực nghiệm dựa trên code của tác giả**

**ChestMNist nghiên cứu xử lý và đánh giá từ đó thực nghiệm so sánh 2 phương pháp**

