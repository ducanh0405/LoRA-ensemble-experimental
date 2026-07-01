# LoRA-Ensemble (Experimental)

Repository lưu trữ các mã nguồn thực nghiệm và tài liệu về **LoRA-Ensemble**—phương pháp ước lượng độ bất định (uncertainty estimation) hiệu quả cho các mạng Self-Attention.

Dựa trên paper: *LoRA-Ensemble: Efficient Uncertainty Modelling for Self-Attention Networks* (TMLR 2026).

---

## 📂 Cấu trúc Repository

* 📄 **[LoRA ensemble.pdf](file:///e:/NCKH/LoRA%20ensemble%20%28%20experimental%20%29/LoRA%20ensemble.pdf)**: File PDF bài báo nghiên cứu gốc.
* 📁 **[LoRA-Ensemble/](file:///e:/NCKH/LoRA%20ensemble%20%28%20experimental%20%29/LoRA-Ensemble)**: Thư mục chứa mã nguồn gốc của tác giả (ETH Zürich). Xem chi tiết cấu hình và cài đặt local tại [LoRA-Ensemble/README.md](file:///e:/NCKH/LoRA%20ensemble%20%28%20experimental%20%29/LoRA-Ensemble/README.md).
* 📁 **[kaggle_experiment/](file:///e:/NCKH/LoRA%20ensemble%20%28%20experimental%20%29/kaggle_experiment)**: Thực nghiệm chạy trên nền tảng Kaggle (hỗ trợ GPU T4 x2 song song).
  * [README.md](file:///e:/NCKH/LoRA%20ensemble%20%28%20experimental%20%29/kaggle_experiment/README.md): Hướng dẫn chi tiết cách upload và cấu hình trên Kaggle.
  * [lora_ensemble_cifar100_experiment.ipynb](file:///e:/NCKH/LoRA%20ensemble%20%28%20experimental%20%29/kaggle_experiment/lora_ensemble_cifar100_experiment.ipynb): Notebook dùng để chạy trực tiếp trên Kaggle.
* 🛠️ **[build_notebook.py](file:///e:/NCKH/LoRA%20ensemble%20%28%20experimental%20%29/build_notebook.py)**: Script Python dùng để build tự động file Jupyter Notebook `.ipynb` ở thư mục `kaggle_experiment/` từ các phần code đơn lẻ.

---

## 🚀 Hướng dẫn nhanh

### 1. Chạy trên Kaggle (Khuyên dùng cho thực nghiệm nhanh)
1. Copy file [lora_ensemble_cifar100_experiment.ipynb](file:///e:/NCKH/LoRA%20ensemble%20%28%20experimental%20%29/kaggle_experiment/lora_ensemble_cifar100_experiment.ipynb) và upload lên Kaggle Notebook.
2. Chọn Accelerator là **GPU T4 x2**, bật **Internet: On**.
3. Ấn **Run All** (thời gian chạy khoảng 3-5 giờ).
4. Xem hướng dẫn chi tiết tại [kaggle_experiment/README.md](file:///e:/NCKH/LoRA%20ensemble%20%28%20experimental%20%29/kaggle_experiment/README.md).

### 2. Tự build lại Notebook
Nếu bạn thay đổi logic code ở các file nguồn và muốn cập nhật lại notebook:
```bash
python build_notebook.py
```

---

## 📚 Tài liệu tham khảo

* **ArXiv**: [https://arxiv.org/abs/2405.14438](https://arxiv.org/abs/2405.14438)
* **Original Repo**: [prs-eth/LoRA-Ensemble](https://github.com/prs-eth/LoRA-Ensemble)
