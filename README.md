# 🎓 Ứng Dụng Dự Đoán Điểm Số Học Sinh (KPDL_DuDoanDiemSo)

Ứng dụng web dự đoán điểm thi cuối kỳ (`exam_score`) của sinh viên dựa trên thói quen học tập, lối sống và các yếu tố cá nhân, sử dụng 3 mô hình Machine Learning: **Linear Regression**, **Random Forest**, và **XGBoost**. Giao diện web xây dựng bằng Flask, cho phép người dùng nhập thông tin và nhận dự đoán trực tiếp kèm gợi ý cải thiện.

## 📌 Tính năng chính

- **Dự đoán điểm thi** theo thời gian thực từ 28 đặc trưng đầu vào (giờ học, chuyên cần, giấc ngủ, GPA trước đó, mức độ căng thẳng, hỗ trợ gia đình...), trả về kết quả từ cả 3 mô hình để so sánh
- **Phân tích dữ liệu (EDA)**: trực quan hóa phân phối điểm, tương quan giữa các đặc trưng và điểm số
- **So sánh hiệu năng mô hình**: hiển thị R², RMSE, MAE của từng mô hình trên tập test
- **Gợi ý cải thiện**: hệ thống đề xuất hành động cụ thể (tăng giờ học, cải thiện giấc ngủ...) dựa trên hồ sơ đầu vào của người dùng, và mô phỏng điểm số nếu cải thiện các thói quen đó

## 📊 Dữ liệu

- Bộ dữ liệu `enhanced_student_habits_performance_dataset.csv`: **80,000 dòng, 31 cột**, gồm thông tin nhân khẩu học, thói quen học tập/sinh hoạt, hỗ trợ gia đình và điểm thi cuối kỳ.

## 🧪 Pipeline xử lý & huấn luyện mô hình

Toàn bộ pipeline được xây dựng và thử nghiệm trong `notebook/KPDL.ipynb`, gồm các bước:

1. **EDA**: phân phối điểm thi, scatter plot giữa điểm và giờ học/chuyên cần/GPA, box plot theo nhóm ngành/giới tính, ma trận tương quan, thống kê mô tả.
2. **Tiền xử lý dữ liệu**
   - Loại bỏ cột `student_id`
   - Xử lý ngoại lệ bằng **Capping** (giới hạn giá trị trong khoảng phân vị 1% – 99%) cho toàn bộ biến số
   - **Label Encoding** cho các biến nhị phân (Yes/No): `part_time_job`, `extracurricular_participation`, `dropout_risk`, `access_to_tutoring`
   - **Ordinal Encoding** cho các biến có thứ bậc: `diet_quality`, `internet_quality`, `family_income_range`, `parental_education_level`
   - **One-Hot Encoding** cho biến danh mục: `gender`, `major`, `study_environment`, `learning_style`
   - Chia tập **Train 70% – Validation 15% – Test 15%**
   - Chuẩn hóa dữ liệu bằng **StandardScaler** (fit trên tập Train)
3. **Huấn luyện & đánh giá 3 mô hình hồi quy**: Linear Regression, Random Forest (100 cây), XGBoost (100 estimators, learning rate 0.1)
4. **Lưu mô hình**: 3 model + 1 scaler được lưu dưới dạng `.pkl` bằng `joblib`

### Kết quả trên tập Test

| Mô hình | R² | RMSE | MAE |
|---|---|---|---|
| **XGBoost** | 0.873 | 4.17 | 3.23 |
| Linear Regression | 0.872 | 4.20 | 3.20 |
| Random Forest | 0.871 | 4.21 | 3.30 |

Cả 3 mô hình đều đạt tiêu chí thành công đề ra (R² ≥ 0.75, RMSE ≤ 5), với hiệu năng khá tương đồng nhau.

## 🧱 Kiến trúc & công nghệ

| Thành phần | Công nghệ |
|---|---|
| Ngôn ngữ | Python |
| Xử lý dữ liệu | Pandas, NumPy |
| Machine Learning | scikit-learn (LinearRegression, RandomForestRegressor, StandardScaler), XGBoost |
| Trực quan hóa | Matplotlib, Seaborn |
| Web framework | Flask |
| Lưu mô hình | joblib |

## 📂 Cấu trúc thư mục

```
Nhom6_KPDL_GUI/KPDL_GUI/
├── app.py                          # Flask app: load model, xử lý form, dự đoán, gợi ý
├── train_and_save_models.py        # Script tái tạo pipeline tiền xử lý + huấn luyện từ notebook, lưu 4 artifact vào models/
├── notebook/
│   └── KPDL.ipynb                  # Notebook đầy đủ: EDA, tiền xử lý, huấn luyện, đánh giá
├── data/
│   └── enhanced_student_habits_performance_dataset.csv
├── models/                         # ⚠️ Không đưa lên Git do dung lượng lớn — xem hướng dẫn tạo lại bên dưới
│   ├── linear_regression_model.pkl
│   ├── random_forest_model.pkl
│   ├── xgboost_model.pkl
│   └── standard_scaler.pkl
├── templates/                      # Giao diện: home, predict, analysis, models
├── static/                         # CSS/JS
└── requirements.txt
```

> **Lưu ý:** thư mục `models/` chứa các file `.pkl` không được đưa lên GitHub (file `random_forest_model.pkl` gốc ~300MB, vượt giới hạn của Git thông thường). Làm theo hướng dẫn bên dưới để tạo lại các file này trước khi chạy ứng dụng.

## ⚙️ Cài đặt & chạy thử

### Yêu cầu
- Python 3.9+

### Các bước

```bash
# 1. Clone repo
git clone https://github.com/mrc4789/KPDL_DuDoanDiemSo.git
cd KPDL_DuDoanDiemSo/Nhom6_KPDL_GUI/KPDL_GUI

# 2. Cài thư viện
pip install -r requirements.txt

# 3. Tạo lại các file model (bắt buộc, vì models/ không có sẵn trong repo)
python train_and_save_models.py

# 4. Chạy ứng dụng
python app.py
```

Ứng dụng chạy tại `http://localhost:5000`.

`train_and_save_models.py` sẽ đọc dữ liệu từ `data/`, chạy lại đúng pipeline tiền xử lý và huấn luyện như trong `notebook/KPDL.ipynb`, sau đó lưu 4 file `linear_regression_model.pkl`, `random_forest_model.pkl`, `xgboost_model.pkl`, `standard_scaler.pkl` vào thư mục `models/` — đúng tên file mà `app.py` cần để load.
