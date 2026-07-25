from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "enhanced_student_habits_performance_dataset.csv"
MODEL_DIR = BASE_DIR / "models"

app = Flask(__name__)

MODEL_FILES = {
    "XGBoost": "xgboost_model.pkl",
    "Random Forest": "random_forest_model.pkl",
    "Linear Regression": "linear_regression_model.pkl",
}

MODEL_METRICS = [
    {"name": "XGBoost", "r2": 0.8736, "rmse": 4.1657, "mae": 3.2292},
    {"name": "Linear Regression", "r2": 0.8715, "rmse": 4.1995, "mae": 3.1968},
    {"name": "Random Forest", "r2": 0.8712, "rmse": 4.2057, "mae": 3.2967},
]

BINARY_COLUMNS = {
    "part_time_job",
    "extracurricular_participation",
    "dropout_risk",
    "access_to_tutoring",
}

ORDINAL_MAPPINGS = {
    "diet_quality": {"Poor": 0, "Fair": 1, "Good": 2},
    "internet_quality": {"Low": 0, "Medium": 1, "High": 2},
    "family_income_range": {"Low": 0, "Medium": 1, "High": 2},
    "parental_education_level": {
        "High School": 0,
        "Some College": 1,
        "Bachelor": 2,
        "Master": 3,
        "PhD": 4,
    },
}

DEFAULTS = {
    "age": 20,
    "gender": "Female",
    "major": "Computer Science",
    "study_hours_per_day": 4.0,
    "social_media_hours": 2.0,
    "netflix_hours": 1.0,
    "part_time_job": "No",
    "attendance_percentage": 90.0,
    "sleep_hours": 7.5,
    "diet_quality": "Good",
    "exercise_frequency": 4,
    "parental_education_level": "Bachelor",
    "internet_quality": "High",
    "mental_health_rating": 8.0,
    "extracurricular_participation": "Yes",
    "previous_gpa": 3.3,
    "semester": 4,
    "stress_level": 5.0,
    "dropout_risk": "No",
    "social_activity": 4,
    "screen_time": 6.0,
    "study_environment": "Library",
    "access_to_tutoring": "Yes",
    "family_income_range": "Medium",
    "parental_support_level": 8,
    "motivation_level": 8,
    "exam_anxiety_score": 5,
    "learning_style": "Visual",
    "time_management_score": 8.0,
}

NUMERIC_FIELDS = {
    key for key, value in DEFAULTS.items() if isinstance(value, (int, float))
}

OPTIONS = {
    "gender": [("Female", "Nữ"), ("Male", "Nam"), ("Other", "Khác")],
    "major": [
        ("Computer Science", "Khoa học máy tính"),
        ("Engineering", "Kỹ thuật"),
        ("Business", "Kinh doanh"),
        ("Biology", "Sinh học"),
        ("Psychology", "Tâm lý học"),
        ("Arts", "Nghệ thuật"),
    ],
    "yes_no": [("No", "Không"), ("Yes", "Có")],
    "diet_quality": [("Poor", "Chưa tốt"), ("Fair", "Khá"), ("Good", "Tốt")],
    "internet_quality": [("Low", "Thấp"), ("Medium", "Trung bình"), ("High", "Cao")],
    "parental_education_level": [
        ("High School", "THPT"),
        ("Some College", "Cao đẳng/Đại học chưa hoàn thành"),
        ("Bachelor", "Cử nhân"),
        ("Master", "Thạc sĩ"),
        ("PhD", "Tiến sĩ"),
    ],
    "study_environment": [
        ("Quiet Room", "Phòng yên tĩnh"),
        ("Library", "Thư viện"),
        ("Co-Learning Group", "Nhóm học tập"),
        ("Dorm", "Ký túc xá"),
        ("Cafe", "Quán cà phê"),
    ],
    "learning_style": [
        ("Visual", "Thị giác"),
        ("Reading", "Đọc/Viết"),
        ("Auditory", "Thính giác"),
        ("Kinesthetic", "Vận động"),
    ],
    "income": [("Low", "Thấp"), ("Medium", "Trung bình"), ("High", "Cao")],
}

FEATURE_LABELS = {
    "age": "Tuổi",
    "study_hours_per_day": "Giờ học mỗi ngày",
    "social_media_hours": "Thời gian mạng xã hội",
    "netflix_hours": "Thời gian xem phim",
    "part_time_job": "Công việc bán thời gian",
    "attendance_percentage": "Tỷ lệ chuyên cần",
    "sleep_hours": "Giờ ngủ",
    "diet_quality": "Chất lượng dinh dưỡng",
    "exercise_frequency": "Tần suất tập thể dục",
    "parental_education_level": "Học vấn phụ huynh",
    "internet_quality": "Chất lượng Internet",
    "mental_health_rating": "Sức khỏe tinh thần",
    "extracurricular_participation": "Tham gia ngoại khóa",
    "previous_gpa": "GPA trước đó",
    "semester": "Học kỳ",
    "stress_level": "Mức độ căng thẳng",
    "dropout_risk": "Nguy cơ bỏ học",
    "social_activity": "Hoạt động xã hội",
    "screen_time": "Thời gian màn hình",
    "access_to_tutoring": "Hỗ trợ học tập",
    "family_income_range": "Thu nhập gia đình",
    "parental_support_level": "Hỗ trợ từ gia đình",
    "motivation_level": "Động lực học tập",
    "exam_anxiety_score": "Lo âu thi cử",
    "time_management_score": "Quản lý thời gian",
}


def load_artifacts():
    data = pd.read_csv(DATA_PATH)
    models = {
        name: joblib.load(MODEL_DIR / filename)
        for name, filename in MODEL_FILES.items()
    }
    scaler = joblib.load(MODEL_DIR / "standard_scaler.pkl")
    numeric_columns = data.select_dtypes(include=np.number).columns.drop(
        ["student_id", "exam_score"], errors="ignore"
    )
    caps = {
        column: (
            float(data[column].quantile(0.01)),
            float(data[column].quantile(0.99)),
        )
        for column in numeric_columns
    }
    return data, models, scaler, caps


DATA, MODELS, SCALER, NUMERIC_CAPS = load_artifacts()


def parse_form(form):
    values = DEFAULTS.copy()
    for key in DEFAULTS:
        raw_value = form.get(key)
        if raw_value in (None, ""):
            continue
        if key in NUMERIC_FIELDS:
            values[key] = float(raw_value)
            if isinstance(DEFAULTS[key], int):
                values[key] = int(values[key])
        else:
            values[key] = raw_value
    return values


def build_feature_row(values):
    feature_names = list(SCALER.feature_names_in_)
    row = pd.DataFrame(0.0, index=[0], columns=feature_names)

    for key, value in values.items():
        if key in NUMERIC_CAPS:
            lower, upper = NUMERIC_CAPS[key]
            value = float(np.clip(value, lower, upper))
        elif key in BINARY_COLUMNS:
            value = 1 if value == "Yes" else 0
        elif key in ORDINAL_MAPPINGS:
            value = ORDINAL_MAPPINGS[key][value]
        elif key in {"gender", "major", "study_environment", "learning_style"}:
            dummy_name = f"{key}_{value}"
            if dummy_name in row.columns:
                row.at[0, dummy_name] = 1
            continue

        if key in row.columns:
            row.at[0, key] = value

    return row


def predict_all(values):
    row = build_feature_row(values)
    scaled = pd.DataFrame(
        SCALER.transform(row), columns=SCALER.feature_names_in_, index=row.index
    )
    return {
        name: round(float(np.clip(model.predict(scaled)[0], 0, 100)), 1)
        for name, model in MODELS.items()
    }


def get_score_info(score):
    if score >= 90:
        return {"label": "Xuất sắc", "tone": "excellent", "message": "Bạn đang có nền tảng rất tốt."}
    if score >= 80:
        return {"label": "Tốt", "tone": "good", "message": "Bạn đang đi đúng hướng."}
    if score >= 65:
        return {"label": "Khá", "tone": "fair", "message": "Một vài thay đổi có thể tạo khác biệt lớn."}
    if score >= 50:
        return {"label": "Cần cố gắng", "tone": "warning", "message": "Hãy ưu tiên cải thiện từng thói quen nhỏ."}
    return {"label": "Nguy cơ cao", "tone": "danger", "message": "Bạn nên trao đổi sớm với cố vấn học tập."}


def get_recommendations(values):
    recommendations = []
    if values["attendance_percentage"] < 85:
        recommendations.append(("Chuyên cần", "Đặt mục tiêu tham dự trên 85% số buổi học.", "Ưu tiên cao"))
    if values["study_hours_per_day"] < 3:
        recommendations.append(("Thời gian học", "Bắt đầu với hai phiên học tập trung 50 phút mỗi ngày.", "Ưu tiên cao"))
    if not 7 <= values["sleep_hours"] <= 9:
        recommendations.append(("Giấc ngủ", "Duy trì 7-9 giờ ngủ và một khung giờ ngủ cố định.", "Nên cải thiện"))
    if values["stress_level"] > 7 or values["mental_health_rating"] < 6:
        recommendations.append(("Sức khỏe tinh thần", "Chia nhỏ mục tiêu và tìm hỗ trợ khi cảm thấy quá tải.", "Ưu tiên cao"))
    if values["screen_time"] > 8:
        recommendations.append(("Thời gian màn hình", "Giảm thời gian màn hình không phục vụ học tập.", "Nên cải thiện"))
    if values["exam_anxiety_score"] > 7:
        recommendations.append(("Lo âu thi cử", "Luyện đề theo thời gian thật và ôn tập sớm hơn.", "Nên cải thiện"))
    if values["time_management_score"] < 6:
        recommendations.append(("Quản lý thời gian", "Lập kế hoạch tuần với ba nhiệm vụ quan trọng mỗi ngày.", "Ưu tiên cao"))
    if values["access_to_tutoring"] == "No":
        recommendations.append(("Hỗ trợ học tập", "Tham gia nhóm học hoặc giờ tư vấn cho môn còn yếu.", "Nên cải thiện"))
    if not recommendations:
        recommendations.append(("Duy trì", "Tiếp tục nhịp học hiện tại và theo dõi tiến độ mỗi tuần.", "Đang làm tốt"))
    return recommendations[:4]


def get_improved_score(values):
    improved = values.copy()
    improved["study_hours_per_day"] = max(values["study_hours_per_day"], 4.0)
    improved["attendance_percentage"] = max(values["attendance_percentage"], 92.0)
    improved["sleep_hours"] = float(np.clip(values["sleep_hours"], 7.0, 8.0))
    improved["stress_level"] = min(values["stress_level"], 5.0)
    improved["screen_time"] = min(values["screen_time"], 6.0)
    improved["motivation_level"] = max(values["motivation_level"], 8)
    improved["time_management_score"] = max(values["time_management_score"], 8.0)
    improved["access_to_tutoring"] = "Yes"
    return predict_all(improved)["XGBoost"]


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict")
def predict():
    return render_template("predict.html")


@app.post("/api/predict")
def predict_api():
    try:
        values = parse_form(request.get_json(silent=True) or {})
        predictions = predict_all(values)
        score = predictions["XGBoost"]
        improved_score = get_improved_score(values)
        return jsonify(
            {
                "score": score,
                "info": get_score_info(score),
                "predictions": predictions,
                "recommendations": get_recommendations(values),
                "improved_score": improved_score,
                "gain": round(improved_score - score, 1),
            }
        )
    except (TypeError, ValueError, KeyError) as error:
        return jsonify({"error": f"Dữ liệu nhập chưa hợp lệ: {error}"}), 400


@app.route("/analysis")
def analysis():
    return render_template("analysis.html")


@app.get("/api/analysis")
def analysis_api():
    correlations = (
        DATA.select_dtypes(include=np.number)
        .corr(numeric_only=True)["exam_score"]
        .drop(["exam_score", "student_id"])
        .sort_values(key=abs, ascending=False)
        .head(8)
    )
    correlation_rows = [
        {
            "name": FEATURE_LABELS.get(name, name),
            "value": round(float(value), 3),
            "width": round(abs(float(value)) * 100, 1),
            "positive": value >= 0,
        }
        for name, value in correlations.items()
    ]
    majors = (
        DATA.groupby("major")["exam_score"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
    )
    major_rows = [
        {
            "name": name,
            "mean": round(float(row["mean"]), 1),
            "count": f"{int(row['count']):,}".replace(",", "."),
        }
        for name, row in majors.iterrows()
    ]
    return jsonify(
        {
            "correlations": correlation_rows,
            "majors": major_rows,
            "summary": {
                "total": f"{len(DATA):,}".replace(",", "."),
                "average": round(DATA["exam_score"].mean(), 1),
                "minimum": int(DATA["exam_score"].min()),
                "maximum": int(DATA["exam_score"].max()),
                "high_scores": round((DATA["exam_score"] >= 90).mean() * 100, 1),
            },
        }
    )


@app.route("/models")
def models():
    return render_template("models.html")


if __name__ == "__main__":
    app.run(port=5000)
