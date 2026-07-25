const currentPage = document.body.dataset.page || "";
const header = document.querySelector("[data-site-header]");

if (header) {
    const links = [
        ["home", "/", "Trang chủ"],
        ["predict", "/predict", "Dự đoán điểm"],
        ["analysis", "/analysis", "Phân tích dữ liệu"],
        ["models", "/models", "Mô hình"],
    ];

    header.className = "site-header";
    header.innerHTML = `
        <div class="container nav-wrap">
            <a class="brand" href="/">
                <span class="brand-mark">6</span>
                <span><strong>Nhóm 6</strong><small>Ứng dụng dự đoán điểm số</small></span>
            </a>
            <button class="menu-button" type="button" aria-label="Mở menu" data-menu-button>☰</button>
            <nav class="main-nav" data-menu>
                ${links.map(([page, href, label]) => `<a class="${page === currentPage ? "active" : ""}" href="${href}">${label}</a>`).join("")}
            </nav>
        </div>`;
}

const menuButton = document.querySelector("[data-menu-button]");
const menu = document.querySelector("[data-menu]");
if (menuButton && menu) {
    menuButton.addEventListener("click", () => menu.classList.toggle("open"));
}

document.querySelectorAll("details").forEach((detail) => {
    detail.addEventListener("toggle", () => {
        const icon = detail.querySelector("summary i");
        if (icon) icon.textContent = detail.open ? "−" : "+";
    });
});

async function loadAnalysisData() {
    if (!document.querySelector("[data-summary]") && !document.querySelector("#correlations-list")) return;

    try {
        const response = await fetch("/api/analysis");
        const data = await response.json();
        const summary = data.summary;

        document.querySelectorAll('[data-summary="total"]').forEach((element) => element.textContent = summary.total);
        document.querySelectorAll('[data-summary="average"]').forEach((element) => element.textContent = summary.average);
        document.querySelectorAll('[data-summary="high_scores"]').forEach((element) => element.textContent = `${summary.high_scores}%`);
        document.querySelectorAll('[data-summary="range"]').forEach((element) => element.textContent = `${summary.minimum}–${summary.maximum}`);

        const correlationsList = document.querySelector("#correlations-list");
        if (correlationsList) {
            correlationsList.innerHTML = data.correlations.map((row) => `
                <div class="bar-item">
                    <div><span>${row.name}</span><b>${row.value}</b></div>
                    <progress class="${row.positive ? "positive" : "negative"}" max="100" value="${row.width}">${row.width}</progress>
                </div>`).join("");
        }

        const majorsTable = document.querySelector("#majors-table");
        if (majorsTable) {
            majorsTable.innerHTML = data.majors.map((row) => `
                <tr><td><b>${row.name}</b></td><td>${row.count}</td><td><strong>${row.mean}</strong></td></tr>`).join("");
        }
    } catch {
        const correlationsList = document.querySelector("#correlations-list");
        if (correlationsList) correlationsList.innerHTML = "<p>Không thể tải dữ liệu phân tích.</p>";
    }
}

function renderPredictionResult(data) {
    const resultSection = document.querySelector("#result");
    const resultContent = document.querySelector("#result-content");
    const errorBox = document.querySelector("#result-error");

    resultSection.classList.remove("hidden");
    if (data.error) {
        resultContent.classList.add("hidden");
        errorBox.textContent = data.error;
        errorBox.classList.remove("hidden");
        return;
    }

    errorBox.classList.add("hidden");
    resultContent.classList.remove("hidden");
    document.querySelector("#result-score").textContent = data.score;
    document.querySelector("#result-label").textContent = data.info.label;
    document.querySelector("#result-message").textContent = data.info.message;
    document.querySelector("#improved-score").textContent = data.improved_score;

    const gain = document.querySelector("#result-gain");
    gain.textContent = `${data.gain >= 0 ? "+" : ""}${data.gain} điểm`;
    gain.className = data.gain >= 0 ? "positive" : "negative";

    document.querySelector("#models-result-list").innerHTML = Object.entries(data.predictions).map(([name, score]) => `
        <div class="model-row">
            <div><b>${name}</b><progress max="100" value="${score}">${score}</progress></div>
            <strong>${score}</strong>
        </div>`).join("");

    document.querySelector("#recommendations-list").innerHTML = data.recommendations.map((item, index) => `
        <article>
            <span>${index + 1}</span>
            <div><small>${item[2]}</small><h3>${item[0]}</h3><p>${item[1]}</p></div>
        </article>`).join("");

    resultSection.scrollIntoView({ behavior: "smooth" });
}

const predictionForm = document.querySelector("#prediction-form");
const HISTORY_KEY = "group6_prediction_history";

function getPredictionHistory() {
    try {
        return JSON.parse(localStorage.getItem(HISTORY_KEY)) || [];
    } catch {
        return [];
    }
}

function savePredictionHistory(data, formData) {
    try {
        const history = getPredictionHistory();
        history.unshift({
            createdAt: new Date().toLocaleString("vi-VN"),
            score: data.score,
            label: data.info.label,
            studyHours: formData.study_hours_per_day,
            attendance: formData.attendance_percentage,
            previousGpa: formData.previous_gpa,
        });
        localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(0, 10)));
        renderPredictionHistory();
    } catch {
        // Prediction still works when browser storage is unavailable.
    }
}

function escapeHtml(value) {
    return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}

function renderPredictionHistory() {
    const list = document.querySelector("#history-list");
    if (!list) return;

    const history = getPredictionHistory();
    const empty = document.querySelector("#history-empty");
    const table = document.querySelector("#history-table-wrap");
    const clearButton = document.querySelector("#clear-history");

    if (history.length === 0) {
        empty.classList.remove("hidden");
        table.classList.add("hidden");
        clearButton.classList.add("hidden");
        list.innerHTML = "";
        return;
    }

    empty.classList.add("hidden");
    table.classList.remove("hidden");
    clearButton.classList.remove("hidden");
    list.innerHTML = history.map((item) => `
        <tr>
            <td><span class="history-time">${escapeHtml(item.createdAt)}</span></td>
            <td>
                <div class="history-inputs">
                    <span>Học: <b>${escapeHtml(item.studyHours)} giờ/ngày</b></span>
                    <span>Chuyên cần: <b>${escapeHtml(item.attendance)}%</b></span>
                    <span>GPA: <b>${escapeHtml(item.previousGpa)}</b></span>
                </div>
            </td>
            <td><strong class="history-score">${escapeHtml(item.score)}</strong><small>/100</small></td>
            <td><span class="history-label">${escapeHtml(item.label)}</span></td>
        </tr>`).join("");
}

if (predictionForm) {
    predictionForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        const button = predictionForm.querySelector('button[type="submit"]');
        const originalText = button.innerHTML;
        button.disabled = true;
        button.textContent = "Đang phân tích...";

        try {
            const formData = Object.fromEntries(new FormData(predictionForm).entries());
            const response = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(formData),
            });
            const data = await response.json();
            renderPredictionResult(data);
            if (!data.error) savePredictionHistory(data, formData);
        } catch {
            renderPredictionResult({ error: "Không thể thực hiện dự đoán. Vui lòng thử lại." });
        } finally {
            button.disabled = false;
            button.innerHTML = originalText;
        }
    });
}

const clearHistoryButton = document.querySelector("#clear-history");
if (clearHistoryButton) {
    clearHistoryButton.addEventListener("click", () => {
        if (window.confirm("Bạn có chắc muốn xóa toàn bộ lịch sử dự đoán?")) {
            try {
                localStorage.removeItem(HISTORY_KEY);
            } catch {
                return;
            }
            renderPredictionHistory();
        }
    });
}

loadAnalysisData();
renderPredictionHistory();
