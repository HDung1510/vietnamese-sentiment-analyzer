import pandas as pd
import streamlit as st

from src.model import LABELS, SentimentAnalyzer


st.set_page_config(
    page_title="Vietnamese Sentiment Analyzer",
    layout="wide",
)


@st.cache_resource
def load_model() -> SentimentAnalyzer:
    return SentimentAnalyzer()


analyzer = load_model()

st.title("Vietnamese Sentiment Analyzer")
st.caption("Phân tích cảm xúc phản hồi tiếng Việt bằng PhoBERT")

tab_single, tab_batch, tab_project = st.tabs(
    ["Phân tích đơn", "Phân tích CSV", "Project"]
)

samples = [
    "Giảng viên giảng bài dễ hiểu, nhiệt tình hỗ trợ sinh viên.",
    "Môn học quá nặng, bài tập nhiều nhưng hướng dẫn chưa rõ ràng.",
    "Cơ sở vật chất ở mức bình thường, không có điểm nổi bật.",
    "Nội dung môn học hữu ích và có nhiều ví dụ thực tế.",
    "Thời gian phản hồi thắc mắc của giảng viên còn chậm.",
]


def score_table(result: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Nhãn": [LABELS[label]["name"] for label in result["scores"]],
            "Confidence": [result["scores"][label] for label in result["scores"]],
        }
    )


def show_result(result: dict) -> None:
    col_label, col_confidence, col_time = st.columns(3)
    col_label.metric("Kết quả", result["label_name"])
    col_confidence.metric("Độ tin cậy", f"{result['confidence']:.1%}")
    col_time.metric("Thời gian xử lý", f"{result['inference_time'] * 1000:.0f} ms")

    st.bar_chart(score_table(result), x="Nhãn", y="Confidence", height=260)
    st.caption(f"Backend: {result['backend']}")


with tab_single:
    sample = st.selectbox("Câu mẫu", [""] + samples)
    user_text = st.text_area(
        "Phản hồi cần phân tích",
        value=sample,
        height=150,
        placeholder="Ví dụ: Giảng viên giảng bài dễ hiểu và hỗ trợ sinh viên tốt.",
    )

    if st.button("Phân tích", type="primary", disabled=not user_text.strip()):
        with st.spinner("Đang chạy inference trên CPU"):
            show_result(analyzer.predict(user_text))

with tab_batch:
    st.write("Upload CSV có cột `text`. Nếu có cột `label`, app vẫn giữ lại để đối chiếu.")
    uploaded_file = st.file_uploader("File CSV", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.dataframe(df.head(10), use_container_width=True)

        text_col = st.selectbox(
            "Cột chứa review",
            df.columns,
            index=list(df.columns).index("text") if "text" in df.columns else 0,
        )

        if st.button("Phân tích toàn bộ CSV", type="primary"):
            rows = []
            progress = st.progress(0)

            for index, text in enumerate(df[text_col].fillna("")):
                result = analyzer.predict(str(text))
                row = {
                    "text": text,
                    "prediction": result["label"],
                    "sentiment": result["label_name"],
                    "confidence": round(result["confidence"], 4),
                    "pos_score": round(result["scores"]["pos"], 4),
                    "neg_score": round(result["scores"]["neg"], 4),
                    "neu_score": round(result["scores"]["neu"], 4),
                }
                if "label" in df.columns:
                    row["label"] = df.loc[index, "label"]
                rows.append(row)
                progress.progress((index + 1) / len(df))

            result_df = pd.DataFrame(rows)
            st.dataframe(result_df, use_container_width=True)
            st.download_button(
                "Tải kết quả CSV",
                result_df.to_csv(index=False).encode("utf-8-sig"),
                "sentiment_results.csv",
                "text/csv",
            )

with tab_project:
    st.subheader("Mục tiêu")
    st.write(
        "Demo end-to-end cho bài toán sentiment analysis tiếng Việt: preprocessing, inference, batch CSV và giao diện web."
    )

    st.subheader("Model và dữ liệu")
    st.write("Model chính: wonrax/phobert-base-vietnamese-sentiment.")
    st.write("Dataset đánh giá: UIT-VSFC, export về format text,label.")
    st.write("Fallback chỉ dùng khi môi trường chưa tải được model, không thay thế PhoBERT.")
