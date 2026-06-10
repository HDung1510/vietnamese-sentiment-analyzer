import sys

from src.model import SentimentAnalyzer


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    analyzer = SentimentAnalyzer()
    samples = [
        "Giảng viên giảng bài dễ hiểu, nhiệt tình hỗ trợ sinh viên.",
        "Môn học quá nặng, bài tập nhiều nhưng hướng dẫn chưa rõ ràng.",
        "Cơ sở vật chất ở mức bình thường, không có điểm nổi bật.",
    ]

    for text in samples:
        result = analyzer.predict(text)
        print(text)
        print(f"Kết quả: {result['label_name']}")
        print(f"Độ tin cậy: {result['confidence']:.1%}")
        print(f"Backend: {result['backend']}")
        print()


if __name__ == "__main__":
    main()
