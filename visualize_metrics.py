from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent

SUMMARY_CSV_PATH = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "metric_summary.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "visualizations"
)


def load_summary(csv_path: Path) -> list[dict]:
    """정량 평가 요약 CSV를 불러온다."""

    if not csv_path.exists():
        raise FileNotFoundError(
            f"metric_summary.csv를 찾을 수 없습니다: {csv_path}"
        )

    records = []

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            records.append(
                {
                    "method": row["method"],
                    "average_drop_percent": float(
                        row["average_drop_percent"]
                    ),
                    "increase_in_confidence_percent": float(
                        row["increase_in_confidence_percent"]
                    ),
                    "average_masked_confidence_percent": float(
                        row["average_masked_confidence_percent"]
                    ),
                    "win_rate_percent": float(
                        row["win_rate_percent"]
                    ),
                    "win_count": int(row["win_count"]),
                }
            )

    if not records:
        raise RuntimeError("요약 CSV에 데이터가 없습니다.")

    return records


def save_average_drop_chart(
    records: list[dict],
    output_dir: Path,
) -> None:
    """Average Drop 비교 그래프를 저장한다."""

    methods = [
        record["method"]
        for record in records
    ]

    values = [
        record["average_drop_percent"]
        for record in records
    ]

    figure = plt.figure(figsize=(8, 6))

    bars = plt.bar(
        methods,
        values,
    )

    plt.title("Average Drop Comparison")
    plt.ylabel("Average Drop (%)")
    plt.ylim(
        0,
        max(values) * 1.25,
    )

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    plt.tight_layout()

    output_path = (
        output_dir
        / "average_drop_comparison.png"
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_masked_confidence_chart(
    records: list[dict],
    output_dir: Path,
) -> None:
    """Average Masked Confidence 비교 그래프를 저장한다."""

    methods = [
        record["method"]
        for record in records
    ]

    values = [
        record["average_masked_confidence_percent"]
        for record in records
    ]

    figure = plt.figure(figsize=(8, 6))

    bars = plt.bar(
        methods,
        values,
    )

    plt.title("Average Masked Confidence Comparison")
    plt.ylabel("Confidence (%)")
    plt.ylim(
        0,
        max(values) * 1.2,
    )

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    plt.tight_layout()

    output_path = (
        output_dir
        / "average_masked_confidence.png"
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_win_rate_chart(
    records: list[dict],
    output_dir: Path,
) -> None:
    """Win Rate 비교 그래프를 저장한다."""

    methods = [
        record["method"]
        for record in records
    ]

    values = [
        record["win_rate_percent"]
        for record in records
    ]

    win_counts = [
        record["win_count"]
        for record in records
    ]

    figure = plt.figure(figsize=(8, 6))

    bars = plt.bar(
        methods,
        values,
    )

    plt.title("Win Rate Comparison")
    plt.ylabel("Win Rate (%)")
    plt.ylim(
        0,
        100,
    )

    for bar, value, count in zip(
        bars,
        values,
        win_counts,
    ):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{value:.2f}%\n({count} images)",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    plt.tight_layout()

    output_path = (
        output_dir
        / "win_rate_comparison.png"
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_overall_comparison_chart(
    records: list[dict],
    output_dir: Path,
) -> None:
    """세 가지 주요 지표를 하나의 그래프로 저장한다."""

    methods = [
        record["method"]
        for record in records
    ]

    metrics = [
        "Average Drop",
        "Increase in Confidence",
        "Average Masked Confidence",
        "Win Rate",
    ]

    gradcam_values = [
        records[0]["average_drop_percent"],
        records[0]["increase_in_confidence_percent"],
        records[0]["average_masked_confidence_percent"],
        records[0]["win_rate_percent"],
    ]

    gradcampp_values = [
        records[1]["average_drop_percent"],
        records[1]["increase_in_confidence_percent"],
        records[1]["average_masked_confidence_percent"],
        records[1]["win_rate_percent"],
    ]

    x_positions = np.arange(len(metrics))
    bar_width = 0.35

    figure = plt.figure(figsize=(12, 7))

    bars1 = plt.bar(
        x_positions - bar_width / 2,
        gradcam_values,
        width=bar_width,
        label=methods[0],
    )

    bars2 = plt.bar(
        x_positions + bar_width / 2,
        gradcampp_values,
        width=bar_width,
        label=methods[1],
    )

    plt.title("Grad-CAM vs Grad-CAM++ Quantitative Comparison")
    plt.ylabel("Value (%)")
    plt.xticks(
        x_positions,
        metrics,
        rotation=10,
    )

    plt.legend()
    plt.ylim(
        0,
        max(
            max(gradcam_values),
            max(gradcampp_values),
        ) * 1.2,
    )

    for bars in [bars1, bars2]:
        for bar in bars:
            value = bar.get_height()

            plt.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()

    output_path = (
        output_dir
        / "overall_metric_comparison.png"
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = load_summary(
        SUMMARY_CSV_PATH
    )

    save_average_drop_chart(
        records=records,
        output_dir=OUTPUT_DIR,
    )

    save_masked_confidence_chart(
        records=records,
        output_dir=OUTPUT_DIR,
    )

    save_win_rate_chart(
        records=records,
        output_dir=OUTPUT_DIR,
    )

    save_overall_comparison_chart(
        records=records,
        output_dir=OUTPUT_DIR,
    )

    print("정량 평가 그래프 저장 완료")
    print(f"저장 폴더: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()