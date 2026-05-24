from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


RESULTS_PATH = Path("results.csv")
OUT_DIR = Path("plots")
OUT_DIR.mkdir(exist_ok=True)


ALGORITHM_NAMES = {
    "standard_quicksort": "Standard QuickSort",
    "standard_mergesort": "Standard MergeSort",
    "string_quicksort": "String QuickSort",
    "string_mergesort_lcp": "String MergeSort LCP",
    "msd_radix": "MSD Radix Sort",
    "msd_radix_switch_sq": "MSD Radix + StringQuickSort",
}

DATASET_NAMES = {
    "random": "Random",
    "reversed": "Reversed sorted",
    "almost_sorted": "Almost sorted",
    "common_prefix": "Common prefix",
}


STANDARD_ALGORITHMS = [
    "standard_quicksort",
    "standard_mergesort",
]

STRING_ALGORITHMS = [
    "string_quicksort",
    "string_mergesort_lcp",
    "msd_radix",
    "msd_radix_switch_sq",
]

ALL_ALGORITHMS = STANDARD_ALGORITHMS + STRING_ALGORITHMS


def load_results(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден файл {path}. Сначала запусти C++ программу, чтобы получить results.csv"
        )

    df = pd.read_csv(path)

    required_columns = {
        "dataset",
        "n",
        "algorithm",
        "avg_time_us",
        "avg_char_comparisons",
        "sorted_ok",
    }
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"В CSV не хватает колонок: {sorted(missing)}")

    if not df["sorted_ok"].astype(bool).all():
        bad = df[df["sorted_ok"].astype(str).str.lower() != "true"]
        print("Внимание: есть строки, где sorted_ok != true")
        print(bad[["dataset", "n", "algorithm", "sorted_ok"]])

    df["algorithm_name"] = df["algorithm"].map(ALGORITHM_NAMES).fillna(df["algorithm"])
    df["dataset_name"] = df["dataset"].map(DATASET_NAMES).fillna(df["dataset"])
    return df


def save_line_plot(
    df: pd.DataFrame,
    dataset: str,
    algorithms: list[str],
    y_column: str,
    y_label: str,
    title: str,
    filename: str,
) -> None:
    part = df[(df["dataset"] == dataset) & (df["algorithm"].isin(algorithms))]

    plt.figure(figsize=(10, 6))
    for algorithm in algorithms:
        alg_part = part[part["algorithm"] == algorithm].sort_values("n")
        if alg_part.empty:
            continue
        plt.plot(
            alg_part["n"],
            alg_part[y_column],
            marker="o",
            linewidth=1.8,
            markersize=3.5,
            label=ALGORITHM_NAMES.get(algorithm, algorithm),
        )

    plt.title(title)
    plt.xlabel("Number of strings, n")
    plt.ylabel(y_label)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=200)
    plt.close()


def save_ratio_plot(df: pd.DataFrame, dataset: str) -> None:
    part = df[df["dataset"] == dataset].copy()
    baseline = part[part["algorithm"] == "standard_mergesort"][["n", "avg_time_us"]]
    baseline = baseline.rename(columns={"avg_time_us": "baseline_time_us"})

    merged = part.merge(baseline, on="n", how="inner")
    merged["speedup_vs_mergesort"] = merged["baseline_time_us"] / merged["avg_time_us"]

    algorithms = [a for a in ALL_ALGORITHMS if a != "standard_mergesort"]

    plt.figure(figsize=(10, 6))
    for algorithm in algorithms:
        alg_part = merged[merged["algorithm"] == algorithm].sort_values("n")
        if alg_part.empty:
            continue
        plt.plot(
            alg_part["n"],
            alg_part["speedup_vs_mergesort"],
            marker="o",
            linewidth=1.8,
            markersize=3.5,
            label=ALGORITHM_NAMES.get(algorithm, algorithm),
        )

    plt.axhline(1.0, linestyle="--", linewidth=1)
    plt.title(f"Speedup vs Standard MergeSort: {DATASET_NAMES.get(dataset, dataset)}")
    plt.xlabel("Number of strings, n")
    plt.ylabel("Speedup, times")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"speedup_vs_mergesort_{dataset}.png", dpi=200)
    plt.close()


def save_summary_tables(df: pd.DataFrame) -> None:
    max_n = df["n"].max()
    final_rows = df[df["n"] == max_n].copy()

    time_pivot = final_rows.pivot_table(
        index="algorithm_name",
        columns="dataset_name",
        values="avg_time_us",
        aggfunc="mean",
    ).round(2)

    cmp_pivot = final_rows.pivot_table(
        index="algorithm_name",
        columns="dataset_name",
        values="avg_char_comparisons",
        aggfunc="mean",
    ).round(2)

    time_pivot.to_csv(OUT_DIR / "summary_time_us_n_max.csv")
    cmp_pivot.to_csv(OUT_DIR / "summary_char_operations_n_max.csv")

    print("\nСреднее время, мкс, для максимального n:")
    print(time_pivot)
    print("\nСреднее число посимвольных операций для максимального n:")
    print(cmp_pivot)


def main() -> None:
    df = load_results(RESULTS_PATH)

    datasets = list(df["dataset"].drop_duplicates())

    for dataset in datasets:
        dataset_title = DATASET_NAMES.get(dataset, dataset)

        save_line_plot(
            df,
            dataset,
            ALL_ALGORITHMS,
            "avg_time_us",
            "Average time, microseconds",
            f"Running time: {dataset_title}",
            f"time_all_{dataset}.png",
        )

        save_line_plot(
            df,
            dataset,
            STANDARD_ALGORITHMS,
            "avg_time_us",
            "Average time, microseconds",
            f"Standard algorithms time: {dataset_title}",
            f"time_standard_{dataset}.png",
        )

        save_line_plot(
            df,
            dataset,
            STRING_ALGORITHMS,
            "avg_time_us",
            "Average time, microseconds",
            f"String algorithms time: {dataset_title}",
            f"time_string_{dataset}.png",
        )

        save_line_plot(
            df,
            dataset,
            ALL_ALGORITHMS,
            "avg_char_comparisons",
            "Character comparisons / accesses",
            f"Character operations: {dataset_title}",
            f"chars_all_{dataset}.png",
        )

        save_line_plot(
            df,
            dataset,
            STRING_ALGORITHMS,
            "avg_char_comparisons",
            "Character comparisons / accesses",
            f"String algorithms character operations: {dataset_title}",
            f"chars_string_{dataset}.png",
        )

        save_ratio_plot(df, dataset)

    save_summary_tables(df)

    print(f"\nГотово. Графики и таблицы сохранены в папку: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
