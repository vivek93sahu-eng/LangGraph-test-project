import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, TypedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from langgraph.graph import END, StateGraph


class TelecomState(TypedDict, total=False):
    csv_path: str
    raw_df: Optional[pd.DataFrame]
    rtwp_df: Optional[pd.DataFrame]
    validated_df: Optional[pd.DataFrame]
    pivots: Optional[Dict[str, pd.DataFrame]]
    charts: Optional[List[str]]
    output_file: Optional[str]
    summary: Optional[str]
    error: Optional[str]


def read_input_csv(csv_path: str) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"The file at {csv_path} was not found.")
    return pd.read_csv(path)


def create_sample_csv(csv_path: str) -> pd.DataFrame:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "Period start time": [
            "2023-10-01 00:00:00",
            "2023-10-01 01:00:00",
            "2023-10-01 02:00:00",
        ],
        "LNCEL Name": ["Carrier_A", "Carrier_B", "Carrier_A"],
        "Rx diversity": [1.2, 0.8, 1.5],
    }
    df = pd.DataFrame(data)
    df.to_csv(path, index=False)
    return df


def load_csv_node(state: TelecomState) -> Dict[str, pd.DataFrame]:
    return {"raw_df": read_input_csv(state["csv_path"])}


def process_rtwp_node(state: TelecomState) -> Dict[str, pd.DataFrame]:
    raw_df = state["raw_df"]
    if raw_df is None:
        raise ValueError("No raw dataframe was loaded.")

    required_columns = {"Period start time", "LNCEL Name", "Rx diversity"}
    missing = sorted(required_columns.difference(raw_df.columns))
    if missing:
        raise ValueError(
            "The input CSV is missing required columns: " + ", ".join(missing)
        )

    return {"rtwp_df": raw_df.copy()}


def prepare_analysis_node(state: TelecomState) -> Dict[str, pd.DataFrame]:
    rtwp_df = state["rtwp_df"]
    if rtwp_df is None:
        raise ValueError("No RTWP dataframe is available for analysis.")

    prepared = pd.DataFrame(
        {
            "_timestamp": pd.to_datetime(
                rtwp_df["Period start time"], errors="coerce"
            ),
            "_carrier": rtwp_df["LNCEL Name"].astype(str).str.strip(),
            "_diversity": pd.to_numeric(
                rtwp_df["Rx diversity"], errors="coerce"
            ),
            "_source_index": rtwp_df.index,
        }
    )
    return {"validated_df": prepared}


def validate_node(state: TelecomState) -> Dict[str, pd.DataFrame]:
    validated_df = state["validated_df"]
    if validated_df is None:
        raise ValueError("No prepared dataframe is available for validation.")

    validated = validated_df[
        validated_df["_diversity"].notna()
        & (validated_df["_diversity"] >= 0)
        & validated_df["_timestamp"].notna()
        & validated_df["_carrier"].ne("")
    ].copy()
    return {"validated_df": validated}


def pivot_node(state: TelecomState) -> Dict[str, Dict[str, pd.DataFrame]]:
    validated_df = state["validated_df"]
    if validated_df is None:
        raise ValueError("No validated dataframe is available for pivoting.")

    pivots: Dict[str, pd.DataFrame] = {}
    for carrier in sorted(validated_df["_carrier"].unique()):
        carrier_df = validated_df[validated_df["_carrier"] == carrier]
        pivots[carrier] = carrier_df.pivot_table(
            index="_timestamp",
            values="_diversity",
            aggfunc="mean",
        )
    return {"pivots": pivots}


def create_png_chart(
    pivot: pd.DataFrame,
    carrier: str,
    output_directory: str,
) -> str:
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(10, 5))
    if not pivot.empty:
        axis.plot(pivot.index, pivot["_diversity"], marker="o", label=carrier)

    axis.set_title(f"RX Diversity Trend - {carrier}")
    axis.set_xlabel("Timestamp")
    axis.set_ylabel("Average RX Diversity")
    axis.grid(True)
    axis.legend()
    figure.autofmt_xdate()

    safe_carrier = (
        str(carrier).replace(" ", "_").replace("/", "_").replace("\\", "_")
    )
    chart_path = output_path / f"chart_{safe_carrier}.png"
    figure.savefig(chart_path, bbox_inches="tight")
    plt.close(figure)
    return str(chart_path)


def chart_node(state: TelecomState) -> Dict[str, List[str]]:
    pivots = state["pivots"] or {}
    chart_paths = [
        create_png_chart(pivot, carrier, "output")
        for carrier, pivot in pivots.items()
    ]
    return {"charts": chart_paths}


def write_output_workbook(
    original: pd.DataFrame,
    filtered: pd.DataFrame,
    pivots: Dict[str, pd.DataFrame],
    output_directory: str,
) -> str:
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    workbook_path = output_path / "telecom_trend_report.xlsx"

    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        original.to_excel(writer, sheet_name="Original Data", index=False)
        filtered.to_excel(writer, sheet_name="Filtered Trends", index=False)
        for carrier, pivot in pivots.items():
            sheet_name = str(carrier)[:31]
            pivot.to_excel(writer, sheet_name=sheet_name)

    return str(workbook_path)


def export_node(state: TelecomState) -> Dict[str, str]:
    rtwp_df = state["rtwp_df"]
    validated_df = state["validated_df"]
    pivots = state["pivots"] or {}

    if rtwp_df is None or validated_df is None:
        raise ValueError("Data is unavailable for workbook export.")

    workbook_path = write_output_workbook(
        original=rtwp_df,
        filtered=validated_df,
        pivots=pivots,
        output_directory="output",
    )
    return {"output_file": workbook_path}


def summary_node(state: TelecomState) -> Dict[str, str]:
    rtwp_df = state["rtwp_df"]
    total_records = len(rtwp_df) if rtwp_df is not None else 0
    if rtwp_df is not None and "Rx diversity" in rtwp_df.columns:
        diversity = pd.to_numeric(rtwp_df["Rx diversity"], errors="coerce")
        avg_div = diversity.mean()
        max_div = diversity.max()
        avg_div = 0.0 if pd.isna(avg_div) else float(avg_div)
        max_div = 0.0 if pd.isna(max_div) else float(max_div)
    else:
        avg_div = 0.0
        max_div = 0.0

    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(model="gpt-4o-mini")
            result = llm.invoke(
                "Analyze this RX Diversity dataset.\n"
                f"Records: {total_records}\n"
                f"Average diversity: {avg_div}\n"
                f"Maximum diversity: {max_div}\n"
                "Summarize key findings concisely."
            )
            return {"summary": str(result.content)}
        except Exception as exc:
            print(
                f"AI summary generation failed: {exc}. "
                "Falling back to the programmatic summary."
            )

    fallback_text = (
        "### Telecom RX Diversity Analysis Report\n\n"
        f"* **Total Records Analyzed**: {total_records}\n"
        f"* **Average RX Diversity Metric**: {avg_div:.4f}\n"
        f"* **Maximum RX Diversity Metric**: {max_div:.4f}\n\n"
        "*Note: Set `OPENAI_API_KEY` to enable an AI-powered summary.*"
    )
    return {"summary": fallback_text}


def build_graph():
    builder = StateGraph(TelecomState)
    builder.add_node("load_csv", load_csv_node)
    builder.add_node("process_rtwp", process_rtwp_node)
    builder.add_node("prepare_analysis", prepare_analysis_node)
    builder.add_node("validate", validate_node)
    builder.add_node("pivot", pivot_node)
    builder.add_node("chart", chart_node)
    builder.add_node("export", export_node)
    builder.add_node("summary", summary_node)

    builder.set_entry_point("load_csv")
    builder.add_edge("load_csv", "process_rtwp")
    builder.add_edge("process_rtwp", "prepare_analysis")
    builder.add_edge("prepare_analysis", "validate")
    builder.add_edge("validate", "pivot")
    builder.add_edge("pivot", "chart")
    builder.add_edge("chart", "export")
    builder.add_edge("export", "summary")
    builder.add_edge("summary", END)

    return builder.compile()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze RX Diversity RTWP data with a LangGraph pipeline."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="network_report.csv",
        help="Input CSV path (default: network_report.csv)",
    )
    parser.add_argument(
        "--create-sample",
        action="store_true",
        help="Create or overwrite the input CSV with sample data",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.create_sample:
        create_sample_csv(args.input)
        print(f"Created sample CSV: {args.input}")
    elif not Path(args.input).is_file() and args.input == "network_report.csv":
        create_sample_csv(args.input)
        print(f"Created sample CSV: {args.input}")

    graph = build_graph()
    try:
        result = graph.invoke({"csv_path": args.input})
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"Analysis failed: {exc}")
        return 1

    print(f"\nOutput File Generated: {result.get('output_file')}")
    print("\nCharts:")
    for chart in result.get("charts") or []:
        print(f"- {chart}")
    print("\nSummary:")
    print(result.get("summary"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
