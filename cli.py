"""Interactive chatbot: a thin wrapper around data_assistant.pipeline.answer()."""

from __future__ import annotations

from typing import Any

import pandas as pd

from data_assistant import config
from data_assistant.pipeline import answer
from data_assistant.sandbox import Sandbox

RULE = "=" * 50


def print_welcome(df: pd.DataFrame) -> None:
    print("\nWelcome to the ChatBot!!!")
    print(RULE + "\n")
    print(
        "This data contains Top 1000 Streamers from past one year who were streaming on twitch.\n"
        "You can ask about viewer counts, stream time, followers gained and more.\n\n"
        f"Columns: {', '.join(df.columns.tolist())}"
    )
    print(RULE + "\n")


def print_model_run(model: str, run: dict[str, Any]) -> None:
    print("\n" + "-" * 50)
    print(f"--- {model} ---")
    print("Generated Query:", run["code"])
    if run["error"]:
        print("Error:", run["error"])
        print(f"{model} failed to produce a valid query.")
        return
    if len(run["result"]) > config.MAX_ROWS:
        print("Too many results. Please refine your query.")
        return
    print("\nRaw Data:")
    print(run["result"].to_string(index=False))


AGREEMENT_TEXT = {
    True: "Both models returned the same result.",
    False: "The models gave DIFFERENT answers: check both above before trusting either.",
    None: "Only one model produced a result, so there is nothing to cross-check it against.",
}


def print_answer(out: dict[str, Any]) -> None:
    for model, run in out["models"].items():
        print_model_run(model, run)
    if out["too_many_rows"] or all(run["result"] is None for run in out["models"].values()):
        return
    print("\n" + "-" * 50)
    print(AGREEMENT_TEXT[out["agreement"]])
    if out["summary"]:
        print("\nSummary:", out["summary"])


def main() -> None:
    df = config.load_dataframe()
    client = config.make_client()
    print_welcome(df)
    with Sandbox(df) as sandbox:
        while True:
            question = input("\nWhat specific data are you looking for? (or 'q' to exit): ").strip()
            if question.lower() == "q":
                print("Goodbye!!!")
                break
            print_answer(answer(question, client=client, df=df, sandbox=sandbox))


if __name__ == "__main__":
    main()
