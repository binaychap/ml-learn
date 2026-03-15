"""Module entrypoint for python -m openai_llm_agent."""

from . import hello


def main() -> None:
    """Entry point for the package."""

    print(hello())


if __name__ == "__main__":
    main()
