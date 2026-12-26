from pathlib import Path

BOOK_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "raw"
    / "J. K. Rowling - Harry Potter 2 - The Chamber Of Secrets.txt"
)

OUTPUT_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "processed"
    / "first_two_chapters.txt"
)

END_MARKER = "THE BURROW"



def extract_first_two_chapters():
    text = BOOK_PATH.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = text.splitlines(keepends=True)

    start_line = next(
        (
            index
            for index, line in enumerate(lines)
            if line.strip().upper() == "THE WORST BIRTHDAY"
        ),
        None,
    )

    end_line = next(
        (
            index
            for index, line in enumerate(lines)
            if line.strip().upper() == END_MARKER
        ),
        None,
    )

    if start_line is None:
        raise ValueError("First chapter title not found.")

    if end_line is None:
        raise ValueError("Third chapter title not found.")

    # Skip the non-empty OCR chapter heading before chapter three.
    chapter_three_header_line = end_line - 1

    while (
        chapter_three_header_line >= start_line
        and not lines[chapter_three_header_line].strip()
    ):
        chapter_three_header_line -= 1

    extracted_text = "".join(
        lines[start_line:chapter_three_header_line]
    ).strip()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        extracted_text,
        encoding="utf-8",
    )

    print("Extraction completed successfully!")
    print(f"Character count: {len(extracted_text):,}")
    print(f"Word count: {len(extracted_text.split()):,}")
    print("\nFirst 150 characters:")
    print(extracted_text[:150])
    print("\nLast 150 characters:")
    print(extracted_text[-150:])


if __name__ == "__main__":
    extract_first_two_chapters()