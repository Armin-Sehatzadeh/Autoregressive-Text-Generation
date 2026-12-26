from pathlib import Path

BOOK_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "raw"
    / "J. K. Rowling - Harry Potter 2 - The Chamber Of Secrets.txt"
)

CHAPTER_TITLES = [
    "THE WORST BIRTHDAY",
    "DOBBY'S WARNING",
    "THE BURROW",
]


def inspect_chapter_titles():
    text = BOOK_PATH.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = text.splitlines()

    for title in CHAPTER_TITLES:
        matches = [
            index
            for index, line in enumerate(lines)
            if line.strip().upper() == title
        ]

        print(f"\nTitle: {title}")

        if not matches:
            print("Not found!")
            continue

        for index in matches:
            print(f"Line: {index + 1}")
            print("Context:")

            start = max(0, index - 2)
            end = min(len(lines), index + 4)

            for line_number in range(start, end):
                print(f"{line_number + 1}: {lines[line_number]}")


if __name__ == "__main__":
    inspect_chapter_titles()