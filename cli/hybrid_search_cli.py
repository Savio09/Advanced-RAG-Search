import argparse


def normalize(lst):
    if len(lst) == 0:
        return []
    mini = min(lst)
    maxi = max(lst)
    result = []

    if mini == maxi:
        return [1.0] * len(lst)
    else:
        for score in lst:
            normalized = (score - mini) / (maxi - mini)
            result.append(normalized)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Normalize your scores")
    normalize_parser.add_argument("scores", nargs="*", type=float, help="Scores to normalize")

    args = parser.parse_args()

    match args.command:
        case "normalize":
            for score in normalize(args.scores):
                print(f"* {score:.4f}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
