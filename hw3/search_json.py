import json
import argparse
from pathlib import Path

def search_json(file_path, query, search_key=True, search_value=True):
    """Search for a field in JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = []

    if isinstance(data, dict):
        for key, value in data.items():
            if search_key and query in str(key):
                results.append(f"Key: '{key}' -> Value: '{value}'")
            if search_value and query in str(value):
                results.append(f"Key: '{key}' -> Value: '{value}'")
    elif isinstance(data, list):
        for i, item in enumerate(data):
            if query in str(item):
                results.append(f"Index [{i}]: '{item}'")

    return results


def main():
    parser = argparse.ArgumentParser(description='Search JSON files in cmn-eng-simple')
    parser.add_argument('query', type=str, help='Field to search for')
    parser.add_argument('--file', type=str, default=None,
                        help='JSON file name (e.g., word2int_cn.json). If not specified, search all JSON files.')
    parser.add_argument('--key-only', action='store_true', help='Only search in keys')
    parser.add_argument('--value-only', action='store_true', help='Only search in values')

    args = parser.parse_args()
    data_dir = Path('cmn-eng-simple')

    search_key = not args.value_only
    search_value = not args.key_only

    if args.file:
        files = [data_dir / args.file]
    else:
        files = list(data_dir.glob('*.json'))

    for file_path in files:
        if not file_path.exists():
            print(f"File not found: {file_path}")
            continue

        results = search_json(file_path, args.query, search_key, search_value)

        if results:
            print(f"\n{file_path.name}:")
            print("-" * 40)
            for r in results:
                print(f"  {r}")

    if not any(search_json(f, args.query, search_key, search_value) for f in files if f.exists()):
        print(f"\n'{args.query}' not found in any JSON file.")


if __name__ == '__main__':
    main()
