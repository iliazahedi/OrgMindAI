
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


from orgmind.llm import (
    test_connection,
    is_ai_configured,
    get_configuration_report
)


def main():

    print("\nOrgMind LOCAL AI TEST")

    print("=" * 45)

    report = get_configuration_report()

    print("\nConfiguration:")

    for key, value in report.items():

        print(f"{key}: {value}")

    if not is_ai_configured():

        print("\n[FAILED] Local AI configuration is invalid.")

        return

    try:

        print("\nConnecting to local AI...")

        response = test_connection()

        print("\n[SUCCESS] Local AI Connected!")

        print("\nAI Response:")

        print(response)

    except Exception as error:

        print("\n[FAILED] Local AI Error:")

        print(error)


if __name__ == "__main__":

    main()
