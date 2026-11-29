import argparse
from .config import Settings
from .rag import ask


def main():
    p = argparse.ArgumentParser(description='Ask a question about indexed meetings')
    p.add_argument('question')
    p.add_argument('--project')
    p.add_argument('--department')
    p.add_argument('--latest', action='store_true')
    p.add_argument('--no-rag', action='store_true')
    a = p.parse_args()
    answer, sources, warnings = ask(Settings.load(), a.question, project=a.project, department=a.department, latest=a.latest, rag=not a.no_rag)
    print(answer)
    for r in sources:
        print(f"[{r['id']}] {r['meeting_date']} {r['title']} ({r['similarity']:.3f})")
    for w in warnings:
        print('WARNING:', w)

if __name__ == '__main__':
    main()
