"""Build page-linked chunks from the six supplied FinBase handbooks."""
from pathlib import Path
import json
import re
import pdfplumber

ROOT = Path(__file__).parent
TOPICS = ['Fixed deposits & wealth', 'UPI & payments', 'Credit cards',
          'Savings accounts', 'Personal loans', 'KYC & security']


def clean(value):
    value = value.replace('(cid:127)', '').replace('**', '').strip()
    return re.sub(r'(?<![a-zA-Z])n(?=\d)', '₹', value)


def pages(path):
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            tables = page.find_tables()
            def outside(obj):
                return not any(t.bbox[1] <= (obj['top']+obj['bottom'])/2 <= t.bbox[3]
                               for t in tables)
            lines = [(l['top'], clean(l['text'])) for l in
                     page.filter(outside).extract_text_lines(return_chars=False)]
            for table in tables:
                rows = table.extract()
                # Retain headings alongside each table, including page continuations.
                lines.append((table.bbox[1], '\n'.join(' | '.join(
                    clean(c or '').replace('\n',' ') for c in row) for row in rows)))
            yield page.page_number, [s for _,s in sorted(lines) if s]
            page.close()


def extract(path, topic):
    heading = ''
    chunks = []
    for page, lines in pages(path):
        buf = []
        def flush():
            if buf and heading:
                body = ' '.join(buf).replace(' \n', '\n')
                chunks.append(dict(file=path.name, topic=topic, page=page,
                                   section=heading, text=body))
            buf.clear()
        for s in lines:
            if re.match(r'^(Section \d+(?:\.\d+)?:|\d+\.\d+ |Q\d{3}:)', s):
                flush()
                heading = s
            elif heading:
                if ' | ' in s:
                    flush()
                    rows = s.splitlines()
                    for i in range(1, max(2,len(rows)), 6):
                        buf.append('\n'.join([rows[0]]+rows[i:i+6]))
                        flush()
                else:
                    if len(' '.join(buf)) > 570 and buf[-1].endswith(('.',')')):
                        flush()
                    buf.append(s)
        flush()
    return chunks


if __name__ == '__main__':
    corpus = []
    for i, topic in enumerate(TOPICS,1):
        items = extract(ROOT/f'sample_{i}.pdf',topic)
        print(topic, len(items), items[-1]['page'], flush=True)
        corpus.extend(items)
    (ROOT/'corpus.json').write_text(json.dumps(corpus,ensure_ascii=False,indent=1),'utf8')

