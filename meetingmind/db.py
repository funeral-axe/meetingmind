from .config import ROOT
from .models import vector_literal


def connect(settings):
    import psycopg
    from psycopg.rows import dict_row
    return psycopg.connect(settings.database_url, row_factory=dict_row, connect_timeout=10)


def init_db(settings):
    with connect(settings) as conn:
        conn.execute((ROOT / 'db/schema.sql').read_text(encoding='utf-8'))


def save_meeting(settings, meeting, vectors, *, replace=True):
    from psycopg.types.json import Jsonb
    if len(vectors) != len(meeting['chunks']):
        raise ValueError('Chunk/vector count mismatch')
    with connect(settings) as conn:
        conn.execute('''INSERT INTO meetings(id,title,meeting_date,project,department,source_file,participants)
            VALUES (%s,%s,%s,%s,%s,%s,%s)''' + ('''
            ON CONFLICT(id) DO UPDATE SET title=EXCLUDED.title, meeting_date=EXCLUDED.meeting_date,
              project=EXCLUDED.project, department=EXCLUDED.department, source_file=EXCLUDED.source_file,
              participants=EXCLUDED.participants''' if replace else ''),
            (meeting['id'], meeting['title'], meeting['meeting_date'], meeting['project'],
             meeting['department'], meeting['source_file'], Jsonb(meeting['participants'])))
        conn.execute('DELETE FROM meeting_chunks WHERE meeting_id=%s', (meeting['id'],))
        with conn.cursor() as cur:
            cur.executemany('''INSERT INTO meeting_chunks(id,meeting_id,ordinal,speaker,content,embedding_model,embedding)
                 VALUES (%s,%s,%s,%s,%s,%s,%s::vector)''',
                 [(c['id'], meeting['id'], c['ordinal'], c['speaker'], c['content'],
                   settings.embed_model, vector_literal(v)) for c,v in zip(meeting['chunks'],vectors)])


def search(settings, vector, *, project=None, department=None, latest=False, top_k=None):
    """Exact cosine search with parameterized metadata filters. No model-generated SQL."""
    literal = vector_literal(vector)
    filters = ['c.embedding_model = %s']
    args = [settings.embed_model]
    for col, val in [('project', project), ('department', department)]:
        if val:
            filters.append(f'm.{col} = %s')
            args.append(val)
    if latest:
        date_filters = ['EXISTS (SELECT 1 FROM meeting_chunks x WHERE x.meeting_id = m2.id AND x.embedding_model = %s)']
        args.append(settings.embed_model)
        for col, val in [('project', project), ('department', department)]:
            if val:
                date_filters.append(f'm2.{col} = %s')
                args.append(val)
        filters.append('m.meeting_date = (SELECT max(m2.meeting_date) FROM meetings m2 WHERE ' + ' AND '.join(date_filters) + ')')
    sql = '''SELECT c.id, c.speaker, c.content, m.title, m.meeting_date, m.project,
                    m.department, m.source_file, m.participants, 1 - (c.embedding <=> %s::vector) AS similarity
             FROM meeting_chunks c JOIN meetings m ON c.meeting_id = m.id
             WHERE ''' + ' AND '.join(filters) + ' ORDER BY c.embedding <=> %s::vector, c.id LIMIT %s'
    with connect(settings) as conn:
        return conn.execute(sql, [literal, *args, literal, max(1, min(50, top_k if top_k is not None else settings.top_k))]).fetchall()


def inventory(settings):
    with connect(settings) as conn:
        count = conn.execute('''SELECT count(DISTINCT m.id) AS meetings, count(c.id) AS chunks
                  FROM meetings m JOIN meeting_chunks c ON m.id=c.meeting_id WHERE c.embedding_model=%s''',
                  (settings.embed_model,)).fetchone()
        rows = conn.execute('SELECT DISTINCT project, department FROM meetings ORDER BY project, department').fetchall()
    return count, rows
