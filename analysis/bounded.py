"""Disk-backed, exact analysis storage. No benchmark imports or GPU operations."""
import json
import math
from pathlib import Path
import shutil
import sqlite3
import zlib
import tempfile
from collections import OrderedDict


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def pack(data, dictionary):
    compressor = zlib.compressobj(6, zdict=dictionary)
    return compressor.compress(data) + compressor.flush()


def unpack(data, dictionary):
    decoder = zlib.decompressobj(zdict=dictionary)
    raw = decoder.decompress(data)
    if not decoder.eof:
        raise ValueError('truncated compressed working record')
    return raw


class Store:
    def __init__(self, path):
        self.temporary = None
        self.path = Path(path)
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA cache_size=-4096')
        self.db.execute('PRAGMA temp_store=FILE')
        self.db.execute('PRAGMA journal_mode=OFF')
        self.db.execute('PRAGMA mmap_size=0')
        # /tmp can be tmpfs: force SQLite external sorts onto the workspace disk.
        sort_directory = Path(__file__).resolve().parents[1] / 'results/analysis-tooling/bounded-memory'
        sort_directory.mkdir(parents=True, exist_ok=True)
        self.db.execute("PRAGMA temp_store_directory='" + str(sort_directory).replace("'", "''") + "'")
        self.next_table = 0
        self.writes = 0
        self.minimum_free_bytes = shutil.disk_usage(self.path.parent).free
        self.peak_database_bytes = 0
        # Reserve room for external sorting and staged compressed exports as well.
        budget = self.minimum_free_bytes - 2 * 1024**3 - 128 * 1024**2
        if budget <= 0:
            self.db.close()
            raise ValueError('less than 2 GiB plus 128 MiB spool reserve free')
        page_size = self.db.execute('PRAGMA page_size').fetchone()[0]
        self.db.execute('PRAGMA max_page_count=' + str(budget // page_size))
        self.db.execute('CREATE TABLE record_dictionaries (name TEXT, start INTEGER, data BLOB, PRIMARY KEY(name,start))')
        self.dictionary_cache = OrderedDict()

    def record_dictionary(self, name, start, initial=None):
        """Fixed per-partition dictionary; at most 64 * 32 KiB retained in RAM."""
        key = (name, start)
        if key in self.dictionary_cache:
            self.dictionary_cache.move_to_end(key)
            return self.dictionary_cache[key]
        if initial is not None:
            dictionary = initial[-32768:]
            self.db.execute('INSERT INTO record_dictionaries VALUES (?,?,?)',
                            (name, start, zlib.compress(dictionary, 1)))
        else:
            row = self.db.execute('SELECT data FROM record_dictionaries WHERE name=? AND start=?', key).fetchone()
            if row is None:
                return b''
            dictionary = zlib.decompress(row[0])
        self.dictionary_cache[key] = dictionary
        if len(self.dictionary_cache) > 64:
            self.dictionary_cache.popitem(last=False)
        return dictionary

    def guard(self):
        free = shutil.disk_usage(self.path.parent).free
        self.minimum_free_bytes = min(self.minimum_free_bytes, free)
        self.peak_database_bytes = max(self.peak_database_bytes, self.path.stat().st_size)
        if free < 2 * 1024**3 + 64 * 1024**2:
            raise ValueError('less than 2 GiB plus 64 MiB reserve free during spool')

    def records(self):
        self.next_table += 1
        return Records(self, 'records' + str(self.next_table))

    @classmethod
    def owned(cls, parent):
        parent = Path(parent) / 'bounded-memory'
        parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='.analysis-owned-', dir=parent)
        store = cls(Path(temporary.name) / 'working.sqlite')
        store.temporary = temporary
        return store

    def close(self):
        self.db.close()
        if self.temporary is not None:
            self.temporary.cleanup()
            self.temporary = None

    def __del__(self):
        if getattr(self, 'temporary', None) is not None:
            self.close()


class Records:
    def __init__(self, store, name):
        self.store, self.name, self.n = store, name, 0
        self.dictionary_start = 0
        store.db.execute(f'CREATE TABLE {name} (seq INTEGER PRIMARY KEY, data BLOB, pairkey TEXT, dictionary INTEGER)')

    def partition(self):
        """Start an independently decodable compression partition at the next row."""
        self.dictionary_start = self.n

    def append(self, row):
        pairkey = None
        if (row.get('kind') in {'measurement', 'particle_summary', 'page_read'}
                and not row.get('warmup_trace')):
            pairkey = encode([row.get(k) for k in ('kind', 'repeat', 'frame', 'request')])
        raw = encode(row).encode()
        dictionary = self.store.record_dictionary(self.name, self.dictionary_start,
                                                   raw if self.n == self.dictionary_start else None)
        self.store.db.execute(f'INSERT INTO {self.name} VALUES (?,?,?,?)',
                              (self.n, pack(raw, dictionary), pairkey, self.dictionary_start))
        self.n += 1
        self.store.writes += 1
        if self.store.writes % 1024 == 0:
            self.store.guard()

    def __len__(self):
        return self.n

    def __iter__(self):
        for data, start in self.store.db.execute(f'SELECT data,dictionary FROM {self.name} ORDER BY seq'):
            yield json.loads(unpack(data, self.store.record_dictionary(self.name, start)))

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.n)
            if step != 1:
                raise ValueError('unsupported disk slice')
            return View(self, start, stop)
        if key < 0:
            key += self.n
        row = self.store.db.execute(f'SELECT data,dictionary FROM {self.name} WHERE seq=?', (key,)).fetchone()
        if row is None:
            raise IndexError(key)
        return StoredRow(self, key, row[1], json.loads(unpack(row[0], self.store.record_dictionary(self.name, row[1]))))

    def paired(self):
        self.store.db.execute(f'CREATE INDEX IF NOT EXISTS {self.name}_pair ON {self.name}(pairkey)')
        for key, data, start in self.store.db.execute(f'SELECT pairkey,data,dictionary FROM {self.name} WHERE pairkey IS NOT NULL ORDER BY pairkey'):
            yield key, json.loads(unpack(data, self.store.record_dictionary(self.name, start)))

    def drop(self):
        self.store.db.execute(f'DROP TABLE {self.name}')
        self.store.db.execute('DELETE FROM record_dictionaries WHERE name=?', (self.name,))
        for key in list(self.store.dictionary_cache):
            if key[0] == self.name:
                del self.store.dictionary_cache[key]


class StoredRow(dict):
    """Compatibility for callers adjusting a scalar in a loaded fixture row."""
    def __init__(self, records, seq, dictionary_start, value):
        super().__init__(value)
        self.records, self.seq = records, seq
        self.dictionary_start = dictionary_start

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.records.store.db.execute(f'UPDATE {self.records.name} SET data=? WHERE seq=?',
                                     (pack(encode(self).encode(), self.records.store.record_dictionary(self.records.name, self.dictionary_start)), self.seq))


class View:
    def __init__(self, rows, start, stop):
        self.rows, self.start, self.stop = rows, start, stop

    def __len__(self):
        return max(0, self.stop - self.start)

    def __iter__(self):
        for data, start in self.rows.store.db.execute(
                f'SELECT data,dictionary FROM {self.rows.name} WHERE seq>=? AND seq<? ORDER BY seq',
                (self.start, self.stop)):
            yield json.loads(unpack(data, self.rows.store.record_dictionary(self.rows.name, start)))


class Numbers:
    """One task's numeric working set; medians use SQLite's disk sort, no approximation."""
    def __init__(self, store):
        self.store = store
        store.next_table += 1
        self.name = 'numbers' + str(store.next_table)
        store.db.execute(f'CREATE TABLE {self.name} (g INTEGER, metric TEXT, seq INTEGER, value REAL, count TEXT, elapsed TEXT)')
        store.db.execute(f'CREATE TABLE {self.name}_keys (id INTEGER PRIMARY KEY, key TEXT UNIQUE)')
        self.key_cache = OrderedDict()
        self.n = 0

    def key_id(self, group):
        if group in self.key_cache:
            self.key_cache.move_to_end(group)
            return self.key_cache[group]
        self.store.db.execute(f'INSERT OR IGNORE INTO {self.name}_keys(key) VALUES (?)', (group,))
        result = self.store.db.execute(f'SELECT id FROM {self.name}_keys WHERE key=?', (group,)).fetchone()[0]
        self.key_cache[group] = result
        if len(self.key_cache) > 1024:
            self.key_cache.popitem(last=False)
        return result

    def append(self, group, metric, value, count=None, elapsed=None):
        self.store.db.execute(f'INSERT INTO {self.name} VALUES (?,?,?,?,?,?)',
                              (self.key_id(group), metric, self.n, value, encode(count), encode(elapsed)))
        self.n += 1
        self.store.writes += 1
        if self.store.writes % 4096 == 0:
            self.store.guard()

    def index(self):
        self.store.guard()
        self.store.db.execute(f'CREATE INDEX {self.name}_groups ON {self.name}(g,metric,seq)')

    def groups(self):
        # The unique key index already supplies lexical order. Sorting the joined
        # groups expands each long dimension key once per metric into scratch.
        # Stream keys instead; the (g,metric,seq) index supplies each inner group.
        for group, key in self.store.db.execute(f'SELECT id,key FROM {self.name}_keys ORDER BY key'):
            for metric, n in self.store.db.execute(
                    f'SELECT metric,count(*) FROM {self.name} WHERE g=? GROUP BY metric ORDER BY metric', (group,)):
                yield key, metric, n

    def values(self, group, metric, field='value'):
        assert field in {'value', 'count', 'elapsed'}
        for (v,) in self.store.db.execute(f'SELECT {field} FROM {self.name} WHERE g=? AND metric=? ORDER BY seq', (self.key_id(group), metric)):
            yield json.loads(v) if field != 'value' else v

    def quantile(self, group, metric, n, p):
        a = (n - 1) * p
        i, j = int(a), min(int(a) + 1, n - 1)
        values = [r[0] for r in self.store.db.execute(
            f'SELECT value FROM {self.name} WHERE g=? AND metric=? ORDER BY value LIMIT ? OFFSET ?',
            (self.key_id(group), metric, j - i + 1, i))]
        return values[0] + (values[-1] - values[0]) * (a - i)

    def median(self, group, metric, n):
        # statistics.median averages the middle pair (rather than interpolating).
        values = [r[0] for r in self.store.db.execute(
            f'SELECT value FROM {self.name} WHERE g=? AND metric=? ORDER BY value LIMIT ? OFFSET ?',
            (self.key_id(group), metric, 2 if n % 2 == 0 else 1, (n - 1) // 2))]
        return values[0] if n % 2 else (values[0] + values[1]) / 2

    def describe(self, group, metric, n):
        lo, hi = self.store.db.execute(f'SELECT min(value),max(value) FROM {self.name} WHERE g=? AND metric=?', (self.key_id(group), metric)).fetchone()
        return dict(median=self.median(group, metric, n), min=lo, max=hi,
                    q1=self.quantile(group, metric, n, .25), q3=self.quantile(group, metric, n, .75), n_repeats=n)

    def drop(self):
        self.store.db.execute(f'DROP TABLE {self.name}')
        self.store.db.execute(f'DROP TABLE {self.name}_keys')
        self.key_cache.clear()


def compact(row):
    """Validate before calling. Keep scalar diagnostics; original compressed raw is untouched."""
    if 'affected_old_sizes' in row:
        row = dict(row)
        values = row.pop('affected_old_sizes')
        if isinstance(values, list):
            row['affected_old_sizes_metadata'] = dict(count=len(values), min=min(values) if values else None,
                                                     max=max(values) if values else None, sum=sum(values))
        else:
            # Preserve unexpected types for the existing validation contract.
            row['affected_old_sizes'] = values
    return row


def aggregate(campaigns, store, api, release_rows=False):
    import ast
    repeats, summary, trajectory = (store.records() for _ in range(3))
    for c in campaigns:
        for records in (repeats, summary, trajectory):
            records.partition()
        numbers, across, tracks = (Numbers(store) for _ in range(3))
        for r in c['rows']:
            if r.get('kind') not in api.TIMED - api.WARM - {'calibration'} or r.get('warmup_trace'):
                continue
            dk = api.canonical(api.dimensions(r))
            g = encode([dk, r['repeat']])
            numbers.append(g, '__rows', 0)
            for metric, value in api.metrics(r).items():
                rate = metric.endswith('_per_s')
                numbers.append(g, metric, value, r[metric[:-6]] if rate else None,
                               r['caller_ms'] if rate else None)
                if r['command'] in api.SEQUENCES and metric in {'caller_ms','preparation_ms','occupancy','delta','repair_fraction','affected_old_blocks','components','h2d_bytes','d2h_bytes'}:
                    tracks.append(str((dk, r['frame'], r.get('iteration'), metric)), '', value)
        numbers.index()
        tracks.index()
        for g, metric, n in numbers.groups():
            if metric == '__rows':
                continue
            expected = store.db.execute(f'SELECT count(*) FROM {numbers.name} WHERE g=? AND metric=?', (numbers.key_id(g), '__rows')).fetchone()[0]
            api.require(n == expected, 'inconsistent telemetry field within repeat: ' + metric)
            dk, rep = json.loads(g)
            total = sum(numbers.values(g, metric))
            mean = math.fsum(numbers.values(g, metric)) / n
            if metric.endswith('_per_s'):
                mean = sum(numbers.values(g, metric, 'count')) * 1000 / sum(numbers.values(g, metric, 'elapsed'))
            lo, hi = store.db.execute(f'SELECT min(value),max(value) FROM {numbers.name} WHERE g=? AND metric=?', (numbers.key_id(g), metric)).fetchone()
            obj = dict(task=c['id'], task_id=c['task']['id'], command=c['task']['command'],
                       dimensions=json.loads(dk), metric=metric, repeat=rep, n_frames_or_requests=n,
                       mean=mean, sum=total, within_sequence_min=lo, within_sequence_max=hi,
                       within_sequence_median=numbers.median(g, metric, n))
            repeats.append(obj)
            for reducer in ['mean','sum','within_sequence_max']:
                across.append(dk, encode([metric, reducer]), obj[reducer])
        # These samples are no longer read. Reuse their pages for final records
        # instead of retaining both representations until the end of the task.
        numbers.drop()
        across.index()
        for dk, encoded, n in across.groups():
            metric, reducer = json.loads(encoded)
            description = {'mean':'mean (count/time for throughput)', 'sum':'sum', 'within_sequence_max':'maximum'}[reducer]
            summary.append(dict(task=c['id'], task_id=c['task']['id'], command=c['task']['command'],
                                dimensions=json.loads(dk), metric=metric, repeat_aggregate=reducer,
                                aggregation=description+' per repeat within phase, median/range/linear IQR across independent repeats',
                                **across.describe(dk, encoded, n), summary_id='S'+str(len(summary))))
        across.drop()
        for key, metric, n in tracks.groups():
            dk, frame, iteration, metric_name = ast.literal_eval(key)
            trajectory.append(dict(task=c['id'], task_id=c['task']['id'], command=c['task']['command'],
                                   dimensions=json.loads(dk), frame=frame, iteration=iteration, metric=metric_name,
                                   aggregation='matched frame across repeats; trajectory, not experimental uncertainty',
                                   **tracks.describe(key, metric, n), trajectory_id='T'+str(len(trajectory))))
        tracks.drop()
        if release_rows and isinstance(c['rows'], Records):
            # Pairing has already finished in the CLI. Keep only source positions
            # needed by auxiliary exports; originals remain hashed and untouched.
            positions = store.records()
            for seq, row in enumerate(c['rows']):
                if row.get('kind') in api.AUX | api.WARM | {'calibration'} or row.get('warmup_trace'):
                    positions.append({'seq': seq})
            c['auxiliary_positions'] = positions
            c['rows'].drop()
        store.db.commit()
        store.guard()
    return repeats, summary, trajectory
