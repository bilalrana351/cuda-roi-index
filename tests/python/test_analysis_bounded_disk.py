"""Regression for full-campaign SQLite exhaustion from repeated record metadata."""
import sqlite3
import tempfile
import zlib
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from test_analysis import ROOT, a, fixture


class BoundedDisk(TestCase):
    def test_exact_records_fit_page_budget_that_rejects_r3_encoding(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'results/analysis-tooling') as d:
            _, _, rows, _ = fixture(Path(d)/'fixture')
            base = dict(rows[1], task='/retained/frozen/campaign/task',
                        dimensions=a.dimensions(rows[1]), metric='caller_ms',
                        aggregation='mean per repeat within phase; exact median/range/linear IQR across independent repeats')

            def row(i):
                return dict(base, repeat=i % 3, frame=i, caller_ms=i / 7,
                            mean=i / 13, sum=i / 17, summary_id='S'+str(i))

            # Keep both production reserves. Simulate only a 512 KiB database
            # allowance above them; the real filesystem has more free space.
            allowance = 512 * 1024
            free = 2 * 1024**3 + 128 * 1024**2 + allowance
            usage = a.shutil.disk_usage(d)._replace(free=free)
            with patch.object(a.bounded.shutil, 'disk_usage', return_value=usage):
                store = a.bounded.Store(Path(d)/'dictionary.sqlite')
                try:
                    records = store.records()
                    for i in range(3000):
                        records.append(row(i))
                    store.db.commit()
                    store.guard()
                    self.assertLessEqual(store.path.stat().st_size, allowance)
                    self.assertEqual(len(records), 3000)
                    for i, actual in enumerate(records):
                        self.assertEqual(actual, row(i))
                    self.assertEqual(list(records[2997:]), [row(i) for i in range(2997, 3000)])
                    self.assertEqual(records[-1], row(2999))
                    paired = list(records.paired())
                    self.assertEqual(len(paired), 3000)
                    self.assertEqual(sorted(x['frame'] for _, x in paired), list(range(3000)))
                finally:
                    store.close()
            legacy = sqlite3.connect(Path(d)/'r3.sqlite')
            try:
                legacy.execute('PRAGMA journal_mode=OFF')
                legacy.execute('PRAGMA max_page_count='+str(allowance // 4096))
                legacy.execute('CREATE TABLE records (seq INTEGER PRIMARY KEY, data BLOB, pairkey TEXT)')
                with self.assertRaisesRegex(sqlite3.OperationalError, 'full'):
                    for i in range(3000):
                        r = row(i)
                        legacy.execute('INSERT INTO records VALUES (?,?,?)',
                                       (i, zlib.compress(a.bounded.encode(r).encode(), 1),
                                        a.bounded.encode([r.get(k) for k in ('kind','repeat','frame','request')])))
            finally:
                legacy.close()

    def test_dictionary_cache_eviction_random_access_pairing_and_scalar_update(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'results/analysis-tooling') as d:
            store = a.bounded.Store(Path(d)/'work.sqlite')
            try:
                records = store.records()
                for i in range(70):
                    records.partition()
                    records.append(dict(kind='measurement', repeat=0, frame=i,
                                        caller_ms=i, task='task-'+str(i), metadata='x'*40000))
                self.assertEqual(len(store.dictionary_cache), 64)
                self.assertTrue(all(len(x) <= 32768 for x in store.dictionary_cache.values()))
                records[0]['caller_ms'] = 42
                self.assertEqual(records[0]['caller_ms'], 42)
                self.assertEqual(list(records)[0]['metadata'], 'x'*40000)
                paired = {row['frame']:row for _, row in records.paired()}
                self.assertEqual(paired[0], records[0])
                for i, row in enumerate(records):
                    self.assertEqual(row['task'], 'task-'+str(i))
                    self.assertEqual(records[i], row)
                self.assertEqual([r['frame'] for r in records[30:34]], list(range(30,34)))
                empty = store.records()
                self.assertEqual(list(empty), [])
                self.assertEqual(list(empty.paired()), [])
            finally:
                store.close()

    def test_release_raw_spool_preserves_original_auxiliary_vectors(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'results/analysis-tooling') as d:
            campaign = Path(d)/'fixture'
            task, _, rows, config = fixture(campaign)
            for row in rows:
                if row.get('kind') == 'warmup':
                    row['affected_old_sizes'] = [1, 2, 9] * 100
            from test_analysis import save
            save(campaign, task, rows)
            store = a.bounded.Store(Path(d)/'work.sqlite')
            try:
                campaigns, audit = a.load_campaign(campaign, config, store=store)
                self.assertTrue(audit['complete'])
                expected = list(a.Auxiliary(campaigns))
                raw_table = campaigns[0]['rows'].name
                a.paired_ratios(campaigns, store)
                a.aggregate(campaigns, store, release_rows=True)
                self.assertIsNone(store.db.execute('SELECT name FROM sqlite_master WHERE name=?', (raw_table,)).fetchone())
                self.assertFalse(store.db.execute('SELECT 1 FROM record_dictionaries WHERE name=?', (raw_table,)).fetchone())
                self.assertEqual(list(a.Auxiliary(campaigns)), expected)
                self.assertEqual(len(next(r for r in expected if r['kind']=='warmup')['affected_old_sizes']), 300)
            finally:
                store.close()

    def test_truncated_dictionary_record_fails_closed(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'results/analysis-tooling') as d:
            store = a.bounded.Store(Path(d)/'work.sqlite')
            try:
                records = store.records()
                records.append({'kind':'teardown','caller_ms':1})
                data = store.db.execute(f'SELECT data FROM {records.name}').fetchone()[0]
                store.db.execute(f'UPDATE {records.name} SET data=?', (data[:-2],))
                with self.assertRaisesRegex(ValueError, 'truncated'):
                    list(records)
            finally:
                store.close()
