import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import test_review_contracts as fixtures
import numpy as np

from chronoregnet._execution.execution import file_record, guarded_stage, mark_started, output_lock
from chronoregnet.circagrn.input_identity import cell_axis, verify_blocks, verify_handoff


class ExecutionContracts(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_other_process_cannot_acquire_live_lock(self):
        output = self.root / 'run'
        script = 'from chronoregnet._execution.execution import output_lock\nimport sys\nwith output_lock(sys.argv[1]): print("acquired")'
        with output_lock(output):
            result = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', script, str(output)],
                                    capture_output=True, text=True, encoding='utf-8', timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Another writer', result.stderr)
        with output_lock(output):
            pass

    def test_os_releases_lock_when_owner_exits_abruptly(self):
        output = self.root / 'run'
        script = 'from chronoregnet._execution.execution import output_lock\nimport os,sys\nwith output_lock(sys.argv[1]): os._exit(7)'
        result = subprocess.run([sys.executable, '-B', '-c', script, str(output)], timeout=30)
        self.assertEqual(result.returncode, 7)
        with output_lock(output):
            pass

    def test_rejected_request_does_not_modify_previous_output(self):
        output = self.root / 'run'
        output.mkdir()
        marker = output / 'accepted.txt'
        marker.write_text('accepted', encoding='utf-8')

        @guarded_stage('output', 'Rejected input')
        def rejected(output):
            raise ValueError('Input identity mismatch')

        with self.assertRaises(ValueError):
            rejected(output)
        self.assertEqual(list(output.iterdir()), [marker])

    def test_started_failure_keeps_numeric_record_and_complete_visual_bundle(self):
        output = self.root / 'run'

        @guarded_stage('output', 'Synthetic failure fixture')
        def interrupted(output):
            output.mkdir()
            mark_started(output)
            (output / 'training_log.jsonl').write_text('{"epoch":1,"global_transition_nll":0.5}\n', encoding='utf-8')
            raise RuntimeError('Injected failure after one recorded epoch')

        with self.assertRaisesRegex(RuntimeError, 'Injected'):
            interrupted(output)
        visual = next((output / 'failures').glob('*/visualization'))
        for name in ('checkpoint_figure.png', 'checkpoint_figure.svg', 'source_data.csv',
                     'figure_manifest.json', 'visual_qa_report.json', 'decision.md'):
            self.assertTrue((visual / name).is_file(), name)
        manifest = json.loads((visual / 'figure_manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['decision'], 'FAIL')
        self.assertIn('0.5', (visual / 'source_data.csv').read_text(encoding='utf-8'))

    def test_module_a_failure_does_not_claim_completion(self):
        x, genes, library = [self.root / name for name in ('x.npy', 'genes.npy', 'library.npy')]
        np.save(x, np.ones((4, 2)))
        np.save(genes, np.array(['a', 'b']))
        np.save(library, np.ones(4))
        output = self.root / 'module_a'
        with patch.object(fixtures.module_a, 'fit_technical', side_effect=RuntimeError('Injected linear fit failure')):
            with self.assertRaises(RuntimeError):
                fixtures.module_a.run_module_a(x, genes, output, library)
        self.assertFalse((output / 'module_a_meta.json').exists())
        self.assertEqual(len(list((output / 'failures').glob('*/visualization/decision.md'))), 1)

    def test_module_a_cli_does_not_precreate_or_change_existing_outputs(self):
        x, genes, library = [self.root / name for name in ('x.npy', 'genes.npy', 'library.npy')]
        np.save(x, np.ones((4, 2)))
        np.save(genes, np.array(['a', 'b']))
        np.save(library, np.ones(4))
        output = self.root / 'module_a'
        command = ['module_a', '--rna_expression', str(x), '--gene_names', str(genes),
                   '--log_library_size', str(library), '--out_dir', str(output)]
        with patch.object(sys, 'argv', command), contextlib.redirect_stdout(io.StringIO()):
            fixtures.module_a.main()
        before = {p.relative_to(output): p.read_bytes() for p in output.rglob('*') if p.is_file()}
        with patch.object(sys, 'argv', command), self.assertRaises(FileExistsError):
            fixtures.module_a.main()
        self.assertEqual(before, {p.relative_to(output): p.read_bytes() for p in output.rglob('*') if p.is_file()})

    def test_export_rejects_invalid_rate_before_creating_output(self):
        fixture = fixtures.ModelRecovery()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fit = self.root / 'fit'
        fixture.fit(fit, 1)
        metadata = self.root / 'unit.json'
        metadata.write_text('{"cell_type":"fixture","condition":"synthetic"}', encoding='utf-8')
        output = self.root / 'export'
        args = argparse.Namespace(parameters=fit / 'sde_parameters.npz', skeleton=fixture.skeleton,
             unit_metadata=metadata, output_dir=output, score_type='dictys_rms',
             sparsity_rates=[.01, float('nan')], curve_sparsity_rate=.01)
        with self.assertRaisesRegex(ValueError, 'sparsity rates'):
            fixtures.export_edges.export(args)
        self.assertFalse(output.exists())


class CellAndBlockContracts(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.ids = np.array(['fixture-a', 'fixture-b', 'fixture-c', 'fixture-d'])

    def test_positional_missing_and_duplicate_ids_are_rejected(self):
        for values in (np.arange(4), np.array(['a', 'a']), np.array(['a', '']), np.array([None], dtype=object)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                cell_axis(values)

    def test_disjoint_blocks_retain_explicit_scientific_limit(self):
        members = self.ids[:, None]
        report = verify_blocks(self.ids, members, [0, 0, 1, 1], self.ids)
        self.assertEqual(report['shared_sources_across_blocks'], 0)
        self.assertIn('does not establish independent biological', report['interpretation'])

    def test_shared_knn_members_across_blocks_are_rejected(self):
        members = np.column_stack([self.ids, self.ids[[1, 2, 3, 0]]])
        with self.assertRaisesRegex(ValueError, 'across bootstrap blocks'):
            verify_blocks(self.ids, members, [0, 0, 1, 1], self.ids)

    def test_one_block_and_permuted_block_axis_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'at least two'):
            verify_blocks(self.ids, self.ids[:, None], [0] * 4, self.ids)
        with self.assertRaisesRegex(ValueError, 'cell IDs differ'):
            verify_blocks(self.ids, self.ids[:, None], [0, 0, 1, 1], self.ids[::-1])

    def handoff(self):
        ids = self.root / 'cell_id.npy'
        np.save(ids, self.ids)
        np.save(self.root / 'knn_neighbor_idx.npy', np.array([[1], [0], [3], [2]]))
        x = self.root / 'expr_final.npy'
        np.save(x, np.ones((4, 2)))
        manifest = self.root / 'transfer_manifest.json'
        manifest.write_text(json.dumps(dict(status='PASS', files={p.name: file_record(p) for p in self.root.glob('*.npy')})), encoding='utf-8')
        return argparse.Namespace(transfer_manifest=manifest, cell_ids=ids, rna_expression=x)

    def test_registered_handoff_retains_real_ids_and_filtered_members(self):
        args = self.handoff()
        ids, members, report = verify_handoff(args, 2, np.array([True, False, True, False]))
        np.testing.assert_array_equal(ids, self.ids[[0, 2]])
        np.testing.assert_array_equal(members, np.array([['fixture-a', 'fixture-b'], ['fixture-c', 'fixture-d']]))
        self.assertEqual(report['status'], 'PASS')

    def test_changed_phase_or_ids_cannot_reuse_registered_handoff(self):
        args = self.handoff()
        np.save(args.cell_ids, self.ids[::-1])
        with self.assertRaisesRegex(ValueError, 'content changed'):
            verify_handoff(args, 4, None)

    def test_historical_uppercase_digest_is_accepted_but_malformed_digest_is_not(self):
        args = self.handoff()
        manifest = json.loads(args.transfer_manifest.read_text())
        for record in manifest['files'].values():
            record['sha256'] = record['sha256'].upper()
        args.transfer_manifest.write_text(json.dumps(manifest), encoding='utf-8')
        ids, _, report = verify_handoff(args, 4, None)
        np.testing.assert_array_equal(ids, self.ids)
        self.assertEqual(report['status'], 'PASS')
        for value in ('not-a-digest', None, 42, 'F' * 63):
            manifest['files']['cell_id.npy']['sha256'] = value
            args.transfer_manifest.write_text(json.dumps(manifest), encoding='utf-8')
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'content changed'):
                verify_handoff(args, 4, None)

    def test_missing_manifest_is_not_replaced_with_positional_ids(self):
        with self.assertRaisesRegex(ValueError, 'do not synthesize'):
            verify_handoff(argparse.Namespace(), 4, None)

    def test_filter_cannot_be_ignored_when_expression_still_has_all_rows(self):
        args = self.handoff()
        with self.assertRaisesRegex(ValueError, 'keep mask'):
            verify_handoff(args, 4, np.array([True, False, True, False]))

    def test_registered_knn_cannot_repeat_the_center_or_a_neighbor(self):
        for neighbors in (np.arange(4)[:, None], np.array([[1, 1], [0, 0], [3, 3], [2, 2]])):
            args = self.handoff()
            path = self.root / 'knn_neighbor_idx.npy'
            np.save(path, neighbors)
            manifest = json.loads(args.transfer_manifest.read_text())
            manifest['files'][path.name] = file_record(path)
            args.transfer_manifest.write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'distinct neighbors'):
                verify_handoff(args, 4, None)


if __name__ == '__main__':
    fixtures.torch.set_num_threads(1)
    unittest.main()
