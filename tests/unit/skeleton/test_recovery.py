import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from chronoregnet.skeleton import builder, fimo
from chronoregnet.skeleton.config import load_config
from chronoregnet.skeleton.util import file_record
from .test_input_guards import valid_config


class FimoRecovery(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.files = []
        for name, text in [('motifs.meme', 'MEME version 4\nMOTIF m1 TF1\n'),
                           ('peaks.fa', '>p1\nACGT\n'), ('peaks.bed', 'chr1\t0\t4\tp1\n'),
                           ('genome.fa', '>chr1\nACGT\n'), ('genome.fa.fai', 'chr1\t4\n')]:
            path = self.root / name
            path.write_text(text, encoding='utf-8')
            self.files.append(path)
        self.exe = self.root / 'fimo'
        self.exe.write_text('mock executable', encoding='utf-8')
        self.lookup = patch.object(fimo.shutil, 'which', return_value=str(self.exe))
        self.lookup.start()
        self.addCleanup(self.lookup.stop)
        self.runner = patch.object(fimo.subprocess, 'run', side_effect=self.scan)
        self.mock_run = self.runner.start()
        self.addCleanup(self.runner.stop)

    def scan(self, command, *, stdout, **kwargs):
        stdout.write('motif_id\tsequence_name\tp-value\nm1\tp1\t0.00001\n')
        return subprocess.CompletedProcess(command, 0, stderr='')

    def run_scan(self, **kwargs):
        options = dict(fimo='fimo', prescan_pvalue=.001, motifs_per_chunk=1, retries=2)
        options.update(kwargs)
        return fimo.run_fimo(*self.files, self.root, **options)

    def test_verified_cache_skips_execution(self):
        first, manifest = self.run_scan()
        second, _ = self.run_scan()
        self.assertEqual(first, second)
        self.assertEqual(self.mock_run.call_count, 1)
        self.assertEqual(manifest['signature_version'], 2)

    def test_same_length_corruption_is_rejected(self):
        outputs, _ = self.run_scan()
        outputs[0].write_text(outputs[0].read_text().replace('0.00001', '0.00002'), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            self.run_scan()
        self.assertEqual(self.mock_run.call_count, 1)

    def test_registered_missing_output_is_rejected(self):
        outputs, _ = self.run_scan()
        outputs[0].unlink()
        with self.assertRaisesRegex(ValueError, 'integrity'):
            self.run_scan()

    def test_uncommitted_output_is_recomputed(self):
        outputs, _ = self.run_scan()
        outputs[0].with_suffix('.done.json').unlink()
        self.run_scan()
        self.assertEqual(self.mock_run.call_count, 2)

    def test_peak_sequence_and_tool_changes_make_new_cache(self):
        first, _ = self.run_scan()
        self.files[1].write_text('>p1\nTGCA\n', encoding='utf-8')
        second, _ = self.run_scan()
        self.exe.write_text('another executable', encoding='utf-8')
        third, _ = self.run_scan()
        self.assertEqual(len({first[0].parent, second[0].parent, third[0].parent}), 3)
        self.assertTrue(first[0].is_file())

    def test_failed_attempt_has_no_committed_marker(self):
        self.mock_run.side_effect = lambda command, **kwargs: subprocess.CompletedProcess(command, 1, stderr='failure')
        with self.assertRaises(RuntimeError):
            self.run_scan()
        self.assertFalse(list(self.root.rglob('*.done.json')))
        self.assertFalse(list(self.root.rglob('*.tmp')))

    def test_invalid_scan_parameters_fail_before_execution(self):
        for options in ({'prescan_pvalue': float('nan')}, {'motifs_per_chunk': True},
                        {'motifs_per_chunk': 1.5}, {'retries': 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.run_scan(**options)
        self.assertFalse(self.mock_run.called)

    def test_parser_rejects_truncation_and_missing_header(self):
        path = self.root / 'bad.tsv'
        for text in ('nonsense\n', 'motif_id\tsequence_name\tp-value\nm1\tp1\n'):
            path.write_text(text, encoding='utf-8')
            with self.assertRaises(ValueError):
                list(fimo._fimo_rows(path))


class BuildRecovery(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config_path = self.root / 'config.json'
        self.payload = valid_config()
        self.config_path.write_text(json.dumps(self.payload), encoding='utf-8')
        self.config = load_config(self.config_path)
        self.config.output_dir.mkdir()
        self.records = {'config': file_record(self.config_path)}
        self.marker = self.config.output_dir / 'RUNNING.json'
        self.marker.write_text(json.dumps(dict(run_id=self.config.run_id, status='RUNNING',
                               resume_identity=builder._resume_identity(self.records))), encoding='utf-8')

    def test_identical_input_and_code_can_resume(self):
        builder.validate_resume(self.config, self.records)

    def test_timestamp_alone_does_not_change_identity(self):
        self.records['config']['mtime_ns'] += 1
        builder.validate_resume(self.config, self.records)

    def test_changed_input_content_cannot_resume(self):
        self.records['config']['sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'identity'):
            builder.validate_resume(self.config, self.records)

    def test_changed_code_and_old_markers_cannot_resume(self):
        saved = json.loads(self.marker.read_text())
        saved['resume_identity']['code']['builder.py'] = 'old'
        self.marker.write_text(json.dumps(saved), encoding='utf-8')
        with self.assertRaises(ValueError):
            builder.validate_resume(self.config, self.records)
        saved.pop('resume_identity')
        self.marker.write_text(json.dumps(saved), encoding='utf-8')
        with self.assertRaises(ValueError):
            builder.validate_resume(self.config, self.records)

    def test_completed_marker_blocks_direct_build(self):
        (self.config.output_dir / 'COMPLETED.json').write_text('{}', encoding='utf-8')
        with patch.object(builder, '_input_records', return_value=self.records), \
                patch.object(builder, 'build_context') as context, \
                self.assertRaises(FileExistsError):
            builder.build_skeleton(self.config, resume=True)
        context.assert_not_called()

    def test_scanner_configuration_rejects_coercions_and_inverted_thresholds(self):
        self.payload['prior']['provider'] = 'motif_scan'
        for scanner in ([], {'motifs_per_chunk': 1.2}, {'retries': True},
                        {'site_pvalue': .1, 'prescan_pvalue': .01}, {'logp_cap': float('inf')}):
            self.payload['prior']['scanner'] = scanner
            self.config_path.write_text(json.dumps(self.payload), encoding='utf-8')
            with self.subTest(scanner=scanner), self.assertRaises(ValueError):
                load_config(self.config_path)


if __name__ == '__main__':
    unittest.main()
