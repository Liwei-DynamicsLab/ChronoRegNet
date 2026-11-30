import csv
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import run_ordered_method_evaluation as controller


class ControllerResourceTests(unittest.TestCase):
    def summary(self, samples):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'samples.csv'
            with path.open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=controller.RESOURCE_FIELDS)
                writer.writeheader()
                for rss, cpu in samples:
                    writer.writerow(dict(process_tree_rss_bytes=rss, process_tree_cpu_percent=cpu,
                                         phase='fixture'))
            return controller._resource_summary(path)

    def test_unknown_is_not_zero(self):
        result = self.summary([('', '')])
        self.assertEqual(result['status'], 'FAIL_NO_VALID_MEMORY_SAMPLES')
        self.assertIsNone(result['peak_process_tree_rss_bytes'])
        self.assertIsNone(result['peak_process_tree_cpu_percent'])

    def test_observed_zero_remains_zero(self):
        result = self.summary([(12, 0)])
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['peak_process_tree_cpu_percent'], 0)

    def test_unknown_samples_excluded(self):
        result = self.summary([('', ''), (12, 2), (15, '')])
        self.assertEqual(result['peak_process_tree_rss_bytes'], 15)
        self.assertEqual(result['valid_rss_samples'], 2)
        self.assertEqual(result['valid_cpu_samples'], 1)

    def test_resource_failure_archives_existing_visualization(self):
        for prior_content in ('success', 'partial'):
            with self.subTest(prior_content=prior_content), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                output = root / 'output'
                visualization = output / 'visualization'
                visualization.mkdir(parents=True)
                prior_files = (
                    {
                        'decision.md': b'old PASS',
                        'visual_qa_report.json': b'{"technical_status":"PASS"}',
                        'figure_manifest.json': b'{"decision_supported":"PASS"}',
                        'checkpoint_figure.svg': b'old svg',
                        'checkpoint_figure.png': b'old png',
                        'source_data.csv': b'old source',
                    }
                    if prior_content == 'success'
                    else {'checkpoint_figure.svg': b'partial'}
                )
                for name, content in prior_files.items():
                    (visualization / name).write_bytes(content)
                resources = root / 'resource_samples.csv'
                with resources.open('w', newline='', encoding='utf-8') as handle:
                    csv.DictWriter(handle, fieldnames=controller.RESOURCE_FIELDS).writeheader()
                self.assertEqual(
                    controller._resource_summary(resources)['status'],
                    'FAIL_NO_VALID_MEMORY_SAMPLES',
                )
                palette = root / 'palette.json'
                palette.write_text(
                    '{"palette_version":"fixture","semantic":{"fail":"#B22222"}}',
                    encoding='utf-8',
                )

                figure = MagicMock()
                figure.savefig.side_effect = lambda path, **kwargs: path.write_bytes(b'fixture figure')
                axis = MagicMock()
                axis.spines = {'top': MagicMock(), 'right': MagicMock()}
                matplotlib = types.ModuleType('matplotlib')
                pyplot = types.ModuleType('matplotlib.pyplot')
                matplotlib.use = MagicMock()
                matplotlib.pyplot = pyplot
                pyplot.rcParams = {}
                pyplot.subplots = MagicMock(return_value=(figure, axis))
                pyplot.close = MagicMock()
                with patch.dict(sys.modules, {'matplotlib': matplotlib, 'matplotlib.pyplot': pyplot}):
                    controller._write_failure_visualization(
                        output=output,
                        resource_path=resources,
                        palette_path=palette,
                        reason='no valid resource samples',
                    )
                axis.set_xlim.assert_called_once_with(left=0.0)

                archived = output / 'diagnostics' / 'visualization_before_failure'
                for name, content in prior_files.items():
                    self.assertEqual((archived / name).read_bytes(), content)
                for name in (
                    'checkpoint_figure.svg', 'checkpoint_figure.png', 'source_data.csv',
                    'figure_manifest.json', 'visual_qa_report.json', 'decision.md',
                ):
                    self.assertTrue((visualization / name).is_file(), name)
                self.assertIn('FAIL', (visualization / 'decision.md').read_text(encoding='utf-8'))
                qa = json.loads((visualization / 'visual_qa_report.json').read_text(encoding='utf-8'))
                self.assertEqual(qa['technical_status'], 'FAIL')
                manifest = json.loads((visualization / 'figure_manifest.json').read_text(encoding='utf-8'))
                self.assertEqual(
                    manifest['archived_visualization'],
                    'diagnostics/visualization_before_failure',
                )
                self.assertIn('technical checks', manifest['scientific_claim'])
                self.assertEqual(
                    manifest['outputs'], ['checkpoint_figure.svg', 'checkpoint_figure.png']
                )


if __name__ == '__main__':
    unittest.main()
