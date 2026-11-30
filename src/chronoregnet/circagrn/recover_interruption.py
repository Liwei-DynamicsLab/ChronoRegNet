"""Preserve interrupted Module B records before an attended resume decision."""
from contextlib import ExitStack
import argparse
import json
from pathlib import Path
import shutil

from chronoregnet._execution.execution import file_record, output_lock
from chronoregnet._execution.failure import record_failure


def is_interrupted(output):
    output = Path(output)
    state = output / 'execution_state.json'
    if state.is_file():
        return json.loads(state.read_text(encoding='utf-8')).get('status') != 'COMPLETE'
    return not (output / 'model_meta.json').is_file()


def recover(output):
    output = Path(output).resolve()
    if not output.is_dir():
        raise FileNotFoundError(output)
    with ExitStack() as locks:
        if output.name == 'module_b' and output.parent.name.startswith('unit_'):
            locks.enter_context(output_lock(output.parent.parent))
            locks.enter_context(output_lock(output.parent / 'module_a'))
        locks.enter_context(output_lock(output))
        if not is_interrupted(output):
            raise ValueError('A completion record exists; do not classify this output as interrupted')
        names = ('config.json', 'training_log.jsonl', 'checkpoint_log.jsonl', 'latest.pt')
        if not all((output / name).is_file() for name in names):
            raise ValueError('Recovery requires config, training/checkpoint logs and latest.pt; keep partial records and use a new run otherwise')
        sources = {name: file_record(output / name) for name in names}
        marker = output / 'interruption_recovery.json'
        if marker.exists():
            previous = json.loads(marker.read_text(encoding='utf-8'))
            if sources == previous['sources']:
                raise FileExistsError('Recovery already recorded; inspect its evidence instead of replacing it')
        destination = record_failure(output, 'Stage2 Module B interruption',
            RuntimeError('The attempt ended without a completion record. Review retained measurements before resuming.'),
            code=file_record(Path(__file__)))
        for name in names:
            shutil.copy2(output / name, destination / name)
            if file_record(destination / name)['sha256'] != sources[name]['sha256']:
                raise RuntimeError('Recovery copy changed: ' + name)
        if marker.is_file():
            shutil.copy2(marker, destination / 'previous_recovery.json')
        png = destination / 'visualization/checkpoint_figure.png'
        manifest_path = png.with_name('figure_manifest.json')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['inputs'] = [file_record(destination / name) for name in names]
        manifest['recovery_code'] = file_record(Path(__file__))
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        record = dict(status='RECORDED_REVIEW_PENDING', evidence_dir=str(destination),
            sources=sources, png=file_record(png),
            scope='Interrupted attempt only; no inference about convergence or model performance')
        temporary = marker.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(record, indent=2), encoding='utf-8')
        temporary.replace(marker)
        return destination


def require_review(output):
    output = Path(output)
    marker = output / 'interruption_recovery.json'
    if not marker.is_file():
        raise ValueError('Interrupted fit requires chronoregnet-recover and attended visual review before resume')
    recovery = json.loads(marker.read_text(encoding='utf-8'))
    for name, expected in recovery['sources'].items():
        if file_record(output / name)['sha256'] != expected['sha256']:
            raise ValueError('Interrupted records changed after recovery: ' + name)
    evidence = Path(recovery['evidence_dir'])
    review_path = evidence / 'visualization/attended_review.json'
    if not review_path.is_file():
        raise ValueError('Attend the recovery figure and record attended_review.json before resume')
    review = json.loads(review_path.read_text(encoding='utf-8'))
    png_hash = file_record(evidence / 'visualization/checkpoint_figure.png')['sha256']
    if (review.get('review_status') != 'PASS' or review.get('png_sha256') != png_hash
            or recovery['png']['sha256'] != png_hash or review.get('resume_allowed') is not True):
        raise ValueError('Recovery figure review does not authorize this resume')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module-b-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    print(recover(args.module_b_dir))


if __name__ == '__main__':
    main()
