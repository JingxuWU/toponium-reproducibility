"""Regenerate the manuscript results and validate them against the archive."""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / 'reference'
STAGES = ('production', 'theory', 'offshell', 'shape_analysis', 'rate_geometry',
          'checks', 'review_checks')
RESULT_RTOL = 1e-5
RESULT_ATOL = 1e-8
GRID_RTOL = 3e-5
GRID_ATOL = 2e-5


def verify_archive():
    manifest = {}
    for line in (ROOT / 'MANIFEST.sha256').read_text(encoding='ascii').splitlines():
        digest, name = line.split('  ', 1)
        if name in manifest:
            raise ValueError(f'Duplicate manifest entry: {name}')
        manifest[name] = digest

    archived = {path.relative_to(ROOT).as_posix()
                for folder in (ROOT / 'data', REFERENCE)
                for path in folder.rglob('*') if path.is_file()}
    if archived != manifest.keys():
        raise ValueError(f'Archive file list differs: {sorted(archived ^ manifest.keys())}')
    for name, expected in manifest.items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Archive SHA-256 mismatch: {name}')

    inputs = ROOT / 'data' / 'hepdata'
    provenance = json.loads((inputs / 'public_tables_sha256.json').read_text(encoding='ascii'))
    if set(provenance) != {f't{n}.csv' for n in (6, 7, 8, 9)}:
        raise ValueError('Expected the four original HEPData table hashes')
    for name, expected in provenance.items():
        if manifest[f'data/hepdata/{name}'] != expected:
            raise ValueError(f'Original HEPData SHA-256 mismatch: {name}')
    return len(manifest)


def compare_json(actual, expected, location, np):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f'{location}: JSON keys differ')
        for key in expected:
            compare_json(actual[key], expected[key], f'{location}.{key}', np)
    elif location.endswith('.eigenvectors_columns'):
        actual = np.asarray(actual)
        expected = np.asarray(expected)
        signs = np.where(np.sum(actual * expected, axis=0) < 0, -1, 1)
        np.testing.assert_allclose(actual * signs, expected, rtol=RESULT_RTOL,
                                   atol=RESULT_ATOL, err_msg=location)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f'{location}: JSON list size differs')
        for index, value in enumerate(expected):
            compare_json(actual[index], value, f'{location}[{index}]', np)
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, rtol=RESULT_RTOL,
                                   atol=RESULT_ATOL, equal_nan=False, err_msg=location)
    elif actual != expected or type(actual) is not type(expected):
        raise ValueError(f'{location}: expected {expected!r}, got {actual!r}')


def compare_ep_scan(actual, expected, np):
    def read_scan(path):
        with path.open(encoding='ascii', newline='') as handle:
            reader = csv.DictReader(handle)
            return reader.fieldnames, list(reader)

    actual_fields, actual_rows = read_scan(actual)
    expected_fields, expected_rows = read_scan(expected)
    if actual_fields != expected_fields or len(actual_rows) != len(expected_rows):
        raise ValueError('EP scan columns or row count differ')
    for row, target in zip(actual_rows, expected_rows, strict=True):
        name = target['input']
        if row['input'] != name or not 0 <= float(row['max_residual']) < 1e-7:
            raise ValueError(f'EP scan label or solver residual differs at {name}')
        for field in expected_fields[1:]:
            if field != 'max_residual':
                np.testing.assert_allclose(float(row[field]), float(target[field]),
                                           rtol=RESULT_RTOL, atol=RESULT_ATOL,
                                           equal_nan=False, err_msg=f'{name}: {field}')


def verify_results(output):
    import numpy as np
    from PIL import Image

    for directory in ('data', 'figures'):
        expected = {file.name for file in (REFERENCE / directory).iterdir()}
        actual = {file.name for file in (output / directory).iterdir()}
        if actual != expected:
            raise ValueError(f'{directory} file list differs: {sorted(actual ^ expected)}')

    data_count = 0
    for expected in sorted((REFERENCE / 'data').iterdir()):
        actual = output / 'data' / expected.name
        if expected.suffix == '.json':
            compare_json(json.loads(actual.read_text(encoding='utf-8')),
                         json.loads(expected.read_text(encoding='utf-8')), expected.name, np)
        elif expected.suffix == '.npz':
            with np.load(actual, allow_pickle=False) as values, np.load(expected, allow_pickle=False) as target:
                if set(values.files) != set(target.files):
                    raise ValueError(f'{expected.name}: array names differ')
                for key in target.files:
                    if key in {'m_A', 'g_t', 'surface_m_A', 'surface_g_t', 'lumi_fb'}:
                        np.testing.assert_array_equal(values[key], target[key], err_msg=key)
                    else:
                        np.testing.assert_allclose(values[key], target[key], rtol=GRID_RTOL,
                                                   atol=GRID_ATOL, equal_nan=True,
                                                   err_msg=f'{expected.name}: {key}')
        elif expected.name == 'ep_scan.csv':
            compare_ep_scan(actual, expected, np)
        elif expected.name == 'ep_table.tex':
            if actual.read_text(encoding='ascii') != expected.read_text(encoding='ascii'):
                raise ValueError('Formatted EP table differs')
        else:
            raise ValueError(f'No check defined for {expected.name}')
        data_count += 1

    figures = sorted((output / 'figures').glob('*.png'))
    for png in figures:
        with Image.open(png) as image, Image.open(REFERENCE / 'figures' / png.name) as target:
            if image.format != 'PNG' or any(abs(a - b) > 5 for a, b in zip(image.size, target.size)):
                raise ValueError(f'Invalid image or unexpected dimensions: {png.name}')
            image.verify()
        pdf = png.with_suffix('.pdf').read_bytes()
        if not pdf.startswith(b'%PDF-') or not pdf.rstrip().endswith(b'%%EOF'):
            raise ValueError(f'Invalid PDF signature or end marker: {png.stem}')
    return data_count, len(figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true', help='Check archive hashes without rerunning')
    args = parser.parse_args()
    archived_files = verify_archive()
    print(f'Archive verified: {archived_files} files and four HEPData input hashes.', flush=True)
    if args.verify_only:
        return

    dependencies = {name: version(name) for name in ('numpy', 'scipy', 'matplotlib', 'cycler', 'pillow')}
    build = ROOT / 'build'
    build.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix='run-', dir=build))
    (output / 'logs').mkdir()
    env = os.environ.copy()
    env.update(TOPONIUM_OUTPUT_DIR=str(output), MPLBACKEND='Agg', PYTHONUTF8='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1', BLIS_NUM_THREADS='1')
    print(f'Run directory: {output.relative_to(ROOT)}', flush=True)

    timings = {}
    started = perf_counter()
    for stage in STAGES:
        log = output / 'logs' / f'{stage}.log'
        print(f'Running {stage}...', flush=True)
        began = perf_counter()
        with log.open('w', encoding='utf-8') as handle:
            process = subprocess.run([sys.executable, str(ROOT / 'reproduce' / f'{stage}.py')],
                                     cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if process.returncode:
            raise RuntimeError(f'{stage} failed with exit code {process.returncode}. See {log.relative_to(ROOT)}')
        timings[stage] = round(perf_counter() - began, 2)

    data_count, figure_count = verify_results(output)
    report = {'status': 'passed', 'python': platform.python_version(), 'platform': platform.system(),
              'dependencies': dependencies, 'elapsed_seconds': round(perf_counter() - started, 2),
              'stage_seconds': timings, 'archive_files_verified': archived_files,
              'hepdata_inputs_verified': 4, 'numerical_files_verified': data_count,
              'figure_pairs_verified': figure_count}
    report_path = output / 'reproduction_report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Passed: {data_count} numerical files and {figure_count} figure pairs.', flush=True)
    print(f'Report: {report_path.relative_to(ROOT)}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (AssertionError, OSError, RuntimeError, ValueError) as exc:
        sys.exit(f'Reproduction failed: {exc}')
