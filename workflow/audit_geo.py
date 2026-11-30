"""Audit public GEO labels and, on request, extract only annotated FTO rows."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
BASE = 'https://ftp.ncbi.nlm.nih.gov/geo'
ANNOTATION = f'{BASE}/platforms/GPL13nnn/GPL13158/annot/GPL13158.annot.gz'
MISSING = {'', 'na', 'n/a', '.', 'null', 'nan'}
START = '!series_matrix_table_begin'
END = '!series_matrix_table_end'
STUDIES = {
    'GSE206285': ('donor id', 'diagnosis', 'ulcerative colitis', 'WEEK I-0',
                  'mucosal healing at week 8', {'y': 'yes', 'n': 'no'}),
    'GSE92415': ('subject', 'disease', 'Ulcerative Colitis (UC)', 'Week 0',
                 'wk6response', {'yes': 'yes', 'no': 'no'}),
}
SUPPLEMENT = 'GSE206285_additional_sample_metadata.tsv.gz'


def series_url(accession):
    return f'{BASE}/series/{accession[:-3]}nnn/{accession}'


def matrix_url(accession):
    return f'{series_url(accession)}/matrix/{accession}_series_matrix.txt.gz'


def save(path, data):
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_bytes(data)
    temporary.replace(path)


def cached(name, url, extract, refresh):
    path = ROOT / 'cache' / name
    if not path.exists() or refresh:
        print(f'Reading {name} from GEO', flush=True)
        with urlopen(url, timeout=90) as response:
            data = extract(response)
        save(path, data)
    data = path.read_bytes()
    return data, {'url': url, 'local': f'cache/{name}', 'sha256': hashlib.sha256(data).hexdigest()}


def read_header(response):
    with gzip.GzipFile(fileobj=response) as archive:
        lines = []
        for line in archive:
            if line.startswith((b'!Series_contact_', b'!Sample_contact_')):
                continue
            lines.append(line)
            if line.strip() == START.encode():
                lines.append(archive.readline())
                return b''.join(lines)
    raise ValueError('GEO matrix table header not found')


def tab_rows(data):
    return csv.reader(io.StringIO(data.decode('utf-8-sig')), delimiter='\t')


def parse_header(data):
    lines = list(tab_rows(data))
    ids = next(row[1:] for row in lines if row and row[0] == '!Sample_geo_accession')
    matrix_columns = lines[-1]
    if matrix_columns != ['ID_REF', *ids] or len(ids) != len(set(ids)):
        raise ValueError('Inconsistent or duplicate GSM identifiers')
    samples = {gsm: {} for gsm in ids}
    for row in lines:
        if not row or row[0] != '!Sample_characteristics_ch1':
            continue
        if len(row) != len(ids) + 1:
            raise ValueError('GEO metadata row has an unexpected length')
        for gsm, cell in zip(ids, row[1:]):
            key, sep, value = cell.partition(': ')
            if sep:
                if key in samples[gsm]:
                    raise ValueError(f'Duplicate field {key} for {gsm}')
                samples[gsm][key] = value.strip()
    return samples


def outcome_code(value, codes):
    value = value.lower()
    if value in MISSING:
        return 'missing'
    if value not in codes:
        raise ValueError(f'Unexpected outcome label: {value!r}')
    return codes[value]


def summarize(accession, samples):
    id_key, disease_key, disease, baseline_visit, outcome_key, codes = STUDIES[accession]
    uc = {gsm: row for gsm, row in samples.items() if row.get(disease_key) == disease}
    baseline = {gsm: row for gsm, row in uc.items() if row.get('visit') == baseline_visit}
    if not baseline:
        raise ValueError(f'{accession}: No baseline UC samples')
    if not any(outcome_key in row for row in baseline.values()):
        raise ValueError(f'{accession}: Outcome field {outcome_key!r} absent from baseline samples')
    subjects = Counter(row.get(id_key, '') for row in baseline.values())
    repeated = {subject: n for subject, n in subjects.items() if subject.lower() not in MISSING and n > 1}
    arms = defaultdict(Counter)
    labels_by_patient = defaultdict(set)
    for row in uc.values():
        subject = row.get(id_key, '')
        if subject.lower() not in MISSING:
            labels_by_patient[subject].add((row.get('treatment', ''), outcome_code(row.get(outcome_key, ''), codes)))
    conflicts = sorted(subject for subject, labels in labels_by_patient.items() if len(labels) > 1)
    usable = {}
    for gsm, row in baseline.items():
        subject = row.get(id_key, '')
        treatment = row.get('treatment', '')
        outcome = outcome_code(row.get(outcome_key, ''), codes)
        arms[treatment][outcome] += 1
        if (subject.lower() not in MISSING and subject not in repeated and subject not in conflicts
                and treatment.lower() not in MISSING and outcome != 'missing'):
            usable[gsm] = row
    return {
        'total_samples': len(samples), 'uc_samples_all_visits': len(uc), 'uc_baseline': len(baseline),
        'visits': dict(Counter(row.get('visit', '') for row in uc.values())),
        'endpoint': outcome_key, 'eligible_label_count': len(usable),
        'duplicate_baseline_subjects': repeated, 'conflicting_subjects_across_visits': conflicts,
        'baseline_missing_subject_count': sum(n for s, n in subjects.items() if s.lower() in MISSING),
        'baseline_arms': {arm: {k: counts[k] for k in ('yes', 'no', 'missing')}
                          for arm, counts in sorted(arms.items())},
    }, usable


def parse_supplement(data, samples):
    reader = csv.DictReader(io.StringIO(gzip.decompress(data).decode('utf-8-sig')), delimiter='\t')
    rows = list(reader)
    ids = [row['Accession'] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Supplementary clinical table contains duplicate GSM identifiers')
    covariates = {row['Accession']: {key: value for key, value in row.items() if key != 'Accession'}
                  for row in rows}
    return covariates, {'rows': len(ids), 'matched': len(set(ids) & samples.keys()), 'fields': reader.fieldnames}


def fto_probes(data):
    rows = tab_rows(gzip.decompress(data))
    header = next(row for row in rows if row and row[0] == 'ID')
    symbol_col = header.index('Gene symbol')
    gene_id_col = header.index('Gene ID')
    return [row[0] for row in rows if len(row) > max(symbol_col, gene_id_col)
            and re.split(r'\s*///\s*', row[symbol_col]) == ['FTO']
            and re.split(r'\s*///\s*', row[gene_id_col]) == ['79068']]


def extract_fto(response, ids, probes):
    with gzip.GzipFile(fileobj=response) as archive, io.TextIOWrapper(archive, encoding='utf-8-sig') as data:
        for line in data:
            if line.strip() == START:
                break
        columns = next(csv.reader([next(data)], delimiter='\t'))
        if columns != ['ID_REF', *ids]:
            raise ValueError('Matrix columns changed. Rerun with --refresh.')
        found = {}
        for line in data:
            if line.strip() == END:
                break
            probe = line.partition('\t')[0].strip('"')
            if probe in probes:
                row = next(csv.reader([line], delimiter='\t'))
                if len(row) != len(columns) or probe in found:
                    raise ValueError(f'Invalid expression row for {probe}')
                found[probe] = dict(zip(ids, row[1:]))
            if len(found) == len(probes):
                break
    return json.dumps(found, indent=2).encode('utf-8')


def audit_study(accession, probes, refresh):
    url = matrix_url(accession)
    header, source = cached(f'{accession}.header.txt', url, read_header, refresh)
    samples = parse_header(header)
    report, usable = summarize(accession, samples)
    report['sources'] = [source]
    supplement = {}
    if accession == 'GSE206285':
        content, source = cached(SUPPLEMENT, f'{series_url(accession)}/suppl/{SUPPLEMENT}',
                                 lambda response: response.read(), refresh)
        supplement, report['supplement'] = parse_supplement(content, samples)
        report['sources'].append(source)
    matched = []
    if probes:
        probe_key = hashlib.sha256(','.join(probes).encode()).hexdigest()[:12]
        content, source = cached(f'{accession}.{probe_key}.fto.json', url,
                                 lambda response: extract_fto(response, list(samples), probes), refresh)
        extract = json.loads(content)
        if any(set(values) != samples.keys() for values in extract.values()):
            raise ValueError(f'{accession}: Cached FTO sample IDs changed. Rerun with --refresh.')
        report['sources'].append(source)
        report['fto'] = {}
        for probe in probes:
            values_by_sample = extract.get(probe, {})
            values = [float(values_by_sample[gsm]) for gsm in usable
                      if values_by_sample.get(gsm, '').lower() not in MISSING]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f'{accession}: Non-finite FTO expression at {probe}')
            report['fto'][probe] = {
                'row_found': probe in extract, 'finite_in_eligible_samples': len(values),
                'range': [min(values), max(values)] if values else None,
                'sd': statistics.stdev(values) if len(values) > 1 else None,
            }
        id_key, _, _, _, outcome_key, codes = STUDIES[accession]
        for gsm, row in usable.items():
            covariates = supplement.get(gsm, {}) if accession == 'GSE206285' else {
                key: row.get(key, '') for key in ('age', 'mayo score')}
            expression = {}
            for probe in probes:
                value = extract.get(probe, {}).get(gsm, '')
                expression[probe] = None if value.lower() in MISSING else float(value)
            matched.append({'gsm': gsm, 'participant_id': row[id_key], 'visit': row['visit'],
                            'treatment_label': row['treatment'],
                            'outcome': int(outcome_code(row[outcome_key], codes) == 'yes'),
                            'fto_expression': expression, 'covariates_as_deposited': covariates})
        for field in sorted({key for sample in matched for key in sample['covariates_as_deposited']}):
            report.setdefault('covariate_missing_in_matched', {})[field] = sum(
                sample['covariates_as_deposited'].get(field, '').strip().lower() in MISSING for sample in matched)
    return accession, report, matched


def render_report(studies, probes):
    lines = ['# FTO 公开数据可行性核查', '', '按 GEO 公开标签计数。每个队列仅纳入基线 UC 样本。', '']
    for accession, report in studies.items():
        lines += [f'## {accession}', '',
                  f'矩阵样本 {report["total_samples"]} 份，基线 UC 样本 {report["uc_baseline"]} 份。'
                  f'患者编号缺失 {report["baseline_missing_subject_count"]} 份，重复基线患者 '
                  f'{len(report["duplicate_baseline_subjects"])} 名，跨访视分组或结局标签不一致 '
                  f'{len(report["conflicting_subjects_across_visits"])} 名。'
                  f'结局、分组和患者编号符合匹配条件的样本共 {report["eligible_label_count"]} 份。', '',
                  f'GEO 结局字段为 `{report["endpoint"]}`。', '',
                  '| GEO 治疗标签 | 有事件 | 无事件 | 结局缺失 | 合计 |', '|---|---:|---:|---:|---:|']
        for arm, counts in report['baseline_arms'].items():
            yes, no, missing = (counts[k] for k in ('yes', 'no', 'missing'))
            lines.append(f'| {arm or "空值"} | {yes} | {no} | {missing} | {yes+no+missing} |')
        if 'supplement' in report:
            extra = report['supplement']
            lines += ['', f'补充表有 {extra["rows"]} 行，按 GSM 对应 {extra["matched"]} 份矩阵样本。'
                       f'原始字段为 {", ".join(extra["fields"])}。']
        if probes:
            lines += ['', '| FTO 探针 | 探针行找到 | 可匹配的有限表达值 | 表达范围 | 标准差 |',
                      '|---|---|---:|---|---:|']
            for probe, stats in report['fto'].items():
                bounds = '–'.join(f'{value:.3f}' for value in stats['range']) if stats['range'] else '—'
                sd = f'{stats["sd"]:.3f}' if stats['sd'] is not None else '—'
                lines.append(f'| `{probe}` | {"是" if stats["row_found"] else "否"} | '
                             f'{stats["finite_in_eligible_samples"]} | {bounds} | {sd} |')
            missing = report.get('covariate_missing_in_matched', {})
            if missing:
                lines += ['', '在结局可匹配的样本中，各候选协变量的缺失例数为 '
                           + '、'.join(f'{field} {count}' for field, count in missing.items()) + '。']
        lines += ['', f'[GEO 官方记录](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={accession})', '']
    lines += ['GSE206285 的终点是第 8 周黏膜愈合。GSE92415 的 `wk6response` 用于第 6 周临床应答的跨药物探索。',
              '正式分析前需固定探针规则、结局定义和剂量对比，并估计交互项的精度。',
              '', '[UNIFI 结局定义](https://pmc.ncbi.nlm.nih.gov/articles/PMC10731404/) · '
              '[PURSUIT-SC 原始试验](https://pubmed.ncbi.nlm.nih.gov/23735746/) · '
              '[GPL13158 芯片注释](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL13158)',
              '', '在此脚本目录运行 `python audit_geo.py` 可重跑标签核查。'
              '加 `--with-fto` 会从矩阵中流式读取 FTO 探针行，只保存所需探针和表头。'
              '加 `--refresh` 会重新获取源文件。来源和缓存文件的 SHA-256 记录见 `audit.json`。', '']
    if probes:
        lines += ['`matched_samples.json` 按队列保存合并的基线样本、分组、结局、FTO 表达和原始协变量。'
                  '结局用 1 表示事件发生、0 表示事件未发生。两队列保留各自的结局定义和治疗标签。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-fto', action='store_true', help='Stream GEO matrices and retain FTO rows')
    parser.add_argument('--refresh', action='store_true', help='Fetch again instead of using cached files')
    args = parser.parse_args()
    (ROOT / 'cache').mkdir(exist_ok=True)
    probes, annotation = [], None
    if args.with_fto:
        content, annotation = cached('GPL13158.annot.gz', ANNOTATION, lambda r: r.read(), args.refresh)
        probes = fto_probes(content)
        if not probes:
            raise ValueError('No unambiguous FTO probes found in GPL13158 annotation')
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(audit_study, accession, probes, args.refresh) for accession in STUDIES]
        audited = [result.result() for result in pending]
    studies = {accession: report for accession, report, _ in audited}
    if probes:
        cohorts = {accession: {'endpoint': report['endpoint'], 'samples': matched}
                   for accession, report, matched in audited}
        save(ROOT / 'matched_samples.json', json.dumps(cohorts, ensure_ascii=False, indent=2).encode('utf-8'))
    result = {'annotation': annotation, 'candidate_fto_probes': probes, 'studies': studies}
    save(ROOT / 'audit.json', json.dumps(result, ensure_ascii=False, indent=2).encode('utf-8'))
    save(ROOT / '核查结果.md', render_report(studies, probes).encode('utf-8'))
    print(ROOT / 'audit.json', flush=True)


if __name__ == '__main__':
    main()
