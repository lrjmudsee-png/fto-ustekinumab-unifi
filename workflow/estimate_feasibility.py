"""Estimate interaction precision from baseline expression and arm-level event counts."""

import json
import math
from pathlib import Path
from statistics import NormalDist, mean, stdev, variance


ROOT = Path(__file__).resolve().parent
PROBE = '209702_PM_at'
NORMAL = NormalDist()
Z95 = NORMAL.inv_cdf(0.975)
RATIOS = (1.3, 1.5, 2.0)


def estimate(arms, expression_sd):
    """Local Fisher information for a logistic model with one slope per arm."""
    details = []
    for name, rows in arms:
        # Aggregate outcomes by arm before using the expression distribution.
        # Do not estimate any slope from the observed individual outcomes.
        outcomes = [row['outcome'] for row in rows]
        n = len(rows)
        events = sum(outcomes)
        p = events / n
        expression = [row['fto_expression'][PROBE] / expression_sd for row in rows]
        sum_squares = (n - 1) * variance(expression)
        details.append({'arm': name, 'n': n, 'events': events, 'event_rate': p,
                        'slope_information': p * (1 - p) * sum_squares})
    se = math.sqrt(sum(1 / arm['slope_information'] for arm in details))
    return {
        'arms': details, 'log_interaction_se': se,
        'near_null_95_interval': [math.exp(-Z95 * se), math.exp(Z95 * se)],
        'approx_80_percent_detectable_or_ratio': math.exp((Z95 + NORMAL.inv_cdf(0.8)) * se),
        'approx_power': {str(ratio): wald_power(ratio, se) for ratio in RATIOS},
    }


def wald_power(ratio, se):
    shift = math.log(ratio) / se
    return NORMAL.cdf(-Z95 - shift) + NORMAL.cdf(shift - Z95)


def balance(control, treated):
    def standardized_difference(values0, values1):
        return (mean(values1) - mean(values0)) / math.sqrt((variance(values0) + variance(values1)) / 2)

    def covariate(rows, key, convert):
        return [convert(row['covariates_as_deposited'][key]) for row in rows]

    result = {'FTO': standardized_difference([row['fto_expression'][PROBE] for row in control],
                                            [row['fto_expression'][PROBE] for row in treated])}
    for name, key, convert in (
        ('Mayo 总分', 'Field[Mayo_score]', float),
        ('病程', 'Field[Disease_duration]', float),
        ('抗 TNF 治疗史', 'Field[Anti_TNF_history]', lambda value: {'Y': 1, 'N': 0}[value]),
    ):
        result[name] = standardized_difference(covariate(control, key, convert), covariate(treated, key, convert))
    return result


def assess(cohorts):
    main = cohorts['GSE206285']['samples']
    control = [row for row in main if row['treatment_label'] == 'Placebo IV']
    dose_130 = [row for row in main if row['treatment_label'] == 'Ustekinumab 130 mg IV']
    dose_6kg = [row for row in main if row['treatment_label'].startswith('Ustekinumab 6 mg/kg (')]
    if len(control) + len(dose_130) + len(dose_6kg) != len(main):
        raise ValueError('Unexpected UNIFI treatment labels')
    main_sd = stdev(row['fto_expression'][PROBE] for row in main)
    purs = cohorts['GSE92415']['samples']
    purs_control = [row for row in purs if row['treatment_label'] == 'Placebo']
    golimumab = [row for row in purs if row['treatment_label'] == 'golimumab']
    if len(purs_control) + len(golimumab) != len(purs):
        raise ValueError('Unexpected PURSUIT-SC treatment labels')
    estimates = {
        'UNIFI：两剂量合计': estimate([('安慰剂', control), ('乌司奴单抗', dose_130 + dose_6kg)], main_sd),
        'UNIFI：130 mg': estimate([('安慰剂', control), ('乌司奴单抗 130 mg', dose_130)], main_sd),
        'UNIFI：约 6 mg/kg': estimate([('安慰剂', control), ('乌司奴单抗约 6 mg/kg', dose_6kg)], main_sd),
        'PURSUIT-SC': estimate([('安慰剂', purs_control), ('戈利木单抗', golimumab)],
                               stdev(row['fto_expression'][PROBE] for row in purs)),
    }
    return estimates, balance(control, dose_130 + dose_6kg)


def markdown(estimates, smd):
    lines = [
        '# FTO × 治疗交互的可行性评估', '',
        '**有条件可行，适合探索性分析。** 主队列的数据能够匹配，精度主要受黏膜愈合事件数限制。', '',
        '| 公开数据对比 | 活性组事件率 | 安慰剂事件率 | 交互接近零时的预期 95% 区间 | 真实交互 OR 比为 1.5 时的检出能力 | OR 比为 2.0 时 | 约 80% 检出能力所需 OR 比 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for label, result in estimates.items():
        placebo, active = result['arms']
        lo, hi = result['near_null_95_interval']
        lines.append(f'| {label} | {active["events"]}/{active["n"]} ({active["event_rate"]:.1%}) | '
                     f'{placebo["events"]}/{placebo["n"]} ({placebo["event_rate"]:.1%}) | {lo:.2f}–{hi:.2f} | '
                     f'{result["approx_power"]["1.5"]:.0%} | {result["approx_power"]["2.0"]:.0%} | '
                     f'{result["approx_80_percent_detectable_or_ratio"]:.2f} |')
    lines += [
        '', '变动尺度为队列内基线 FTO 表达增加 1 个标准差。交互 OR 比衡量治疗相对安慰剂的优势比随 FTO 每增加 1 个标准差的倍数变化。',
        '在无 FTO 主效应与交互的设定下，用实际表达分布与各组观察到的结局率估计未调整 Logistic 模型的信息量。'
        '用同一局部标准误做双侧 α=0.05 的 Wald 近似。实际精度会受协变量、模型形式和真实斜率影响，小样本队列的大效应阈值仅作量级参考。',
        '精度估算使用各组汇总事件数和 FTO 分布。个体层面的 FTO 与结局关联留待方案固定后估计。', '',
        'UNIFI 可匹配样本中，合并活性组相对安慰剂的标准化基线差异为 '
        + '、'.join(f'{key} {value:+.2f}' for key, value in smd.items())
        + '。这些比较反映可观察基线变量的平衡，公开子集的选择过程仍需核对。', '',
        'UNIFI 原试验随机 961 人，GEO 收录 550 名基线 UC 患者，542 名可匹配愈合结局。'
        '原试验报告的内镜和组织学联合愈合率约为 130 mg 20.3%、约 6 mg/kg 18.4%、安慰剂 8.9%，'
        '与公开子样本的粗比例不同。正式解释交互前，需核对转录组子集入选、终点判定、缺失规则和分母。'
        ' [原试验](https://doi.org/10.1056/NEJMoa1900750) · [试验组愈合结果](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297917/)'
        ' · [GEO 记录](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE206285)', '',
        'GSE92415 的可用终点为第 6 周临床应答，适合作为跨药物探索。 [PURSUIT-SC 原试验](https://pubmed.ncbi.nlm.nih.gov/23735746/)', '',
        '已有研究使用同一批 UNIFI 数据和同一愈合终点检验过转录组内型与治疗的交互，创新点应限定为连续 FTO 表达的具体假设。'
        ' [已发表的交互分析](https://www.frontiersin.org/journals/pharmacology/articles/10.3389/fphar.2026.1931118/full)', '',
        '若研究目标是任何一个随机分配的乌司奴单抗诱导剂量，合并剂量可作为主对比，并按随机剂量做敏感性分析。'
        '若目标是约 6 mg/kg 的诱导方案，应直接采用该剂量与安慰剂的对比。'
        '使用连续 FTO 与随机治疗分组的一个交互项，并报告不同 FTO 水平下的绝对愈合率差及其置信区间。', '',
        '在此目录运行 `python estimate_feasibility.py` 可重新计算，数值明细见 `feasibility.json`。', '',
    ]
    return '\n'.join(lines)


def main():
    cohorts = json.loads((ROOT / 'matched_samples.json').read_text(encoding='utf-8'))
    estimates, smd = assess(cohorts)
    result = {'comparisons': estimates, 'unifi_active_minus_placebo_smd': smd}
    (ROOT / 'feasibility.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    (ROOT / '可行性评估.md').write_text(markdown(estimates, smd), encoding='utf-8')


if __name__ == '__main__':
    main()
