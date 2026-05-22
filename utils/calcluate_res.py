import argparse
from pathlib import Path
from statistics import mean

import pandas as pd

DEFAULT_PATH = '/mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/eval_results/eval/saves/m3cot_packing_10240_1e-5/T20251112_G/results.xlsx'
GROUP_CONFIG = (
    ('1-2', 0, 2),
    ('3-10', 2, 10),
    ('11-16', 10, 16),
    ('17-21', 16, 21),
)


def load_accuracies(path: str):
    df = pd.read_excel(path)
    acc_row = df[df['metric'] == 'accuracy'].iloc[0]
    acc_series = acc_row.drop(labels='metric')
    metric_names = acc_series.index.tolist()
    accuracies = []
    for value in acc_series.tolist():
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'无法将 accuracy 值 {value!r} 转成浮点数') from exc
        accuracies.append(round(numeric * 100, 6))
    return metric_names, accuracies


def build_groups(names, values):
    grouped = []
    total = len(values)
    for label, start, end in GROUP_CONFIG:
        if start >= total:
            grouped.append((label, [], []))
            continue
        stop = min(end, total)
        grouped.append((label, names[start:stop], values[start:stop]))
    return grouped


def main():
    parser = argparse.ArgumentParser(description='Calculate accuracy statistics from Excel results.')
    parser.add_argument(
        'path',
        nargs='?',
        default=DEFAULT_PATH,
        help='Path to the results.xlsx file (default: %(default)s)',
    ) 
    args = parser.parse_args()

    metric_names, acc_percent = load_accuracies(args.path)
    grouped = build_groups(metric_names, acc_percent)

    print('accuracy*100:', acc_percent)
    for label, _, values in grouped:
        if values:
            avg = round(mean(values), 6)
            print(f'avg {label}:', avg, 'from', values)
        else:
            print(f'avg {label}: 无可用数据')
    print('总数:', len(acc_percent))

    all_res = []
    headers = []
    for label, names, values in grouped:
        if not values:
            continue
        all_res.extend(values)
        headers.extend(names)
        all_res.append(round(mean(values), 6))
        headers.append(f'avg_{label}')

    formatted_res = [f'{value:.2f}' for value in all_res]
    print('\t'.join(formatted_res))

    output_dir = Path(args.path).resolve().parent
    output_path = output_dir / 'oda.xlsx'
    df = pd.DataFrame([all_res], columns=headers)
    df.to_excel(output_path, index=False)
    print(f'保存 Excel 至: {output_path}')


if __name__ == '__main__':
    main()